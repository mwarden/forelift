"""Structured vision requests with local, per-stage checkpoints."""

import base64
import hashlib
import io
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from openai import OpenAI, OpenAIError
from PIL import Image
from pydantic import BaseModel, ValidationError

from .settings import atomic_text


class IdentificationError(RuntimeError):
    """Safe to display, including for errors with sensitive response bodies."""


class EvidenceError(ValueError):
    """A locally generated constraint that can safely guide a retry."""


def picture(photo: Image.Image, limit: int = 5504) -> dict:
    # At 32 px per patch, a 5504 px square fits the 30,000-patch ceiling.
    if max(photo.size) > limit:
        photo = photo.copy()
        photo.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    photo.save(buf, format="JPEG", quality=95, subsampling=0)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "input_image", "image_url": "data:image/jpeg;base64," + data}


def text(value: str) -> dict:
    return {"type": "input_text", "text": value}


@dataclass
class Usage:
    cached: int = 0
    calls: int = 0
    inputs: int = 0
    outputs: int = 0
    cost: float = 0
    incomplete: bool = False

    def add(self, usage):
        self.calls += 1
        if not usage:
            self.incomplete = True
            return
        ins, outs = usage.input_tokens, usage.output_tokens
        details = usage.input_tokens_details
        cached = getattr(details, "cached_tokens", 0) or 0
        self.inputs += ins
        self.outputs += outs
        # GPT-6.3 Astra standard rates per million tokens, including long contexts.
        i, c, o = (16, 0.8, 60) if ins > 272_000 else (8, 0.4, 40)
        self.cost += ((ins - cached) * i + cached * c + outs * o) / 1_000_000


class Requests:
    def __init__(
        self, model: str, units: str, api_key: str, work: Path, force: bool, audit_only: bool
    ):
        self.client = OpenAI(api_key=api_key, max_retries=2, timeout=600)
        self.model = model
        self.units = units
        self.work = work
        self.force = force
        self.audit_only = audit_only
        self._lock = Lock()
        self._usage = defaultdict(Usage)

    def report(self):
        for stage, usage in sorted(self._usage.items()):
            estimate = "cost unavailable"
            if self.model == "gpt-6.3-astra" and not usage.incomplete:
                estimate = f"~${usage.cost:.4f}"
            print(
                f"{stage}: {usage.cached} cached, {usage.calls} API calls, "
                f"{usage.inputs} input / {usage.outputs} output tokens, {estimate}"
            )

    def ask[T: BaseModel](
        self,
        stage: str,
        schema: type[T],
        instructions: str,
        content: list[dict],
        *,
        source: str = "",
        check: Callable[[T], None] | None = None,
    ) -> T:
        """Validate fresh and cached results against the same evidence constraints."""
        effort = "medium" if stage == "focus" else "high"
        reasoning = {} if self.model.startswith("gpt-4") else {"reasoning": {"effort": effort}}
        detail = (
            "original"
            if self.model.startswith(("gpt-6", "gpt-5.6", "gpt-5.5", "gpt-5.4"))
            and not self.model.startswith("gpt-5.4-nano")
            else "high"
        )
        parts = [
            dict(part, detail=detail) if part["type"] == "input_image" else part for part in content
        ]
        instructions += f"\nPreferred display units: {self.units}. Preserve printed units."
        payload = [self.model, effort, instructions, schema.model_json_schema(), source, parts]
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        path = self.work / stage / (digest + ".json")
        if not self.force and not (self.audit_only and stage == "audit") and path.is_file():
            try:
                raw = path.read_text(encoding="utf-8")
                result = schema.model_validate_json(raw)
                if check:
                    check(result)
                if self.client.api_key not in raw:
                    with self._lock:
                        self._usage[stage].cached += 1
                    return result
            except ValueError:
                pass  # Recompute corrupt or obsolete entries.

        for attempt in range(2):
            response = None
            try:
                response = self.client.responses.parse(
                    model=self.model,
                    store=False,
                    instructions=instructions,
                    input=[{"role": "user", "content": parts}],
                    text_format=schema,
                    **reasoning,
                )
                with self._lock:
                    self._usage[stage].add(response.usage)
                result = response.output_parsed
                if not result or response.status != "completed":
                    raise IdentificationError(f"{stage}: incomplete or refused response")
                if check:
                    check(result)
                raw = result.model_dump_json()
                if self.client.api_key in raw:
                    raise IdentificationError(f"{stage}: rejected sensitive output")
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_text(path, raw)
                return result
            except ValueError as error:
                if response is None:
                    # The SDK could not parse the result, so usage may be incomplete.
                    with self._lock:
                        self._usage[stage].add(None)
                # Never reflect arbitrary response text or exception bodies into another call.
                if isinstance(error, EvidenceError):
                    reason = str(error)
                elif isinstance(error, ValidationError):
                    reason = "Check field values and keep every rectangle within the image."
                else:
                    reason = "Follow the supplied schema."
                if attempt:
                    raise IdentificationError(f"{stage}: invalid result twice. {reason}") from None
                instructions += f"\nCorrect the previous error. {reason}"
            except OpenAIError as error:
                status = getattr(error, "status_code", None)
                detail = f"HTTP {status}" if status else type(error).__name__
                raise IdentificationError(f"{stage}: OpenAI request failed ({detail})") from None
