"""Only the live identification command resolves credentials."""

import getpass
import os
import sys
from pathlib import Path

from dotenv import dotenv_values
from pydantic import Field

from .models import Record, Text, Units


class Settings(Record):
    gym_name: Text = "Your Gym Name"
    photos_dir: Path = Path("gym-photos")
    units: Units = "lb"
    concurrency: int = Field(default=3, ge=1, le=32)
    openai_model: Text = "gpt-6.3-astra"

    @classmethod
    def load(cls):
        values = dotenv_values(".env", interpolate=False)
        return cls.model_validate(
            {
                k: os.environ.get(k.upper(), values.get(k.upper()))
                for k in cls.model_fields
                if k.upper() in os.environ or k.upper() in values
            }
        )


def configured_keys() -> list[str]:
    return [
        s.strip()
        for s in (
            os.getenv("OPENAI_API_KEY"),
            dotenv_values(".env", interpolate=False).get("OPENAI_API_KEY"),
        )
        if s and s.strip()
    ]


def resolve_key() -> str:
    if keys := configured_keys():
        return keys[0]
    if not sys.stdin.isatty():
        raise ValueError("Set OPENAI_API_KEY or use an interactive terminal.")
    key = getpass.getpass("OpenAI API key (hidden): ").strip()
    if not key:
        raise ValueError("No API key supplied.")
    return key


def ensure_private(data: str, secrets: list[str]):
    if any(key and key in data for key in secrets):
        raise ValueError("A configured API key appears in the input or output. Aborting.")


def atomic_text(path: Path, text: str):
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)
