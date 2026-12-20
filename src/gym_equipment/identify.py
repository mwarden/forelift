"""Run a resumable, concurrent photo survey and return a complete inventory."""

import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image
from pydantic import ValidationError

from .ai_client import IdentificationError, Requests
from .ai_merge import merge
from .ai_vision import inspect_photo
from .models import Inventory


def _survey(api: Requests, paths: list[Path], concurrency: int):
    unique = {}
    for path in paths:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest in unique:
            print(f"{path.name}: identical to {unique[digest].name}, reusing its results")
        else:
            unique[digest] = path

    photos = {}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        jobs = {pool.submit(inspect_photo, api, path, key): key for key, path in unique.items()}
        try:
            for index, completed in enumerate(as_completed(jobs), 1):
                key = jobs[completed]
                name = unique[key].name
                try:
                    photos[key] = completed.result()
                except IdentificationError as error:
                    raise IdentificationError(f"{name}: {error}") from None
                except (OSError, ValueError, Image.DecompressionBombError):
                    raise IdentificationError(f"{name}: image or checkpoint error") from None
                print(f"[{index}/{len(jobs)}] {name}: {len(photos[key])} sightings", flush=True)
        finally:
            for job in jobs:
                job.cancel()
    # Preserve deterministic input for the merge even if jobs finish out of order.
    return {k: obs for digest in sorted(photos) for k, obs in photos[digest].items()}


def run(
    paths: list[Path],
    *,
    model: str,
    units: str,
    concurrency: int,
    api_key: str,
    force: bool = False,
    audit_only: bool = False,
    work: Path = Path(".work"),
) -> Inventory:
    """All outputs are returned to the caller, except local per-stage checkpoints."""
    if not paths or concurrency < 1 or not api_key:
        raise IdentificationError("Identification requires photos, positive concurrency and a key")
    if any(api_key in path.name for path in paths):
        raise IdentificationError("A photo filename contains credentials")
    api = Requests(model, units, api_key, work, force, audit_only)
    try:
        observations = _survey(api, paths, concurrency)
        print(f"Reconciling {len(observations)} sightings across {len(paths)} photos…", flush=True)
        items = merge(api, observations)
        return Inventory(photos=[p.name for p in paths], items=items)
    except ValidationError:
        raise IdentificationError("Final inventory failed validation") from None
    finally:
        api.client.close()
        api.report()
