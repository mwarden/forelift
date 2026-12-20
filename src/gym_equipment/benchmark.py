"""Compare inventories from the same photos without treating predictions as ground truth."""

import hashlib
from collections import Counter
from pathlib import Path

from .guide import checklist, movements
from .models import CATALOG, Inventory
from .settings import atomic_text, ensure_private


def snapshot(paths: list[Path], keys: list[str]) -> Inventory:
    source = Path("equipment.json")
    if not source.is_file():
        raise ValueError("--benchmark requires an existing equipment.json.")
    raw = source.read_text(encoding="utf-8")
    ensure_private(raw, keys)
    previous = Inventory.model_validate_json(raw)
    if sorted(previous.photos) != sorted(path.name for path in paths):
        raise ValueError("--benchmark needs the same photo filenames as the previous run.")
    # Generated sighting IDs contain the first twelve hex digits of the photo digest.
    refs = {s.photo: s.detection_id for item in previous.items for s in item.sightings}
    for path in paths:
        if path.name in refs:
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if not refs[path.name].startswith(f"d-{digest[:12]}-"):
                raise ValueError("Photo evidence changed. Use the original inputs for --benchmark.")
    folder = Path(".work/baselines") / hashlib.sha256(raw.encode()).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "equipment.json"
    if not saved.exists():
        atomic_text(saved, raw)
    if saved.read_text(encoding="utf-8") != raw:
        raise ValueError("Baseline copy differs from equipment.json. Check .work/baselines.")
    print(f"Baseline saved in {saved}")
    return previous


def _metrics(inventory: Inventory):
    rows = list(checklist(inventory.items, "lb"))
    counts = Counter(r["availability"] for r in rows)
    confirmed = {r["id"] for r in rows if r["availability"] == "Confirmed"}
    items = inventory.items
    metrics = {
        "Inventory items": len(items),
        "Confirmed entries": len(confirmed),
        "Confirmed pin-loaded machine entries": sum(
            CATALOG[key]["category"] == "Pin Loaded Machines" for key in confirmed
        ),
        "Probable entries": counts["Probable"],
        "Possible entries": counts["Possible"],
        "Items without a catalog match": sum(not i.mappings for i in items),
        "Observed weight values": sum(w.source == "observed" for i in items for w in i.weights),
        "Machines with stack ranges": sum(bool(i.stack.ranges) for i in items),
        "Verification tasks": sum(len(set(i.checks)) for i in items),
    }
    exercises = Counter(m["availability"] for m in movements(items, include_sources=False))
    # Older inventories omit the field. An explicit empty list records a measured zero.
    recorded = bool(exercises) or any("movements" in i.model_fields_set for i in items)
    for level in ("Confirmed", "Probable", "Possible"):
        metrics[f"{level} exercises"] = exercises[level] if recorded else "not recorded"
    return metrics, confirmed


def comparison(previous: Inventory, current: Inventory) -> str:
    before, old_ids = _metrics(previous)
    after, new_ids = _metrics(current)
    lines = ["Same-photo comparison · both inventories scored with current rules"]
    lines.extend(f"{label} · {value} → {after[label]}" for label, value in before.items())
    for label, ids in (
        ("Newly confirmed", new_ids - old_ids),
        ("No longer confirmed", old_ids - new_ids),
    ):
        names = sorted(CATALOG[key]["name"] for key in ids)
        lines.append(f"{label} · " + (", ".join(names) or "none"))
    lines.append("Review changed matches against the photos to check accuracy.")
    return "\n".join(lines)
