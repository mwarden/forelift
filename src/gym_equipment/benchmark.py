"""Compare inventories from the same photos without treating predictions as ground truth."""

import hashlib
from collections import Counter
from pathlib import Path

from .guide import checklist, movements
from .models import AVAILABILITY, CATALOG, Inventory, Item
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
    items = inventory.items
    # One checklist row per catalog ID, even for multiple machines or camera angles.
    rows = list(checklist(items, "lb"))
    counts = Counter(r["availability"] for r in rows)
    confirmed = {r["id"] for r in rows if r["availability"] == "Confirmed"}
    ready = sum(r["ready"] for r in rows if r["id"] in confirmed)
    stacks = {key for key in confirmed if CATALOG[key]["editor"] == "stack_ranges"}
    checks = Counter(
        item.check_kind(index)
        for item in items
        for index, question in enumerate(item.checks)
        if question not in item.checks[:index]
    )
    warnings = sum(item.condition is not None for item in items)
    recorded_conditions = warnings or any("condition" in i.model_fields_set for i in items)
    metrics = {
        "Inventory items": len(items),
        "Confirmed entries": len(confirmed),
        "  Ready for profile entry": ready,
        "  Need configuration": len(confirmed) - ready,
        "Confirmed weight-stack entries (including cables)": len(stacks),
        "  In the Pin Loaded Machines category": sum(
            CATALOG[key]["category"] == "Pin Loaded Machines" for key in stacks
        ),
        "Probable entries": counts["Probable"],
        "Possible entries": counts["Possible"],
        "Unavailable entries": counts["Unavailable"],
        "Items with condition warnings": warnings if recorded_conditions else "not recorded",
        "Items without a catalog match": sum(not i.mappings for i in items),
        "Observed weight values": sum(w.source == "observed" for i in items for w in i.weights),
        "Machines with stack ranges": sum(bool(i.stack.ranges) for i in items),
        "Verification tasks": checks.total(),
        "  Identity / capability / configuration": " / ".join(
            str(checks[kind]) for kind in ("identity", "capability", "configuration")
        ),
    }
    exercises = Counter(m["availability"] for m in movements(items, include_sources=False))
    # Older inventories omit the field. An explicit empty list records a measured zero.
    recorded = bool(exercises) or any("movements" in i.model_fields_set for i in items)
    for level in ("Confirmed", "Probable", "Possible"):
        metrics[f"{level} exercises"] = exercises[level] if recorded else "not recorded"
    return metrics, confirmed


def _matches(item: Item, *, show_level: bool = False) -> str:
    names = []
    for match in item.mappings:
        name = CATALOG[match.catalog_id]["name"]
        if show_level:
            name += f" ({item.match_level(match).capitalize()} match)"
        names.append(name)
    return ", ".join(sorted(names)) or "unmatched"


def _confidence_changes(old: Item, item: Item):
    """A clear view of the equipment can still have a tentative catalog match."""
    if old.confidence != item.confidence:
        before = AVAILABILITY[old.confidence].capitalize()
        after = AVAILABILITY[item.confidence].capitalize()
        yield f"Equipment {before} → {after}"
    matches = {m.catalog_id: m for m in old.mappings}
    for match in item.mappings:
        prior = matches.get(match.catalog_id)
        if prior is None:
            continue
        name = CATALOG[match.catalog_id]["name"]
        before = old.match_level(prior).capitalize()
        after = item.match_level(match).capitalize()
        if before != after:
            yield f"{name} match {before} → {after}"
        elif prior.level != match.level:
            # The equipment identification still caps the tier shown in the guide.
            yield (
                f"{name} evidence {prior.level.capitalize()} → {match.level.capitalize()}"
                f" ({after} match unchanged)"
            )


def _match_changes(previous: Inventory, current: Inventory):
    """Surface changes even if another item still supplies the same catalog entry."""
    items = {item.id: item for item in current.items}
    views = {
        s.detection_id: (item.id, s.photo, s.bbox) for item in current.items for s in item.sightings
    }
    for old in previous.items:
        item = items.get(old.id)
        if item is None:
            # Merges and renames retain the original sightings under another ID.
            if not any(s.detection_id in views for s in old.sightings):
                matches = _matches(old, show_level=True)
                yield f"No longer listed · {old.id} · {old.best_photo} · {old.name} · {matches}"
            continue
        # A fresh detection pass can reuse the same photo and ordinal for a different object.
        if not any(views.get(s.detection_id) == (item.id, s.photo, s.bbox) for s in old.sightings):
            continue
        before, after = _matches(old), _matches(item)
        if before != after:
            yield f"Match changed on {item.id} · {before} → {after}"
        if changes := list(_confidence_changes(old, item)):
            yield f"Confidence changed on {item.id} · " + " · ".join(changes)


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
    lines.extend(_match_changes(previous, current))
    lines.append("Review changes against the photos to check accuracy.")
    return "\n".join(lines)
