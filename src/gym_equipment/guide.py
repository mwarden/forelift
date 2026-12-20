"""Compose the gallery, manual entry instructions and walk-through from one inventory."""

from collections import defaultdict
from hashlib import sha256
from itertools import groupby

from .models import CATALOG, CATEGORIES, Inventory, Item, StackRange, Weight


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()[:16]


def measure(value: float, unit: str, preferred: str) -> str:
    original = f"{value:g} {unit}"
    if unit == preferred:
        return original
    converted = value * 0.45359237 if unit == "lb" else value / 0.45359237
    return f"{original} (≈ {converted:.2f} {preferred})"


def range_text(row: StackRange, units: str) -> str:
    parts = (("Range Start", row.start), ("Range End", row.end), ("Increment", row.increment))
    return " · ".join(f"{label} {measure(val, row.unit, units)}" for label, val in parts)


def sorted_weights(weights: list[Weight]) -> list[Weight]:
    return sorted(weights, key=lambda w: w.value * (0.45359237 if w.unit == "lb" else 1))


def facts(item: Item, units: str) -> list[str]:
    result = []
    weights = sorted_weights(item.weights)
    grouped = defaultdict(list)
    for w in weights:
        value = measure(w.value, w.unit, units)
        if w.count:
            value += f" × {w.count}"
        if w.pairs:
            value += f" (≈ {w.pairs:g} {'pair' if w.pairs == 1 else 'pairs'})"
        label = " ".join(filter(None, [w.source.capitalize(), w.kind]))
        grouped[label].append(value)
    for label, sizes in grouped.items():
        result.append(f"{label} · " + ", ".join(sizes))
    known = [w for w in weights if w.source != "inferred"]
    if len(known) > 1:
        result.append(
            f"Lightest known {measure(known[0].value, known[0].unit, units)} · "
            f"Heaviest known {measure(known[-1].value, known[-1].unit, units)}"
        )
    for row in item.stack.ranges:
        result.append(f"{row.source.capitalize()} · {range_text(row, units)}")
    result += [f"Adjustment · {adj}" for adj in item.stack.adjustments]
    return result


def relevant(weight: Weight, catalog_id: str) -> bool:
    if catalog_id == "bumper-plates":
        return "bumper" in weight.kind.lower()
    if catalog_id == "weight-plates":
        return "bumper" not in weight.kind.lower() and weight.kind.lower() not in {
            "unknown",
            "uncertain",
        }
    return True


def instructions(item: Item, entry: dict, units: str) -> list[str]:
    editor = entry["editor"]
    if editor == "toggle":
        return ["Enable this equipment."]
    if editor == "base_weight":
        return ["Edit Base Weight · Check the starting resistance before entering it."]
    if editor == "inventory":
        return ["Edit Inventory · Check the available options in person."]
    if editor == "stack_ranges":
        lines = [
            f"Range {i} · {range_text(row, units)}" for i, row in enumerate(item.stack.ranges, 1)
        ]
        if not lines:
            lines.append("Edit Machine · Check the stack in person or use Scan with AI.")
        lines += ["Check adjustment · " + adj for adj in item.stack.adjustments]
        return lines
    values = []
    for weight in sorted_weights(item.weights):
        if weight.source == "inferred" or not relevant(weight, entry["id"]):
            continue
        if (
            not weight.kind
            and len(item.mappings) > 1
            and entry["id"] in {"bumper-plates", "weight-plates"}
        ):
            continue
        # Keep entry values in the printed units. Conversions are for the gallery only.
        label = f"{weight.value:g} {weight.unit}"
        if editor == "weights_with_quantity" and weight.count is not None:
            label += f" (Set Qty {weight.count})"
        values.append(label)
    return ["Edit Weights · " + (", ".join(dict.fromkeys(values)) or "Check sizes in person.")]


def checklist(items: list[Item], units: str):
    by_id = defaultdict(list)
    for item in items:
        for mapping in item.mappings:
            by_id[mapping.catalog_id].append((item, mapping))
    for key, entry in CATALOG.items():
        if key not in by_id:
            continue
        matches = by_id[key]
        variants = [instructions(item, entry, units) for item, _ in matches]
        lines = variants[0]
        if any(v != lines for v in variants[1:]) or (
            len(variants) > 1 and entry["editor"] in {"base_weight", "stack_ranges"}
        ):
            lines = ["Multiple machines share this entry. Check which configuration to use."]
            for index, ((item, _), variant) in enumerate(zip(matches, variants), 1):
                lines += [f"{index}. {item.name} · " + " / ".join(variant)]
        yield {
            **entry,
            "uncertain": any(m.uncertain for _, m in matches),
            "lines": lines,
            "sources": [{"id": i.id, "name": i.name} for i, _ in matches],
        }
    for item in items:
        if not item.mappings:
            yield {
                "id": "unmatched-" + item.id,
                "category": "Needs a match",
                "name": item.name,
                "uncertain": True,
                "lines": ["Find a matching entry before enabling."],
                "sources": [{"id": item.id, "name": item.name}],
            }


def guide(
    inventory: Inventory, gym: str, units: str, sample: bool, media: dict, photos: dict
) -> dict:
    cards, tasks = [], []
    items = sorted(inventory.items, key=lambda i: (CATEGORIES.index(i.category), i.name.casefold()))
    for item in items:
        verify = item.checks or item.default_checks()
        card = {
            "id": item.id,
            "name": item.name,
            "category": item.category,
            "quantity": item.quantity,
            "brand": item.brand_model_note,
            "confidence": item.confidence,
            "basis": item.basis,
            "facts": facts(item, units),
            "mappings": item.macrofactor_name,
            "verify": verify,
            "photo": None,
            "crop": None,
            "polygon": "",
        }
        card.update(media.get(item.id, {}))
        cards.append(card)
        for task in dict.fromkeys(verify):
            tasks.append(
                {
                    "id": item.id + "-" + digest(task),
                    "name": item.name,
                    "card_id": item.id,
                    "crop": card["crop"],
                    "text": task,
                }
            )
    rows = list(checklist(items, units))
    text = [gym + " · MacroFactor checklist"]
    for category, entries in groupby(rows, key=lambda row: row["category"]):
        text += ["", category]
        for row in entries:
            text.append("[ ] " + row["name"] + (" (uncertain match)" if row["uncertain"] else ""))
            text.extend("    " + line for line in row["lines"])
    return {
        "gym": gym,
        "gym_id": digest(f"{sample}:{gym}"),
        "units": units,
        "sample": sample,
        "categories": list(dict.fromkeys(i.category for i in items)),
        "cards": cards,
        "tasks": tasks,
        "photos": photos,
        "checklist": rows,
        "checklist_text": "\n".join(text),
    }


def summary(data: dict, inventory: Inventory) -> str:
    lines = [
        f"# {data['gym']} · Equipment summary",
        "",
        (
            f"{len(inventory.photos)} input photos · {len(data['cards'])} inventory items · "
            f"{len(data['tasks'])} checks"
        ),
        "",
        "## Items by category",
        "",
    ]
    for category in data["categories"]:
        count = sum(c["category"] == category for c in data["cards"])
        lines.append(f"- {category} — {count}")
    lines += ["", "## Verify in person", ""]
    lines += [f"- [ ] {t['name']} — {t['text']}" for t in data["tasks"]] or [
        "No outstanding tasks."
    ]
    lines += ["", "## Uncertainties", ""]
    issues = []
    for item in inventory.items:
        if item.confidence != "clear":
            issues.append(f"- {item.name} ({item.confidence}) — {item.basis}")
        if not item.mappings:
            issues.append(f"- {item.name} — No established MacroFactor match.")
        for match in item.mappings:
            if match.uncertain:
                issues.append(
                    f"- {item.name} → {CATALOG[match.catalog_id]['name']} — "
                    + (match.basis or item.basis)
                )
        for w in item.weights:
            if w.source == "inferred":
                issues.append(
                    f"- {item.name} — {w.value:g} {w.unit} inferred from the pattern, unverified."
                )
    lines += issues or ["See the checks above." if data["tasks"] else "None."]
    lines += ["", "## Photo highlights", ""]
    lines += [
        f"- {c['name']} — " + ("Polygon" if c["polygon"] else "Photo excluded")
        for c in data["cards"]
        if c["polygon"] or not c["photo"]
    ] or ["Rectangles only."]
    return "\n".join(lines) + "\n"
