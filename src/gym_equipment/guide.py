"""Compose the gallery, manual entry instructions and walk-through from one inventory."""

import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby

from .models import (
    AVAILABILITY,
    CATALOG,
    CATEGORIES,
    LEVELS,
    Inventory,
    Item,
    Mapping,
    StackRange,
    Weight,
)

TASK_LABELS = {
    "configuration": "Profile setup",
    "identity": "Identify equipment",
    "capability": "Optional capabilities",
}
_CONNECTORS = {"a", "an", "and", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
_PROPER_WORDS = {"bosu", "bulgarian", "coaster", "nordic", "pilates", "roman", "smith", "swiss"}


def _is_acronym(word: str) -> bool:
    return (
        word.isalpha() and word.isupper() and (len(word) <= 3 or not re.search(r"[AEIOUY]", word))
    )


def _lower_part(part: str, *, is_first_word: bool, is_first_part: bool) -> str:
    if not part or not any(ch.isalpha() for ch in part):
        return part
    if _is_acronym(part) or part.casefold() in _PROPER_WORDS:
        return part
    if any(ch.isupper() for ch in part[1:]):
        return part
    if is_first_word and is_first_part:
        return part
    return part.lower()


def normalize_name(name: str) -> str:
    """Normalize Title Case equipment names to sentence case while preserving acronyms and proper nouns."""
    words = name.split()
    content = [
        w for w in words if any(ch.isalpha() for ch in w) and w.casefold() not in _CONNECTORS
    ]
    if len(content) < 2:
        return name
    parts = [p for w in content for p in w.split("-") if any(ch.isalpha() for ch in p)]
    if not all(p[0].isupper() for p in parts):
        return name
    result = []
    for word_index, word in enumerate(words):
        if "-" in word:
            subparts = word.split("-")
            normalized = []
            for part_index, part in enumerate(subparts):
                if part_index == 0 and len(part) == 1 and part.isupper():
                    normalized.append(part)
                else:
                    normalized.append(
                        _lower_part(
                            part, is_first_word=word_index == 0, is_first_part=part_index == 0
                        )
                    )
            result.append("-".join(normalized))
        else:
            result.append(_lower_part(word, is_first_word=word_index == 0, is_first_part=True))
    return " ".join(result)


def normalize_brand(text: str) -> str:
    """Convert shouting all-caps brand words to Title Case while preserving acronyms and model codes."""
    if not text:
        return ""
    return re.sub(
        r"\b[A-Z]{4,}\b",
        lambda m: m.group(0).capitalize() if re.search(r"[AEIOUY]", m.group(0)) else m.group(0),
        text,
    )


def display_names(items: list[Item]) -> dict[str, str]:
    """Return normalized functional names, disambiguating duplicate names across distinct items."""
    seen: dict[str, str] = {}
    for item in items:
        seen.setdefault(item.id, normalize_name(item.name))
    counts = Counter(name.casefold() for name in seen.values())
    ordinals: dict[str, int] = defaultdict(int)
    resolved: dict[str, str] = {}
    for item_id, base in seen.items():
        key = base.casefold()
        if counts[key] > 1:
            ordinals[key] += 1
            resolved[item_id] = f"{base} ({ordinals[key]})"
        else:
            resolved[item_id] = base
    return resolved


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


def _entry_weights(item: Item, entry: dict) -> list[Weight]:
    plates = entry["id"] in {"bumper-plates", "weight-plates"}
    return [
        w
        for w in sorted_weights(item.weights)
        if relevant(w, entry["id"]) and (w.kind or len(item.mappings) == 1 or not plates)
    ]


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
    for weight in _entry_weights(item, entry):
        if weight.source == "inferred":
            continue
        # Keep entry values in the printed units. Conversions are for the gallery only.
        label = f"{weight.value:g} {weight.unit}"
        if editor == "weights_with_quantity" and weight.count is not None:
            label += f" (Set Qty {weight.count})"
        values.append(label)
    return ["Edit Weights · " + (", ".join(dict.fromkeys(values)) or "Check sizes in person.")]


def _priority(item: Item) -> int:
    return min((LEVELS.index(item.match_level(m)) for m in item.mappings), default=len(LEVELS))


def _alternatives(items: list[Item]) -> list[dict]:
    choices = {}
    for item in items:
        for choice in item.alternatives:
            choices[choice.catalog_id] = {
                "name": CATALOG[choice.catalog_id]["name"],
                "basis": choice.basis,
            }
    return list(choices.values())


def movements(
    items: list[Item], *, include_sources: bool = True, names: dict[str, str] | None = None
) -> list[dict]:
    """List distinct exercises and their supporting equipment, strongest evidence first."""
    # Rank only the evidence for the exercise. A clear movement can come from
    # an unidentified machine, and a known machine may have no visible movement.
    labels = names or display_names(items)
    evidence = sorted(
        ((m, item) for item in items for m in item.movements),
        key=lambda pair: (LEVELS.index(pair[0].level), pair[0].name.casefold(), pair[1].id),
    )
    by_name = {}
    for movement, item in evidence:
        key = movement.key
        availability = movement.level.capitalize()
        if key not in by_name:
            by_name[key] = {
                "name": movement.name,
                "availability": availability,
                "basis": movement.basis,
            }
        if include_sources:
            sources = by_name[key].setdefault("sources", [])
            if not any(source["id"] == item.id for source in sources):
                sources.append(
                    {"id": item.id, "name": labels[item.id], "availability": availability}
                )
    return list(by_name.values())


def _condition(item: Item) -> str:
    """Show what was observed without assuming unmarked units work."""
    if not item.condition:
        return ""
    seen = f"{item.quantity} seen" if item.quantity else "Total unknown"
    count = item.condition.unavailable_count
    marked = f"{count} marked unavailable" if count else "Unavailable count unknown"
    return f"{seen} · {marked}. {item.condition.note}"


def _warnings(items: list[Item], names: dict[str, str]) -> list[str]:
    return [
        (f"{names[item.id]} · " if len(items) > 1 else "") + _condition(item)
        for item in items
        if item.condition
    ]


def _configuration(item: Item, entry: dict) -> tuple[str, bool]:
    """Return the editor status and whether all necessary values are known."""
    editor = entry["editor"]
    if editor == "stack_ranges":
        if not item.stack.ranges:
            return "Stack unknown", False
        if item.stack.adjustments:
            return "Check adjustments", False
        return "Stack recorded", True
    if editor == "base_weight":
        return "Starting resistance unknown", False
    if editor == "inventory":
        return "Options unknown", False
    if editor == "toggle":
        return "Ready", True
    weights = _entry_weights(item, entry)
    if not weights:
        if entry["category"] == "Loadable Bars":
            return "Bar weight unknown", False
        return "Weights unknown", False
    if any(w.source == "inferred" for w in weights):
        return "Sizes to verify", False
    if editor == "weights_with_quantity" and any(w.count is None for w in weights):
        return "Quantities unknown", False
    return "Weights recorded", True


def _setup(
    sources: list[Item], entry: dict, units: str, uncertain: bool, names: dict[str, str]
) -> tuple[str, bool, list[str]]:
    if sources[0].unavailable:
        return "Skip for now", False, ["Leave this entry off until service is restored."]
    if entry["editor"] == "toggle" and uncertain:
        return "Confirm type first", False, ["Confirm the match before enabling."]
    variants = [(_configuration(i, entry), instructions(i, entry, units)) for i in sources]
    (configuration, ready), lines = variants[0]
    if any(v != variants[0] for v in variants[1:]) or (
        len(variants) > 1 and entry["editor"] in {"base_weight", "stack_ranges"}
    ):
        lines = ["Multiple machines share this entry. Check which configuration to use."]
        for index, (item, (_, variant)) in enumerate(zip(sources, variants), 1):
            lines.append(f"{index}. {names[item.id]} · " + " / ".join(variant))
        return "Multiple configurations", False, lines
    # A specific setup question can still be outstanding even with recorded
    # values. Legacy checks without an explicit kind may concern other details.
    if ready and any(
        kind == "configuration" and item.applies_to_editor(question, entry["editor"])
        for item in sources
        for question, kind in item.check_kinds.items()
    ):
        configuration, ready = "Check configuration", False
        if entry["editor"] == "toggle":
            lines = ["Confirm the settings on a working unit before enabling."]
    elif entry["editor"] == "toggle" and all(item.condition for item in sources):
        lines = ["Enable only if a working unit is available."]
    return configuration, ready and not uncertain, lines


def _match_rank(pair: tuple[Item, Mapping]) -> tuple[bool, int]:
    item, mapping = pair
    return item.unavailable, LEVELS.index(item.match_level(mapping))


def checklist(items: list[Item], units: str, *, names: dict[str, str] | None = None):
    labels = names or display_names(items)
    by_id = defaultdict(list)
    for item in items:
        for mapping in item.mappings:
            by_id[mapping.catalog_id].append((item, mapping))
    for key, entry in CATALOG.items():
        if key not in by_id:
            continue
        matches = sorted(by_id[key], key=_match_rank)
        level = matches[0][0].match_level(matches[0][1])
        # Keep every link and warning, but never borrow settings from a weaker
        # match or an out-of-service unit.
        linked = [item for item, _ in matches]
        rank = _match_rank(matches[0])
        sources = [pair[0] for pair in matches if _match_rank(pair) == rank]
        unavailable = sources[0].unavailable
        uncertain = level != "confirmed"
        configuration, ready, lines = _setup(sources, entry, units, uncertain, labels)
        yield {
            **entry,
            "uncertain": uncertain,
            "availability": "Unavailable" if unavailable else level.capitalize(),
            "unavailable": unavailable,
            "warnings": _warnings(linked, labels),
            "configuration": configuration,
            "ready": ready,
            "basis": (matches[0][1].basis or sources[0].basis) if uncertain else "",
            "alternatives": _alternatives(sources) if uncertain else [],
            "movements": movements(linked, names=labels) if uncertain else [],
            "lines": lines,
            "sources": [
                {
                    "id": i.id,
                    "name": labels[i.id],
                    "level": i.match_level(m).capitalize(),
                    "basis": m.basis or i.basis,
                    "unavailable": i.unavailable,
                }
                for i, m in matches
            ],
        }
    for item in items:
        if not item.mappings and item.category != "Accessories and other":
            yield {
                "id": "unmatched-" + item.id,
                "category": "Needs a match",
                "name": labels[item.id],
                "uncertain": True,
                "availability": "Unmatched",
                "unavailable": item.unavailable,
                "warnings": _warnings([item], labels),
                "configuration": "No catalog entry established",
                "ready": False,
                "basis": item.basis,
                "alternatives": _alternatives([item]),
                "movements": movements([item], names=labels),
                "lines": ["No entry to enable yet."],
                "sources": [{"id": item.id, "name": labels[item.id]}],
            }


def _movement_text(movement: dict) -> str:
    return f"{movement['name']} ({movement['availability']}) — {movement['basis']}"


def _plain_text(row: dict) -> str:
    warning = f" ({row['availability']})" if row["availability"] != "Confirmed" else ""
    lines = [f"[ ] {row['name']}{warning}"]
    lines.extend("    " + line for line in row["warnings"])
    lines.extend("    " + line for line in row["lines"])
    lines.append(f"    {row['availability']} · {row['configuration']}")
    if row["basis"]:
        lines.append("    " + row["basis"])
    for alt in row["alternatives"]:
        lines.append(f"    Alternative · {alt['name']} — {alt['basis']}")
    for movement in row["movements"]:
        lines.append("    Exercise · " + _movement_text(movement))
    return "\n".join(lines)


def _accepted_view(item: Item, source: dict, row: dict, units: str, names: dict[str, str]) -> dict:
    config, ready, lines = _setup([item], row, units, False, names)
    # A rebuild may reuse a slug for a different machine. Tie acceptance
    # to the original photo evidence and identification, independent of exercises.
    evidence = item.model_dump_json(
        include={
            "id",
            "name",
            "confidence",
            "basis",
            "mappings",
            "alternatives",
            "sightings",
            "condition",
            "quantity",
        },
        exclude_computed_fields=True,
    )
    return {
        "id": row["id"],
        "name": row["name"],
        "editor": row["editor"],
        "token": digest(row["id"] + evidence),
        "source": source,
        "configuration": config,
        "stage": "ready" if ready else "setup",
        "lines": lines,
        "plain_text": _plain_text(
            row
            | {
                "availability": f"Accepted here · {source['level']} match",
                "configuration": config,
                "basis": source["name"],
                "alternatives": [],
                "lines": lines,
            }
        ),
    }


def _profile_views(rows: list[dict], items: list[Item], names: dict[str, str], units: str):
    """Prepare the initial checklist and the settings for each selectable source.

    Acceptance is a local decision about one machine and one catalog entry.
    Do not carry over another candidate's stack, even if it ranked higher.
    """
    by_id = {i.id: i for i in items}
    setup = defaultdict(list)
    candidates = defaultdict(list)
    for row in rows:
        confirmed = row["availability"] == "Confirmed"
        row["stage"] = "ready" if row["ready"] else "setup" if confirmed else "review"
        row["options"] = []
        for source in row["sources"]:
            item = by_id[source["id"]]
            if item.unavailable or row["availability"] == "Unmatched":
                continue
            if confirmed:
                if source["level"] == "Confirmed":
                    setup[item.id].append(row)
                continue
            option = _accepted_view(item, source, row, units, names)
            source["token"] = option["token"]
            row["options"].append(option)
            candidates[item.id].append(row)
            if option["stage"] == "setup":
                setup[item.id].append(option)
        if row["options"]:
            row["configuration"] = "Review match"
            row["lines"] = []
        row["plain_text"] = _plain_text(row)
    return setup, candidates


def guide(
    inventory: Inventory, gym: str, units: str, sample: bool, media: dict, photos: dict
) -> dict:
    cards = []
    tasks = {kind: [] for kind in TASK_LABELS}
    # Show the best-supported equipment first within each gallery section.
    # Section order follows its strongest item. The checklist keeps catalog order.
    items = sorted(
        inventory.items,
        key=lambda i: (
            _priority(i),
            CATEGORIES.index(i.category),
            normalize_name(i.name).casefold(),
        ),
    )
    names = display_names(items)
    rows = list(checklist(items, units, names=names))
    setup, candidates = _profile_views(rows, items, names, units)
    entry_by_source = {source["id"]: row["id"] for row in rows for source in row["sources"]}
    for item in items:
        verify = item.checks
        name = names[item.id]
        card = {
            "id": item.id,
            "name": name,
            "category": item.category,
            "quantity": item.quantity,
            "condition": _condition(item),
            "unavailable": item.unavailable,
            "brand": normalize_brand(item.brand_model_note),
            "confidence": item.confidence,
            "availability": AVAILABILITY[item.confidence].capitalize(),
            "movements": movements([item], include_sources=False, names=names),
            "alternatives": _alternatives([item]),
            "basis": item.basis,
            "facts": facts(item, units),
            "mappings": item.macrofactor_name,
            "verify": verify,
            "entry_id": entry_by_source.get(item.id),
            "photo": None,
            "crop": None,
            "polygon": "",
        }
        card.update(media.get(item.id, {}))
        cards.append(card)
        for n, task in enumerate(verify):
            if task in verify[:n]:
                continue
            kind = item.check_kind(n)
            task_id = item.id + "-" + digest(task)
            settings = (
                [view for view in setup[item.id] if item.applies_to_editor(task, view["editor"])]
                if kind == "configuration"
                else []
            )
            # Older guides didn't distinguish optional details from settings.
            # A free-form question on a ready entry still belongs in the walk.
            if settings and all(v["stage"] == "ready" for v in settings):
                kind = "capability"
                settings = []
            settings = [view for view in settings if view["stage"] == "setup"]
            for view in settings:
                view.setdefault("checks", []).append(task_id)
            # No setup question is actionable without an eligible match.
            # Retain all of them in the private report for later corrections.
            deferred = kind == "configuration" and all("token" in v for v in settings)
            tasks[kind].append(
                {
                    "id": task_id,
                    "name": name,
                    "card_id": item.id,
                    "crop": card["crop"],
                    "text": task,
                    "kind": kind,
                    "priority": TASK_LABELS[kind],
                    "deferred": deferred,
                    "requires": [v["token"] for v in settings if "token" in v] if deferred else [],
                    "entries": [
                        {"id": v["id"], "name": v["name"], "token": v.get("token")}
                        for v in settings
                    ],
                    "candidates": [{"id": r["id"], "name": r["name"]} for r in candidates[item.id]]
                    if kind == "identity"
                    else [],
                }
            )
        if (
            verify
            and not card["entry_id"]
            and not any(item.check_kind(n) != "configuration" for n in range(len(verify)))
        ):
            card["verify"] = []
    for row in rows:
        for source in row["sources"]:
            source["crop"] = media.get(source["id"], {}).get("crop")
    labeled_photos = {
        url: [{**view, "name": names.get(view["id"], view["name"])} for view in views]
        for url, views in photos.items()
    }
    questions = [task for group in tasks.values() for task in group]
    return {
        "gym": gym,
        "gym_id": digest(f"{sample}:{gym}"),
        "units": units,
        "sample": sample,
        "categories": list(dict.fromkeys(i.category for i in items)),
        "cards": cards,
        "movements": movements(items, names=names),
        "tasks": questions,
        "walk": [t for t in questions if not t["deferred"] or t["requires"]],
        "active": [t for t in questions if not t["deferred"]],
        "task_labels": TASK_LABELS,
        "photos": labeled_photos,
        "checklist": rows,
    }


def summary(data: dict, inventory: Inventory) -> str:
    lines = [
        f"# {data['gym']} · Equipment summary",
        "",
        (
            f"{len(inventory.photos)} input photos · {len(data['cards'])} inventory items · "
            f"{len(data['active'])} active checks · "
            f"{len(data['tasks']) - len(data['active'])} deferred settings"
        ),
        "",
        "## Items by category",
        "",
    ]
    for category in data["categories"]:
        count = sum(c["category"] == category for c in data["cards"])
        lines.append(f"- {category} — {count}")
    warnings = [f"- {c['name']} — {c['condition']}" for c in data["cards"] if c["condition"]]
    if warnings:
        lines += ["", "## Equipment condition", "", *warnings]
    lines += ["", "## Before your visit", ""]
    for stage, heading in (("ready", "Ready for profile entry"), ("setup", "Needs setup")):
        rows = [r for r in data["checklist"] if r["stage"] == stage]
        if rows:
            lines += [f"### {heading} ({len(rows)})", ""]
            for row in rows:
                detail = " / ".join(row["lines"]) if stage == "ready" else row["configuration"]
                lines.append(f"- {row['name']} — {detail}")
            lines.append("")
    for status in ("Probable", "Possible", "Unmatched", "Unavailable"):
        rows = [r for r in data["checklist"] if r["availability"] == status]
        if rows:
            lines += [f"### {status} ({len(rows)})", ""]
            for row in rows:
                alternatives = ", ".join(a["name"] for a in row["alternatives"])
                note = f" · Alternatives include {alternatives}" if alternatives else ""
                lines.append(f"- {row['name']} — {row['configuration']}{note}")
            lines.append("")
    lines += ["## Verify in person", ""]
    active = data["active"]
    for priority, tasks in groupby(active, key=lambda task: task["priority"]):
        lines += [f"### {priority}", ""]
        lines += [f"- [ ] {t['name']} — {t['text']}" for t in tasks]
        lines.append("")
    if not active:
        lines.append("No outstanding tasks.")
    deferred = [t for t in data["tasks"] if t["deferred"]]
    if deferred:
        lines += [
            "### Deferred settings",
            "",
            "Check these only after you identify the equipment and confirm it is available.",
            "",
        ]
        lines += [f"- {t['name']} — {t['text']}" for t in deferred]
    if data["movements"]:
        lines += ["", "## Exercise availability", ""]
        for movement in data["movements"]:
            lines.append("- " + _movement_text(movement))
            equipment = []
            for source in movement["sources"]:
                label = source["name"]
                if source["availability"] != movement["availability"]:
                    label += f" ({source['availability']})"
                equipment.append(label)
            lines.append("  - Equipment · " + ", ".join(equipment))
    lines += ["", "## Uncertainties", ""]
    issues = []
    for card in data["cards"]:
        for movement in card["movements"]:
            if movement["availability"] != "Confirmed":
                issues.append(f"- {card['name']} · Exercise · " + _movement_text(movement))
    names = {card["id"]: card["name"] for card in data["cards"]}
    for item in inventory.items:
        label = names.get(item.id, normalize_name(item.name))
        if item.confidence != "clear":
            issues.append(f"- {label} ({item.confidence}) — {item.basis}")
        if not item.mappings:
            issues.append(f"- {label} — No established MacroFactor match.")
        for match in item.mappings:
            if item.match_level(match) != "confirmed":
                issues.append(
                    f"- {label} → {CATALOG[match.catalog_id]['name']} "
                    f"({item.match_level(match).capitalize()} match) — "
                    + (match.basis or item.basis)
                )
        for w in item.weights:
            if w.source == "inferred":
                issues.append(
                    f"- {label} — {w.value:g} {w.unit} inferred from the pattern, unverified."
                )
    lines += issues or ["See the checks above." if data["tasks"] else "None."]
    lines += ["", "## Photo highlights", ""]
    lines += [
        f"- {c['name']} — " + ("Polygon" if c["polygon"] else "Photo excluded")
        for c in data["cards"]
        if c["polygon"] or not c["photo"]
    ] or ["Rectangles only."]
    return "\n".join(lines) + "\n"
