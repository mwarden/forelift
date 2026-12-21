"""Exercise evidence and catalog matches answer different questions."""

import pytest
from pydantic import ValidationError

from gym_equipment.guide import guide, movements, summary
from gym_equipment.models import Inventory, Item


def station(key, **fields):
    return Item.model_validate(
        {
            "id": key,
            "name": "Seated leg machine",
            "category": "Selectorized machines",
            "confidence": "uncertain",
            "basis": "The seat hides the adjustment mechanism.",
            "best_photo": "private.jpg",
            "sightings": [
                {
                    "detection_id": f"view-{key}",
                    "photo": "private.jpg",
                    "bbox": {"x": 10, "y": 10, "width": 40, "height": 40},
                }
            ],
        }
        | fields
    )


def render(*items):
    inventory = Inventory(photos=["private.jpg"], items=list(items))
    data = guide(inventory, "Demo", "lb", False, {}, {})
    return data, summary(data, inventory)


EXTENSION = {
    "name": "Leg extension",
    "level": "confirmed",
    "basis": "The diagram shows the shin lifting the roller against resistance.",
    "views": ["view-main"],
}
COMBO = "pin-loaded-leg-extension-leg-curl-combo-machine"


def test_exercise_must_cite_its_own_station():
    with pytest.raises(ValidationError, match="sightings of its own equipment"):
        station("other", movements=[EXTENSION])


def test_duplicate_observations_do_not_repeat_a_station_in_the_index():
    weaker = EXTENSION | {"name": "leg  extension", "level": "possible"}
    source = station("main", movements=[weaker, EXTENSION])
    (entry,) = movements([source])
    assert entry["availability"] == "Confirmed"
    assert [s["id"] for s in entry["sources"]] == ["main"]
    _, report = render(source)
    assert "leg  extension (Possible)" not in report


def test_clear_exercise_does_not_confirm_a_catalog_match_or_add_an_entry():
    item = station(
        "main",
        movements=[EXTENSION],
        mappings=[{"catalog_id": "pin-loaded-leg-extension", "level": "possible"}],
        alternatives=[{"catalog_id": COMBO, "basis": "A second start position is obscured."}],
        checks=["Can the roller also resist a leg curl?"],
    )
    data, report = render(item)
    (card,) = data["cards"]
    (row,) = data["checklist"]
    assert card["availability"] == row["availability"] == "Possible"
    assert row["uncertain"] and row["configuration"] == "Review match"
    assert row["options"][0]["configuration"] == "Stack unknown"
    assert len(row["alternatives"]) == 1
    assert [t["text"] for t in data["tasks"]] == item.checks
    assert card["movements"] == [
        {"name": "Leg extension", "availability": "Confirmed", "basis": EXTENSION["basis"]}
    ]
    assert row["movements"] == data["movements"]
    assert "Exercise · Leg extension (Confirmed)" in row["plain_text"]
    assert "## Exercise availability" in report
    assert f"Leg extension (Confirmed) — {EXTENSION['basis']}" in report
    assert "view-main" not in str(data) + report
    assert "private.jpg" not in str(data) + report


def test_exercise_index_keeps_strongest_evidence_and_local_source_levels():
    main = station("main", movements=[EXTENSION])
    partial = station(
        "other",
        name="Second machine",
        mappings=[{"catalog_id": COMBO, "level": "probable"}],
        movements=[
            {
                "name": "LEG-EXTENSION",
                "level": "possible",
                "basis": "The roller is visible but the movement arc is blocked.",
                "views": ["view-other"],
            },
            {
                "name": "Seated leg curl",
                "level": "probable",
                "basis": "A thigh restraint and rear ankle pad are visible.",
                "views": ["view-other"],
            },
        ],
    )
    for order in ((main, partial), (partial, main)):
        data, report = render(*order)
        extension, curl = data["movements"]
        assert extension["name"] == "Leg extension" and extension["availability"] == "Confirmed"
        assert extension["basis"] == EXTENSION["basis"]
        assert [(s["id"], s["availability"]) for s in extension["sources"]] == [
            ("main", "Confirmed"),
            ("other", "Possible"),
        ]
        assert "Second machine (Possible)" in report
        assert "Second machine · Exercise · LEG-EXTENSION (Possible) — The roller" in report
        assert curl["name"] == "Seated leg curl" and curl["availability"] == "Probable"
        tentative, unmatched = data["checklist"]
        assert "LEG-EXTENSION (Possible)" in tentative["plain_text"]
        assert unmatched["availability"] == "Unmatched"
        assert "Leg extension (Confirmed)" in unmatched["plain_text"]
        assert "Seated leg curl" not in unmatched["plain_text"]


def test_exercise_variants_stay_separate_without_changing_a_confirmed_entry():
    single = EXTENSION | {
        "name": "Single-leg extension",
        "level": "possible",
        "basis": "Two pads are visible but their linkage is hidden.",
    }
    known = station(
        "main",
        confidence="clear",
        mappings=[{"catalog_id": "pin-loaded-leg-extension"}],
        movements=[single, EXTENSION],
    )
    data, _ = render(known)
    assert [m["name"] for m in data["movements"]] == ["Leg extension", "Single-leg extension"]
    (row,) = data["checklist"]
    assert row["availability"] == "Confirmed" and not row["movements"]
    assert "Exercise ·" not in row["plain_text"]


def test_no_exercise_is_inferred_from_a_catalog_name_or_unresolved_station():
    known = station("combo", confidence="clear", mappings=[{"catalog_id": COMBO}])
    data, report = render(known, station("blocked"))
    assert not data["movements"] and "## Exercise availability" not in report
    assert all(not card["movements"] for card in data["cards"])
    assert [r["availability"] for r in data["checklist"]] == ["Confirmed", "Unmatched"]
    assert all(
        not r["movements"] and "Exercise ·" not in r["plain_text"] for r in data["checklist"]
    )


def test_second_station_with_a_distinct_possible_exercise_keeps_its_question():
    from gym_equipment.ai_merge import trim_redundant_checks

    confirmed = station("main", confidence="clear", mappings=[{"catalog_id": "power-rack"}])
    maybe = station(
        "other",
        category="Racks, benches and platforms",
        mappings=[{"catalog_id": "power-rack", "level": "possible"}],
        movements=[
            {
                "name": "Pull-up",
                "level": "possible",
                "views": ["view-other"],
                "basis": "Overhead grips partly hidden.",
            }
        ],
        checks=["Does the second rack have overhead grips?"],
    )
    trim_redundant_checks([confirmed, maybe])
    assert maybe.checks == ["Does the second rack have overhead grips?"]
