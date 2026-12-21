"""Check service warnings, usable profile settings, and walk-through groups."""

import pytest

from gym_equipment.guide import checklist, guide, summary
from gym_equipment.models import Inventory, Item


def equipment(key="bike", catalog_id="bike", **fields):
    return Item.model_validate(
        {
            "id": key,
            "name": key.title(),
            "category": "Cardio",
            "quantity": 1,
            "confidence": "clear",
            "basis": "Visible pedals and console.",
            "mappings": [{"catalog_id": catalog_id}],
            "best_photo": "private.jpg",
            "sightings": [
                {
                    "detection_id": "view-" + key,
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


NOTICE = {
    "note": "Out of order sign on the console.",
    "unavailable_count": 1,
    "views": ["view-bike"],
}


@pytest.mark.parametrize("level", ["confirmed", "possible"])
def test_service_warning_survives_clear_or_tentative_mapping(level):
    item = equipment(
        quantity=2, condition=NOTICE, mappings=[{"catalog_id": "bike", "level": level}]
    )
    data, report = render(item)
    (row,) = data["checklist"]
    assert row["availability"] == level.capitalize() and not row["unavailable"]
    assert row["ready"] == (level == "confirmed")
    for text in (data["cards"][0]["condition"], row["plain_text"], report):
        assert "2 seen · 1 marked unavailable" in text and NOTICE["note"] in text
    assert "view-bike" not in str(data) + report and "private.jpg" not in str(data) + report


def test_unknown_counts_and_gallery_only_warnings():
    item = equipment(
        quantity=None,
        category="Accessories and other",
        mappings=[],
        condition=NOTICE | {"unavailable_count": None},
    )
    data, report = render(item)
    assert not data["checklist"] and not data["cards"][0]["unavailable"]
    assert "Total unknown · Unavailable count unknown" in report and NOTICE["note"] in report


def test_wholly_unavailable_rows_do_not_advise_setup():
    item = equipment(condition=NOTICE)
    data, report = render(item)
    (row,) = data["checklist"]
    assert row["availability"] == "Unavailable" and row["unavailable"] and not row["ready"]
    assert "Enable" not in row["plain_text"] and "Unavailable (1)" in report
    assert "Confirmed (1)" not in report
    item.mappings = []
    (row,) = render(item)[0]["checklist"]
    assert row["availability"] == "Unmatched" and row["unavailable"] and not row["ready"]
    assert NOTICE["note"] in row["plain_text"]


@pytest.mark.parametrize("level", ["confirmed", "probable", "possible"])
def test_service_limits_block_borrowing_configuration_even_from_better_matches(level):
    key = "pin-loaded-cable-lat-pulldown"
    blocked = equipment(
        "rear",
        key,
        category="Cable stations",
        stack={"ranges": [{"start": 10, "end": 180, "increment": 10, "unit": "lb"}]},
        condition={"note": "Out of service.", "unavailable_count": 1, "views": ["view-rear"]},
    )
    front = equipment(
        "front", category="Cable stations", mappings=[{"catalog_id": key, "level": level}]
    )
    for order in ([blocked, front], [front, blocked]):
        data, _ = render(*order)
        (row,) = data["checklist"]
        assert row["availability"] == level.capitalize() and not row["unavailable"]
        assert [s["id"] for s in row["sources"]] == ["front", "rear"]
        assert row["configuration"] == "Stack unknown" and not row["ready"]
        assert "Rear · 1 seen · 1 marked unavailable" in row["plain_text"]
        assert "180 lb" not in row["plain_text"]


def test_ready_requires_complete_editor_values_and_one_configuration():
    weight = {"value": 5, "unit": "lb"}
    stack = {"ranges": [{"start": 10, "end": 180, "increment": 10, "unit": "lb"}]}
    machine = equipment(catalog_id="seated-cable-row", stack=stack)
    for item in (
        machine,
        equipment(catalog_id="barbell", weights=[weight]),
        equipment(catalog_id="dumbbells", weights=[weight | {"count": 2}]),
    ):
        assert next(checklist([item], "lb"))["ready"] is True
    for item in (
        equipment(catalog_id="long-resistance-bands"),
        equipment(catalog_id="45-leg-press"),
        equipment(catalog_id="barbell"),
        equipment(catalog_id="dumbbells", weights=[weight]),
        equipment(catalog_id="kettlebells", weights=[weight | {"source": "inferred"}]),
        equipment(catalog_id="seated-cable-row", stack=stack | {"adjustments": ["Extra pin"]}),
    ):
        assert next(checklist([item], "lb"))["ready"] is False
    other = equipment("second", "seated-cable-row", stack=stack)
    assert next(checklist([machine, other], "lb"))["ready"] is False


@pytest.mark.parametrize("kind", ["configuration", "capability"])
def test_only_an_explicit_configuration_question_blocks_otherwise_complete_settings(kind):
    question = "Is there another adjustment?"
    for item in (
        equipment(checks=[question], check_kinds={question: kind}),
        equipment(
            catalog_id="seated-cable-row",
            stack={"ranges": [{"start": 10, "end": 180, "increment": 10, "unit": "lb"}]},
            checks=[question],
            check_kinds={question: kind},
        ),
    ):
        (row,) = checklist([item], "lb")
        assert row["availability"] == "Confirmed"
        assert row["ready"] == (kind == "capability")
        assert (row["configuration"] == "Check configuration") == (kind == "configuration")


def test_verify_groups_use_question_kinds_even_after_duplicates():
    checks = ["What weight?", "What weight?", "Is this a bike?", "Does it recline?"]
    item = equipment(
        checks=checks,
        check_kinds={checks[0]: "configuration", checks[2]: "identity", checks[3]: "capability"},
    )
    data, report = render(item)
    assert [task["text"] for task in data["tasks"]] == [checks[2], checks[3], checks[0]]
    assert [task["priority"] for task in data["tasks"]] == [
        "Identify equipment",
        "Check capabilities",
        "Configure equipment",
    ]
    for task in data["tasks"]:
        assert f"### {task['priority']}\n\n- [ ] Bike — {task['text']}" in report
