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
        view = row if level == "confirmed" else row["options"][0]
        assert view["configuration"] == "Stack unknown" and not row["ready"]
        assert "180 lb" not in view["plain_text"]
        if level != "confirmed":
            assert row["configuration"] == "Review match" and len(row["options"]) == 1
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
    assert [task["text"] for task in data["tasks"]] == [checks[0], checks[2], checks[3]]
    assert [task["priority"] for task in data["tasks"]] == [
        "Profile setup",
        "Identify equipment",
        "Optional capabilities",
    ]
    for task in data["tasks"]:
        assert f"### {task['priority']}\n\n- [ ] Bike — {task['text']}" in report


def test_deferred_and_actionable_settings_are_scoped_to_each_candidate():
    def machine(key, level):
        return equipment(
            key,
            category="Cable stations",
            mappings=[{"catalog_id": "seated-cable-row", "level": level}],
        )

    front, rear = machine("front", "probable"), machine("rear", "possible")
    unknown = equipment("unknown", category="Selectorized machines", mappings=[])
    data, report = render(front, rear, unknown)
    entry = next(row for row in data["checklist"] if row["id"] == "seated-cable-row")
    assert entry["stage"] == "review" and "Edit Machine" not in entry["plain_text"]
    settings = {t["card_id"]: t for t in data["tasks"] if t["kind"] == "configuration"}
    assert all(t["deferred"] for t in settings.values())
    assert not settings["unknown"]["requires"]
    assert len(entry["options"]) == 2
    for option in entry["options"]:
        task = settings[option["source"]["id"]]
        assert task["requires"] == [option["token"]]
        assert option["checks"] == [task["id"]]
    assert "Read the stack" not in report.split("### Deferred settings")[0]
    assert report.split("### Deferred settings")[1].count("Read the stack") == 3

    front = machine("front", "confirmed")
    data, report = render(front, rear)
    (entry,) = data["checklist"]
    assert entry["stage"] == "setup" and not entry["options"]
    (active,) = [t for t in data["tasks"] if t["kind"] == "configuration" and not t["deferred"]]
    assert active["card_id"] == "front" and entry["checks"] == [active["id"]]
    assert "### Profile setup\n\n- [ ] Front" in report


def test_mixed_plate_match_keeps_the_confirmed_setting_actionable_once():
    plates = equipment(
        "plates",
        category="Free weights",
        mappings=[
            {"catalog_id": "weight-plates"},
            {"catalog_id": "bumper-plates", "level": "possible"},
        ],
    )
    data, _ = render(plates)
    candidate, confirmed = data["checklist"]
    (task,) = [t for t in data["tasks"] if t["kind"] == "configuration"]
    assert not task["deferred"] and confirmed["checks"] == [task["id"]]
    assert candidate["stage"] == "review" and not candidate["lines"]
    assert candidate["options"][0]["checks"] == confirmed["checks"]


def test_confirmed_toggle_does_not_unlock_a_tentative_machine_on_the_same_item():
    from gym_equipment.models import BASE_CHECK

    item = equipment(
        "station",
        mappings=[{"catalog_id": "dip-bars"}, {"catalog_id": "45-leg-press", "level": "probable"}],
        checks=[BASE_CHECK],
        check_kinds={BASE_CHECK: "configuration"},
    )
    data, _ = render(item)
    rows = {row["id"]: row for row in data["checklist"]}
    assert rows["dip-bars"]["ready"] and not data["active"]
    assert data["walk"][0]["requires"] == [rows["45-leg-press"]["options"][0]["token"]]


def test_legacy_question_on_ready_item_remains_visible_without_blocking_setup():
    item = equipment("rack", "power-rack", checks=["Is there a second pair of hooks?"])
    data, _ = render(item)
    assert data["checklist"][0]["ready"]
    assert data["active"][0]["kind"] == "capability"
