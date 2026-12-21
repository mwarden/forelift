"""Keep catalog evidence distinct from confidence in the photographed item."""

import pytest

from gym_equipment.builder import HERE
from gym_equipment.guide import checklist
from gym_equipment.models import Inventory, Item, Mapping


@pytest.mark.parametrize(
    ("confidence", "effective"),
    [
        ("clear", ["confirmed", "probable", "possible"]),
        ("probable", ["probable", "probable", "possible"]),
        ("uncertain", ["possible", "possible", "possible"]),
    ],
)
def test_catalog_tiers_are_limited_by_identification(confidence, effective):
    inventory = Inventory.model_validate_json((HERE / "sample/equipment.json").read_text())
    item = next(i for i in inventory.items if i.id == "power-rack")
    item.confidence = confidence
    item.mappings = [
        Mapping(catalog_id="power-rack"),
        Mapping(catalog_id="straight-pull-up-bar", level="probable"),
        Mapping(catalog_id="dip-bars", uncertain=True),
    ]
    names = item.macrofactor_name
    assert [m["level"] for m in names] == ["confirmed", "probable", "possible"]
    assert [m["uncertain"] for m in names] == [False, True, True]
    assert [m["effective_level"] for m in names] == effective
    assert {m["name"]: m["effective_level"].capitalize() for m in names} == {
        row["name"]: row["availability"] for row in checklist([item], "lb")
    }

    # Ignore computed summaries from older files or stale hand edits.
    data = item.model_dump()
    data["macrofactor_name"] = [{"uncertain": True}]
    assert Item.model_validate(data).macrofactor_name == names
