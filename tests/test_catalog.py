"""Checks for the MacroFactor Workouts iOS catalog reviewed on 2026-12-20."""

import json
import re
from importlib.resources import files
from itertools import groupby
from operator import itemgetter


def read_catalog():
    return json.loads(files("gym_equipment").joinpath("catalog.json").read_text(encoding="utf-8"))


def test_catalog_preserves_app_section_order_and_coverage():
    groups = groupby(read_catalog(), key=itemgetter("category"))
    assert [(section, len(list(rows))) for section, rows in groups] == [
        ("Free Weights", 5),
        ("Loadable Bars", 14),
        ("Fixed Weight Bars", 2),
        ("Bands & Ropes", 3),
        ("Body Weights", 2),
        ("Benches & Racks", 19),
        ("Accessories & Functional", 29),
        ("Loadable Accessories", 8),
        ("Cable Machines", 10),
        ("Plate Loaded Machines", 96),
        ("Pin Loaded Machines", 69),
        ("Cardio", 11),
        ("Other", 6),
    ]


def test_catalog_has_unique_ids_and_no_profile_settings():
    rows = read_catalog()
    assert len({row["id"] for row in rows}) == len(rows)
    assert len({row["name"] for row in rows}) == len(rows)
    for row in rows:
        assert set(row) == {"id", "name", "category", "editor"}
        assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", row["id"])
        assert row["name"] and row["name"] == row["name"].strip()


def test_editor_capabilities_follow_evidence():
    editors = {row["id"]: row["editor"] for row in read_catalog()}
    assert {key for key, value in editors.items() if value == "weights_with_quantity"} == {
        "bumper-plates",
        "dumbbells",
    }
    assert editors["buffalo-bar"] == "weights_only"
    assert editors["pin-loaded-cable-lat-pulldown"] == "stack_ranges"
    assert editors["dip-pull-up-belt-squat-belt"] == "base_weight"
    assert editors["long-resistance-bands"] == "inventory"
    assert editors["power-rack"] == "toggle"
