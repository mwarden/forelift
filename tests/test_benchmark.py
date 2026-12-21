"""Per-item benchmark details use shared photo evidence, separate from profile totals."""

from gym_equipment.benchmark import comparison
from gym_equipment.models import Inventory


def _item(key, *views, confidence="clear", matches=()):
    return {
        "id": key,
        "name": "Angled bar",
        "category": "Free weights",
        "confidence": confidence,
        "basis": "Visible grip.",
        "mappings": [{"catalog_id": name, "level": level} for name, level in matches],
        "best_photo": "5.webp",
        "sightings": [
            {
                "photo": "5.webp",
                "detection_id": view,
                "bbox": {"x": 10, "y": 10, "width": 10, "height": 10},
            }
            for view in views
        ],
    }


def _inventory(*items):
    return Inventory.model_validate({"photos": ["5.webp"], "items": list(items)})


def test_missing_sightings_report_the_old_item_without_asserting_it_was_a_false_positive():
    bar = _item("bar", "view-1", confidence="uncertain", matches=[("ez-bar", "possible")])
    previous = _inventory(bar, _item("duplicate", "view-2"), _item("rear", "view-3", "view-4"))
    current = _inventory(_item("merged", "view-2", "view-3"), _item("renamed", "view-4"))
    report = comparison(previous, current)
    assert "No longer listed · bar · 5.webp · Angled bar · EZ Bar" in report
    assert report.count("No longer listed") == 1
    assert "false positive" not in report.lower()


def test_equipment_confidence_changes_with_or_without_a_catalog_entry():
    previous = _inventory(_item("bar", "view-1", confidence="uncertain"))
    current = _inventory(_item("bar", "view-1", confidence="probable"))
    assert "Confidence changed on bar · Equipment Possible → Probable" in comparison(
        previous, current
    )
    report = comparison(
        current, _inventory(_item("bar", "view-1", matches=[("ez-bar", "probable")]))
    )
    assert "Match changed on bar · unmatched → EZ Bar" in report
    assert "Confidence changed on bar · Equipment Probable → Confirmed" in report


def test_mapping_confidence_changes_survive_reordering_and_stronger_matches_elsewhere():
    strong = _item("other", "view-2", matches=[("straight-pull-up-bar", "confirmed")])
    before = [("straight-pull-up-bar", "possible"), ("dip-bars", "probable")]
    after = [("dip-bars", "probable"), ("straight-pull-up-bar", "probable")]
    previous = _inventory(strong, _item("rack", "view-1", matches=before))
    current = _inventory(strong, _item("rack", "view-1", matches=after))
    report = comparison(previous, current)
    assert "Newly confirmed · none" in report
    assert "Match changed on" not in report
    assert "Confidence changed on rack · Straight Pull-Up Bar match Possible → Probable" in report
    assert "Dip Bars match" not in report
    assert "Confidence changed" not in comparison(current, current)


def test_reused_detection_id_at_a_different_location_cannot_establish_a_change():
    previous = _inventory(_item("bar", "view-1", confidence="probable"))
    new = _item("bar", "view-1", matches=[("ez-bar", "confirmed")])
    new["sightings"][0]["bbox"]["x"] = 70
    report = comparison(previous, _inventory(new))
    assert "No longer listed" not in report
    assert "Match changed on" not in report
    assert "Confidence changed" not in report
