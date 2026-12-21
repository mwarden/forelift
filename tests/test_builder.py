import json
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from gym_equipment.builder import HERE, Corrections, build, corrected
from gym_equipment.guide import checklist, facts
from gym_equipment.imaging import crop_image, load_image
from gym_equipment.models import (
    STACK_CHECK,
    Box,
    Inventory,
    Mapping,
    Sighting,
    Stack,
    StackRange,
    Weight,
)
from gym_equipment.settings import Settings


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    inventory = Inventory.model_validate_json((HERE / "sample/equipment.json").read_text())
    Path("equipment.json").write_text(inventory.model_dump_json())
    return inventory


def test_checklist(demo):
    rows = list(checklist(demo.items, "lb"))
    assert [r["id"] for r in rows] == [
        "bumper-plates",
        "dumbbells",
        "weight-plates",
        "flat-bench",
        "power-rack",
        "pin-loaded-cable-lat-pulldown",
    ]
    assert rows[0]["lines"] == [
        "Edit Weights · 25 lb (Set Qty 2), 35 lb (Set Qty 2), 45 lb (Set Qty 2)"
    ]
    assert rows[2]["lines"] == ["Edit Weights · 10 lb"]
    assert "25 lb" not in str(rows[1])
    assert rows[-1]["uncertain"]
    assert rows[-1]["lines"] == ["Range 1 · Range Start 10 lb · Range End 170 lb · Increment 10 lb"]
    assert Inventory.model_validate_json(demo.model_dump_json()) == demo


def test_variants_and_manual_editors(demo):
    first = demo.items[0]
    other = first.model_copy(deep=True)
    other.stack = Stack(ranges=[StackRange(start=5, end=105, increment=5, unit="kg")])
    rows = list(checklist([first, other], "lb"))
    assert len(rows) == 1
    assert len(rows[0]["sources"]) == 2
    assert "Multiple machines" in rows[0]["lines"][0]
    assert "105 kg" in rows[0]["lines"][2]
    other.mappings = [
        Mapping(catalog_id=k)
        for k in ["buffalo-bar", "long-resistance-bands", "dip-pull-up-belt-squat-belt"]
    ]
    other.weights = [Weight(value=60, unit="lb", count=2)]
    bar, bands, belt = list(checklist([other], "kg"))
    assert bar["lines"] == ["Edit Weights · 60 lb"]
    assert "Edit Inventory" in bands["lines"][0]
    assert "Edit Base Weight" in belt["lines"][0]
    assert "27.22 kg" in facts(other, "kg")[0]
    other.mappings = []
    assert next(checklist([other], "lb"))["uncertain"]


def test_corrections(demo, capsys):
    changes = Corrections(
        items={
            "lat-pulldown": {
                "confidence": "clear",
                "checks": [],
                "mappings": [{"catalog_id": "pin-loaded-cable-lat-pulldown"}],
            },
            "dumbbells": {"weights": [{"value": 22.5, "unit": "lb", "source": "confirmed"}]},
            "missing": {"quantity": 2},
        }
    )
    fixed = corrected(demo, changes)
    assert "missing" in capsys.readouterr().out
    assert not fixed.items[0].verify_in_person
    assert demo.items[0].verify_in_person
    assert "22.5 lb" in str(list(checklist(fixed.items, "lb")))
    assert "22.5" not in Path("equipment.json").read_text()
    with pytest.raises(ValueError):
        corrected(demo, Corrections(items={"dumbbells": {"sightings": []}}))
    with pytest.raises(ValueError):
        corrected(demo, Corrections(exclude_photos=["missing.jpg"]))


def test_output_exclusions_and_secrets(demo, capsys, monkeypatch):
    original = Path("equipment.json")
    source = HERE / "sample/photos"
    opts = Settings(gym_name="<Example>", photos_dir=source)
    sentinel = "private-key-must-never-leak"
    monkeypatch.setenv("OPENAI_API_KEY", sentinel)
    build(opts)
    site = Path("dist")
    assert len(list(site.glob("room-*"))) == 2
    assert len(list(site.glob("crop-*"))) == 5
    assert "&lt;Example&gt;" in (site / "index.html").read_text()
    assert "Polygon" in Path("equipment-summary.md").read_text()
    for p in [*site.iterdir(), Path("equipment-summary.md")]:
        assert sentinel.encode() not in p.read_bytes()
        assert b"studio.webp" not in p.read_bytes()
    demo.items[0].sightings.append(
        Sighting(
            detection_id="new", photo="strength.webp", bbox=Box(x=12, y=35, width=20, height=40)
        )
    )
    original.write_text(demo.model_dump_json())
    Path("corrections.json").write_text(json.dumps({"exclude_photos": ["studio.webp"]}))
    build(opts)
    assert len(list(site.glob("room-*"))) == 1
    assert len(list(site.glob("crop-*"))) == 4
    assert "No photo available" in (site / "index.html").read_text()
    assert "no eligible photo for dumbbells" in capsys.readouterr().out
    (site / "secret.txt").write_text("unrelated file")
    with pytest.raises(ValueError, match="Unexpected file"):
        build(opts)
    original.write_text(original.read_text().replace("Lat pulldown", sentinel))
    with pytest.raises(ValueError, match="configured API key"):
        build(opts)
    assert sentinel not in str(capsys.readouterr())


def test_image_geometry_metadata_and_fallback(tmp_path):
    photo = tmp_path / "test.jpg"
    original = Image.new("RGB", (150, 200), "orange")
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "sensitive"
    original.save(photo, exif=exif)
    before = photo.read_bytes()
    image = load_image(photo)
    assert not image.info
    assert image.size == (200, 150)
    assert photo.read_bytes() == before
    box = Box(x=0, y=10, width=20, height=40)
    assert crop_image(image, box).size == (46, 78)
    for outline in (None, [], [[1, 2]], [[-1, 0], [15, 0], [50, 20]], [[0, 0], [2, 2], [3, 3]]):
        view = Sighting(detection_id="one", photo=photo.name, bbox=box, polygon=outline)
        assert not view.polygon
    with pytest.raises(ValidationError):
        Box(x=94, y=0, width=12, height=5)
    with pytest.raises(ValidationError):
        Inventory(photos=["../other.png"], items=[])


def test_public_allowlist_matches_only_built_assets(demo):
    build(Settings(), sample=True)
    public = Path("dist")
    lines = (public / ".assetsignore").read_text().splitlines()
    assert lines[0] == "*"
    assert set(lines[1:]) == {
        "!/" + path.name for path in public.iterdir() if path.name != ".assetsignore"
    }
    assert all(name.endswith((".html", ".js", ".css", ".webp")) for name in lines[1:])
    config = json.loads((HERE.parents[1] / "wrangler.jsonc").read_text())
    assert config["assets"] == {"directory": "./dist"}
    assert "main" not in config
    for photo in public.glob("*.webp"):
        with Image.open(photo) as image:
            assert not image.getexif() and "xmp" not in image.info
    with pytest.raises(ValueError, match="outside dist"):
        build(Settings(photos_dir=Path("dist")))


def test_clear_positive_outweighs_possible_extra_without_borrowing_settings(demo):
    proven = demo.items[0]
    proven.confidence = "clear"
    proven.mappings = [Mapping(catalog_id="pin-loaded-cable-lat-pulldown")]
    proven.stack = Stack()
    extra = proven.model_copy(deep=True)
    extra.id = "unclear-extra"
    extra.mappings = [Mapping(catalog_id="pin-loaded-cable-lat-pulldown", uncertain=True)]
    extra.stack = Stack(ranges=[StackRange(start=5, end=115, increment=5, unit="kg")])
    for order in ([extra, proven], [proven, extra]):
        (row,) = list(checklist(order, "lb"))
        assert row["availability"] == "Confirmed" and not row["uncertain"]
        assert row["configuration"] == "Stack unknown"
        assert row["sources"][0]["id"] == proven.id
        assert len(row["sources"]) == 2
        assert "115" not in str(row["lines"])


def test_possible_and_probable_are_distinct_and_hold_back_toggles(demo):
    from gym_equipment.guide import guide, summary
    from gym_equipment.models import Candidate

    item = demo.items[1]
    item.alternatives = [Candidate(catalog_id="squat-stand", basis="Rear uprights hidden")]
    item.mappings = [Mapping(catalog_id="power-rack", level="probable")]
    (row,) = list(checklist([item], "lb"))
    assert row["availability"] == "Probable" and row["uncertain"]
    assert "Enable this equipment." not in row["lines"]
    assert [a["name"] for a in row["alternatives"]] == ["Squat Stand"]
    item.confidence = "uncertain"
    (row,) = list(checklist([item], "lb"))
    assert row["availability"] == "Possible"
    data = guide(demo, "Demo", "lb", True, {}, {})
    report = summary(data, demo)
    assert "Before your visit" in report and "Alternatives include Squat Stand" in report
    assert "Squat Stand" not in [r["name"] for r in data["checklist"]]
    with pytest.raises(ValidationError, match="Duplicate mapping"):
        item.alternatives = [Candidate(catalog_id="power-rack")]
        Inventory.model_validate_json(demo.model_dump_json())


def test_unmapped_accessories_are_kept_for_recognition_only(demo):
    from gym_equipment.guide import guide

    item = demo.items[1]
    item.category = "Accessories and other"
    item.name = "Training tire"
    item.mappings = []
    item.quantity = None
    assert not item.default_checks()
    data = guide(demo, "Demo", "lb", True, {}, {})
    assert item.name in [c["name"] for c in data["cards"]]
    assert item.name not in [c["name"] for c in data["checklist"]]
    assert item.name not in [t["name"] for t in data["tasks"]]


def test_correction_resolves_alternatives_and_a_missing_stack(demo):
    from gym_equipment.models import Candidate

    first = demo.items[0]
    first.alternatives = [
        Candidate(catalog_id="seated-cable-row", basis="Low pulley partly visible")
    ]
    first.stack = Stack()
    changes = Corrections(
        items={
            first.id: {
                "mappings": [{"catalog_id": "seated-cable-row"}],
                "confidence": "clear",
                "stack": {
                    "ranges": [
                        {
                            "start": 10,
                            "end": 100,
                            "increment": 10,
                            "unit": "lb",
                            "source": "confirmed",
                        }
                    ]
                },
                "checks": [],
            }
        }
    )
    fixed = corrected(demo, changes)
    assert not fixed.items[0].alternatives and not fixed.items[0].verify_in_person
    (row,) = list(checklist([fixed.items[0]], "lb"))
    assert row["availability"] == "Confirmed" and row["configuration"] == "Stack recorded"
    assert row["name"] == "Seated Cable Row"
    assert demo.items[0].alternatives


def test_unmatched_machine_separates_identity_and_stack_checks(demo):
    item = demo.items[0]
    item.category = "Selectorized machines"
    item.mappings = []
    item.stack = Stack()
    item.quantity = None
    question, stack = item.default_checks("Is there a knee pad?")
    assert question == "Is there a knee pad?" and "stack start" in stack


def test_legacy_combined_check_is_split_for_the_guide_and_benchmark(demo):
    raw = demo.model_dump(exclude_computed_fields=True)
    first = raw["items"][0]
    first.pop("check_kinds")
    first.update(
        category="Selectorized machines",
        mappings=[],
        stack={},
        checks=["Is there a knee pad? " + STACK_CHECK],
    )
    item = Inventory.model_validate(raw).items[0]
    assert item.checks == ["Is there a knee pad?", STACK_CHECK]
    assert [item.check_kind(i) for i in range(2)] == ["identity", "configuration"]


def test_legacy_service_notice_survives_repeated_views_and_can_be_cleared(demo):
    raw = demo.model_dump(exclude_computed_fields=True)
    row = raw["items"][0]
    row.pop("condition")
    row.update(quantity=2, basis="Two towers. One tower is marked out of order.")
    view = row["sightings"][0]
    view["observed_name"] = "Tower — out of order"
    row["sightings"].append(view | {"detection_id": "second-view"})
    inventory = Inventory.model_validate(raw)
    item = inventory.items[0]
    assert item.condition.unavailable_count == 1 and not item.unavailable
    assert len(item.condition.views) == 2
    fixed = corrected(inventory, Corrections(items={item.id: {"condition": None}}))
    assert Inventory.model_validate_json(fixed.model_dump_json()).items[0].condition is None
    assert item.condition
    for s in row["sightings"]:
        s["observed_name"] = "Tower not marked out of order"
    row["basis"] = "Two working towers."
    assert Inventory.model_validate(raw).items[0].condition is None


def test_manual_conditions_and_questions_must_belong_to_the_right_item(demo):
    item = demo.items[0]
    issue = {"note": "Out of service.", "unavailable_count": 1, "views": [item.best.detection_id]}
    for patch in (
        {"condition": issue | {"views": ["foreign"]}},
        {"condition": issue | {"unavailable_count": 2}},
        {"check_kinds": {"Does another station adjust?": "capability"}},
    ):
        with pytest.raises(ValidationError):
            corrected(demo, Corrections(items={item.id: patch}))
    question = item.checks[0]
    item.check_kinds = {question: "identity"}
    repaired = corrected(demo, Corrections(items={item.id: {"checks": []}}))
    assert not repaired.items[0].check_kinds


def test_name_and_brand_normalization_and_disambiguation(demo):
    from gym_equipment.guide import guide, normalize_brand, normalize_name, summary

    assert normalize_name("Decline Abdominal Bench") == "Decline abdominal bench"
    assert normalize_name("Dual-Stack Cable Crossover") == "Dual-stack cable crossover"
    assert (
        normalize_name("Rig-Mounted Straight Pull-Up Bars") == "Rig-mounted straight pull-up bars"
    )
    assert normalize_name("Ab Coaster") == "Ab Coaster"
    assert normalize_name("EZ Curl Bar") == "EZ curl bar"
    assert normalize_name("T-Bar Row") == "T-bar row"
    assert normalize_name("Squat rack") == "Squat rack"

    assert normalize_brand("MATRIX") == "Matrix"
    assert normalize_brand("VALOR FITNESS") == "Valor Fitness"
    assert normalize_brand("TRX") == "TRX"
    assert normalize_brand("S22i") == "S22i"
    assert normalize_brand("Octane Fitness") == "Octane Fitness"

    first = demo.items[0].model_copy(deep=True)
    first.id = "machine-a"
    first.name = "Selectorized Weight-Stack Station"
    first.brand_model_note = "VALOR FITNESS"
    second = demo.items[0].model_copy(deep=True)
    second.id = "machine-b"
    second.name = "Selectorized weight-stack station"
    second.sightings[0].detection_id = "studio-9"
    for movement in second.movements:
        movement.views = ["studio-9"]
    inv = Inventory(photos=demo.photos, items=[first, second])
    photos = {
        "room-a.webp": [
            {"id": "machine-a", "name": first.name, "bbox": first.bbox.model_dump(), "polygon": ""},
            {
                "id": "machine-b",
                "name": second.name,
                "bbox": second.bbox.model_dump(),
                "polygon": "",
            },
        ]
    }
    data = guide(inv, "Demo", "lb", False, {}, photos)
    assert [c["name"] for c in data["cards"]] == [
        "Selectorized weight-stack station (1)",
        "Selectorized weight-stack station (2)",
    ]
    assert data["cards"][0]["brand"] == "Valor Fitness"
    assert [v["name"] for v in data["photos"]["room-a.webp"]] == [
        "Selectorized weight-stack station (1)",
        "Selectorized weight-stack station (2)",
    ]
    report = summary(data, inv)
    assert "Selectorized weight-stack station (1)" in report
    assert "Selectorized weight-stack station (2)" in report
