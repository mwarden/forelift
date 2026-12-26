import json
import subprocess
import sys
from pathlib import Path

from gym_equipment.benchmark import comparison
from gym_equipment.builder import HERE
from gym_equipment.models import Inventory
from gym_equipment.settings import Settings, resolve_key


def test_key_precedence(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "from-environment")
    local = Path(".env")
    local.write_text("OPENAI_API_KEY=from-file\nGYM_NAME=Example\nUNITS=kg\n")
    assert resolve_key() == "from-environment"
    monkeypatch.delenv("OPENAI_API_KEY")
    assert resolve_key() == "from-file"
    monkeypatch.delenv("UNITS", raising=False)
    assert Settings.load().units == "kg"
    local.write_text("OPENAI_API_KEY=\n")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("getpass.getpass", lambda _: "from-terminal")
    assert resolve_key() == "from-terminal"


def test_commands(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("PHOTOS_DIR", str(tmp_path))
    for name in ["b.webp", "a.HEIC", "recording.mp4", ".hidden.jpg"]:
        (tmp_path / name).touch()

    def invoke(command, *args):
        return subprocess.run(
            [Path(sys.executable).with_name(command), *args],
            cwd=tmp_path,
            check=False,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
        )

    assert "--audit-only" in invoke("identify_equipment", "--help").stdout
    assert "--sample" in invoke("build_app", "--help").stdout
    result = invoke("serve_app")
    assert result.returncode == 2
    assert "No dist/index.html. Run build_app first." in result.stderr
    assert invoke("serve_app", "--port", "65536").returncode == 2
    result = invoke("identify_equipment", "--dry-run", "--limit", "1")
    assert result.returncode == 0
    assert "a.HEIC" in result.stdout and "b.webp" not in result.stdout
    assert not (tmp_path / ".work").exists()
    assert not (tmp_path / "equipment.json").exists()
    monkeypatch.setenv("UNITS", "invalid")
    assert invoke("identify_equipment", "--dry-run").returncode == 2
    assert invoke("identify_equipment", "--limit", "0").returncode == 2


def test_benchmark_counts_distinct_exercises_and_marks_legacy_data():
    raw = json.loads((HERE / "sample/equipment.json").read_text())
    for item in raw["items"]:
        item.pop("movements", None)
    legacy = Inventory.model_validate(raw)
    for item in raw["items"]:
        item["movements"] = []
    empty = Inventory.model_validate(raw)
    report = comparison(legacy, empty)
    for level in ("Confirmed", "Probable", "Possible"):
        assert f"{level} exercises · not recorded → 0" in report

    first, second = raw["items"][:2]
    for item, name, level in [
        (first, "Pull-up", "possible"),
        (second, "Pull up", "confirmed"),
        (first, "Lat pulldown", "probable"),
        (first, "Seated row", "possible"),
    ]:
        view = item["sightings"][0]["detection_id"]
        item["movements"].append(
            {"name": name, "level": level, "basis": "Visible handle.", "views": [view]}
        )
    report = comparison(empty, Inventory.model_validate(raw))
    for level in ("Confirmed", "Probable", "Possible"):
        assert f"{level} exercises · 0 → 1" in report
    assert "Newly confirmed · none" in report


def _entry(key, catalog_id, **fields):
    return {
        "id": key,
        "name": key,
        "category": "Cable stations",
        "confidence": "clear",
        "basis": "Visible hardware.",
        "mappings": [{"catalog_id": catalog_id}],
        "best_photo": "room.jpg",
        "sightings": [
            {
                "photo": "room.jpg",
                "detection_id": f"view-{key}",
                "bbox": {"x": 0, "y": 0, "width": 10, "height": 10},
            }
        ],
    } | fields


def _inventory(*items):
    return Inventory.model_validate({"photos": ["room.jpg"], "items": list(items)})


def test_benchmark_separates_profile_readiness_from_stack_category_and_counts_each_row_once():
    initial = _inventory()
    rows = [
        _entry("pulldown", "pin-loaded-cable-lat-pulldown"),
        _entry("other-pulldown", "pin-loaded-cable-lat-pulldown"),
        _entry("crossover", "pin-loaded-cable-crossover"),
        _entry(
            "leg-press",
            "pin-loaded-leg-press",
            category="Selectorized machines",
            stack={"ranges": [{"start": 10, "end": 180, "increment": 10, "unit": "lb"}]},
        ),
        _entry("bike", "bike", category="Cardio"),
    ]
    report = comparison(initial, _inventory(*rows))
    assert "Confirmed entries · 0 → 4" in report
    assert "Ready for profile entry · 0 → 2" in report
    assert "Need configuration · 0 → 2" in report
    assert "Confirmed weight-stack entries (including cables) · 0 → 3" in report
    assert "In the Pin Loaded Machines category · 0 → 1" in report
    assert "Machines with stack ranges · 0 → 1" in report


def test_benchmark_separates_warning_counts_and_verification_workload():
    bike = _entry("bike", "bike", category="Cardio", quantity=2, condition=None)
    issue = {"note": "Out of service.", "views": ["view-bike"], "unavailable_count": 1}
    one_down = bike | {
        "condition": issue,
        "checks": ["Type?", "Type?", "Can it adjust?", "What size?"],
        "check_kinds": {
            "Type?": "identity",
            "Can it adjust?": "capability",
            "What size?": "configuration",
        },
    }
    report = comparison(_inventory(bike), _inventory(one_down))
    assert "Confirmed entries · 1 → 1" in report
    assert "Ready for profile entry · 1 → 0" in report
    assert "Need configuration · 0 → 1" in report
    assert "Items with condition warnings · 0 → 1" in report
    assert "Unavailable entries · 0 → 0" in report
    assert "Verification tasks · 0 → 3" in report
    assert "Identity / capability / configuration · 0 / 0 / 0 → 1 / 1 / 1" in report

    all_down = bike | {"condition": issue | {"unavailable_count": 2}}
    report = comparison(_inventory(one_down), _inventory(all_down))
    assert "Ready for profile entry · 0 → 0" in report
    assert "Need configuration · 1 → 0" in report
    assert "Unavailable entries · 0 → 1" in report


def test_benchmark_reports_reassignments_and_cleared_matches_with_common_evidence():
    first = _entry("front", "seated-plate-loaded-chest-press")
    rear = _entry("rear", "seated-plate-loaded-chest-press", confidence="probable")
    previous = _inventory(first, rear)
    remapped = _entry("rear", "incline-bench-press-station", confidence="probable")
    report = comparison(previous, _inventory(first, remapped))
    assert "Newly confirmed · none" in report and "No longer confirmed · none" in report
    assert (
        "Match changed on rear · Seated Plate-Loaded Chest Press → Incline Bench Press Station"
        in report
    )
    report = comparison(previous, _inventory(first, rear | {"mappings": []}))
    assert "Match changed on rear · Seated Plate-Loaded Chest Press → unmatched" in report

    # A reused item ID after a new detection is insufficient to claim a remap.
    remapped["sightings"][0]["detection_id"] = "unrelated"
    assert "Match changed on" not in comparison(previous, _inventory(first, remapped))
