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
