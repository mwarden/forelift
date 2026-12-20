"""Exercise the real SDK serializer and parser with an entirely in-memory transport."""

import hashlib
import json
from collections import deque
from types import SimpleNamespace

import httpx2
import openai
import pytest
from PIL import Image

from gym_equipment import ai_client, ai_merge, identify

SECRET = "sk-sentinel-do-not-persist"
BOX = {"x": 5, "y": 10, "width": 25, "height": 50}
CATEGORY = "Racks, benches and platforms"
READINGS = {"brand_model_note": "", "weights": [], "ranges": [], "adjustments": []}


def station(**overrides):
    return {
        "name": "Power rack",
        "category": CATEGORY,
        "bbox": BOX,
        "polygon": [],
        "highlight_note": "",
        "quantity": 1,
        "confidence": "clear",
        "basis": "Uprights and safety arms",
        "visual_cues": "Near wall",
        "readings": READINGS,
        "checks": [],
        "focus_box": None,
    } | overrides


def group(instances, catalog="power-rack", **overrides):
    return {
        "instances": instances,
        "best": instances[0][0],
        "count_uncertain": False,
        "name": "Power rack",
        "category": CATEGORY,
        "confidence": "clear",
        "is_set": False,
        "basis": "Same uprights by the wall",
        "checks": [],
        "matches": [{"catalog_id": catalog, "uncertain": False, "basis": "Visible safety arms"}],
    } | overrides


def ref(path, ordinal=1):
    return f"d-{hashlib.sha256(path.read_bytes()).hexdigest()[:12]}-{ordinal}"


@pytest.fixture
def survey(monkeypatch, tmp_path):
    queue, requests = deque(), []

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        output = queue.popleft()
        if isinstance(output, int):
            return httpx2.Response(output, json={"error": {"message": SECRET}})
        message = {
            "role": "assistant",
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "content": [{"type": "output_text", "annotations": [], "text": json.dumps(output)}],
        }
        return httpx2.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "status": "completed",
                "output": [message],
                "usage": {
                    "input_tokens": 120,
                    "output_tokens": 40,
                    "input_tokens_details": {"cached_tokens": 10},
                },
            },
        )

    def mocked(**kwargs):
        client = httpx2.Client(transport=httpx2.MockTransport(handle))
        return openai.OpenAI(http_client=client, **kwargs)

    monkeypatch.setattr(ai_client, "OpenAI", mocked)

    def run(*paths, **overrides):
        params = {
            "api_key": SECRET,
            "model": "gpt-6.3-astra",
            "units": "lb",
            "concurrency": 1,
            "work": tmp_path / "cache",
        }
        return identify.run(list(paths), **(params | overrides))

    first, second = tmp_path / "private-room.png", tmp_path / "second.png"
    for path, color in [(first, "red"), (second, "blue")]:
        Image.new("RGB", (240, 120), color).save(path)
    return SimpleNamespace(run=run, queue=queue, requests=requests, first=first, second=second)


def test_cache_audit_merge_dedup_and_rename(survey, tmp_path, capsys):
    a, b = survey.first, survey.second
    d1, d2, d3 = ref(a), ref(a, 2), ref(b)
    alias = tmp_path / "duplicate.png"
    alias.write_bytes(a.read_bytes())
    before = {"detections": [station()]}
    corrected = {"detections": [station(), station(bbox=BOX | {"x": 52})]}
    merged = {"groups": [group([[d1, d3], [d2]], best=d3)]}
    survey.queue.extend([before, corrected, before, before, merged])
    result = survey.run(a, alias, b)
    (item,) = result.items
    assert item.quantity == 2 and item.id == "power-rack"
    assert len(item.sightings) == 3 and item.best_photo == b.name
    assert item.sightings[-1].bbox.x == 52
    assert item.seen_in == [a.name]
    assert all(q["store"] is False and q["text"]["format"]["strict"] for q in survey.requests)
    assert len(survey.requests) == 5
    out = capsys.readouterr().out
    assert "240 input / 80 output" in out and "$" in out
    assert b"another-human" not in json.dumps(survey.requests).encode()
    assert a.name not in json.dumps(survey.requests)
    for value in [
        out,
        result.model_dump_json(),
        *(p.read_text() for p in tmp_path.rglob("*.json")),
    ]:
        assert SECRET not in value

    # No paid work on a rename. Labels in the result still reflect the current inputs.
    assert survey.run(alias, b).items[0].seen_in == [alias.name]
    assert len(survey.requests) == 5
    survey.queue.extend([corrected, before])
    survey.run(alias, b, audit_only=True)
    assert len(survey.requests) == 7
    assert all("overlay" in req["instructions"] for req in survey.requests[-2:])
    survey.queue.extend([before, corrected, before, before, merged])
    survey.run(alias, b, force=True)
    assert len(survey.requests) == 12


def test_focus_weights_and_inference(survey):
    a = survey.first

    def size(value, source, count=None):
        return {
            "value": value,
            "source": source,
            "unit": "kg",
            "count": count,
            "pairs": None,
            "kind": "",
        }

    rows = [size(10, "observed", 2), size(12, "inferred"), size(14, "observed", 1)]
    seen = station(name="Dumbbells", category="Free weights")
    survey.queue.extend(
        [
            {"detections": [seen]},
            {"detections": [seen | {"focus_box": BOX}]},
            READINGS | {"weights": rows},
            {
                "groups": [
                    group(
                        [[ref(a)]],
                        "dumbbells",
                        name="Dumbbells",
                        category="Free weights",
                        is_set=True,
                    )
                ]
            },
        ]
    )
    (item,) = survey.run(a).items
    assert [q["reasoning"]["effort"] for q in survey.requests] == ["high", "high", "medium", "high"]
    assert [w.model_dump() for w in item.weights] == rows
    assert item.verify_in_person and "12 kg" in " ".join(item.checks)


def test_invalid_result_retry_and_error_body_never_printed(survey, tmp_path, capsys):
    a = survey.first
    good = {"detections": [station()]}
    survey.queue.extend([{"detections": [station(bbox=BOX | {"width": 115})]}, good, 401])
    with pytest.raises(identify.IdentificationError, match="audit.*401") as error:
        survey.run(a)
    captured = capsys.readouterr()
    assert SECRET not in str(error.value) + captured.out + captured.err
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 1
    bad = {"groups": [group([[ref(a), ref(a)]])]}
    survey.queue.extend([good, bad, bad])
    with pytest.raises(identify.IdentificationError, match="merge"):
        survey.run(a)
    # Detection and audit checkpoints survive a failed merge.
    survey.queue.append({"groups": [group([[ref(a)]])]})
    assert survey.run(a).items[0].name == "Power rack"
    assert len(survey.requests) == 7


def test_reject_credential_in_model_output(survey, tmp_path):
    survey.queue.append({"detections": [station(basis=SECRET)]})
    with pytest.raises(identify.IdentificationError, match="sensitive"):
        survey.run(survey.first)
    assert not list((tmp_path / "cache").rglob("*.json"))


def test_incremental_photos_and_model_settings(survey, capsys):
    a, b = survey.first, survey.second
    scene = {"detections": [station()]}
    single = {"groups": [group([[ref(a)]])]}
    pair = {"groups": [group([[ref(a), ref(b)]])]}
    survey.queue.extend([scene, scene, single])
    survey.run(a)
    # Adding a second angle needs just two calls and a fresh merge.
    survey.queue.extend([scene, scene, pair])
    (item,) = survey.run(a, b, concurrency=2).items
    assert item.quantity == 1
    assert len(survey.requests) == 6
    # Changing unit guidance or the model changes the actual requests.
    survey.queue.extend([scene, scene, single, scene, scene, single])
    survey.run(a, units="kg")
    survey.run(a, units="kg", model="gpt-4.1")
    assert len(survey.requests) == 12
    assert all("units: kg" in r["instructions"] for r in survey.requests[-6:])
    assert "reasoning" not in survey.requests[-1]
    assert "cost unavailable" in capsys.readouterr().out


def test_reconcile_batches_and_reject_blending_conflicting_stacks(survey, monkeypatch):
    a = survey.first
    monkeypatch.setattr(ai_merge, "MAX_VISUAL_GROUP", 1)
    ids = [ref(a, i) for i in range(1, 4)]

    def machine(end):
        ranges = [{"start": 5, "end": end, "increment": 5, "unit": "kg"}] if end else []
        return station(category="Selectorized machines", readings=READINGS | {"ranges": ranges})

    photo = {"detections": [machine(50), machine(80), machine(None)]}

    def machine_group(*sightings):
        return group(
            [[s] for s in sightings],
            "pin-loaded-cable-lat-pulldown",
            category="Selectorized machines",
            name="Lat pulldown",
        )

    groups = [machine_group(k) for k in ids]
    survey.queue.extend(
        [
            photo,
            photo,
            *({"groups": [g]} for g in groups),
            {"groups": [machine_group(*ids)]},
            {"groups": groups},
        ]
    )
    items = survey.run(a).items
    assert len({i.id for i in items}) == 3
    assert sorted(r.end for i in items for r in i.stack.ranges) == [50, 80]
    assert all(i.verify_in_person for i in items if not i.stack.ranges)
    assert not survey.queue


def test_command_handoff_and_safe_retry(survey, tmp_path, monkeypatch, capsys):
    """Go through both CLI entry points with the real SDK and the mock transport."""
    import sys
    from pathlib import Path

    from gym_equipment.cli import build_app, identify_equipment
    from gym_equipment.models import Inventory

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PHOTOS_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("GYM_NAME", "Example")
    monkeypatch.setenv("CONCURRENCY", "1")
    a, b = survey.first, survey.second
    scene = {"detections": [station()]}
    merge = {"groups": [group([[ref(a), ref(b)]])]}
    survey.queue.extend([scene, scene, scene, scene, merge])
    monkeypatch.setattr(sys, "argv", ["identify_equipment"])
    identify_equipment()
    inventory = Path("equipment.json")
    previous = inventory.read_bytes()
    assert Inventory.model_validate_json(previous).items[0].quantity == 1

    survey.queue.append(401)
    monkeypatch.setattr(sys, "argv", ["identify_equipment", "--force"])
    with pytest.raises(SystemExit) as failed:
        identify_equipment()
    assert failed.value.code == 2
    assert inventory.read_bytes() == previous

    monkeypatch.setattr(sys, "argv", ["build_app"])
    build_app()
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
    html = Path("dist/index.html").read_text()
    assert "Example" in html and "Power Rack" in html
    assert a.name not in html and b.name not in html
    assert all(SECRET.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
