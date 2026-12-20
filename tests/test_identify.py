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


def size(value, source="observed", count=None, *, kind="", pairs=None):
    return {
        "value": value,
        "source": source,
        "unit": "kg",
        "count": count,
        "pairs": pairs,
        "kind": kind,
    }


def weight_station(name, *weights, **overrides):
    return station(
        name=name,
        category="Free weights",
        readings=READINGS | {"weights": list(weights)},
        **overrides,
    )


def weight_group(instances, catalog, name, **overrides):
    return group(instances, catalog, name=name, category="Free weights", is_set=True) | overrides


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
    rows = [size(10, count=2), size(12, "inferred"), size(14, count=1)]
    seen = weight_station("Dumbbells")
    survey.queue.extend(
        [
            {"detections": [seen]},
            {"detections": [seen | {"focus_box": BOX}]},
            READINGS | {"weights": rows},
            {"groups": [weight_group([[ref(a)]], "dumbbells", "Dumbbells")]},
        ]
    )
    (item,) = survey.run(a).items
    assert item.id == "dumbbells" and item.quantity == 1
    assert [q["reasoning"]["effort"] for q in survey.requests] == ["high", "high", "medium", "high"]
    assert [w.model_dump() for w in item.weights] == rows
    assert item.verify_in_person and "12 kg" in " ".join(item.checks)


def test_split_dumbbell_groups_keep_all_views_and_uncertainty_without_retry(survey):
    a, b = survey.first, survey.second
    d1, d2, d3 = ref(a), ref(a, 2), ref(b)
    first = {
        "detections": [
            weight_station(
                "Light rack", size(10, count=2), size(12, "inferred"), size(14, count=2)
            ),
            weight_station(
                "Heavy rack", size(14, count=4), size(16, count=1), bbox=BOX | {"x": 52}
            ),
        ]
    }
    second = {"detections": [weight_station("Light rack", size(10, count=2), size(12, count=2))]}
    groups = [
        weight_group([[d1, d3]], "dumbbells", "Light rack", best=d3, checks=["Check bottom row."]),
        weight_group(
            [[d2]],
            "dumbbells",
            "Heavy rack",
            count_uncertain=True,
            confidence="probable",
            checks=["Check top row."],
        ),
    ]
    groups[1]["matches"][0].update(uncertain=True, basis="Partly hidden handles")
    survey.queue.extend([first, first, second, second, {"groups": groups}])
    result = survey.run(a, b)
    (item,) = result.items
    assert item.id == "dumbbells" and item.quantity is None
    assert item.confidence == "probable"
    (mapping,) = item.mappings
    assert mapping.catalog_id == "dumbbells" and mapping.uncertain
    assert "Partly hidden handles" in mapping.basis
    assert {s.detection_id for s in item.sightings} == {d1, d2, d3}
    assert item.best_detection_id == d3 and item.best_photo == b.name
    assert item.seen_in == [a.name]
    assert [w.model_dump() for w in item.weights] == [
        size(10, count=2),
        size(12, count=2),
        size(14),
        size(16, count=1),
    ]
    assert {"Check bottom row.", "Check top row."} <= set(item.checks)
    assert any("14 kg" in check and "count" in check.lower() for check in item.checks)
    assert survey.run(a, b) == result
    assert len(survey.requests) == 5

    survey.queue.extend([first, first, second, second, {"groups": groups[::-1]}])
    assert survey.run(a, b, force=True) == result
    assert len(survey.requests) == 10


def test_split_plate_groups_preserve_both_kinds_and_catalog_entries(survey):
    a = survey.first
    bumper = size(20, count=4, kind="bumper", pairs=2)
    iron = size(20, count=2, kind="iron", pairs=1)
    scene = {
        "detections": [
            weight_station("Bumper plates", bumper),
            weight_station("Iron plates", iron),
            weight_station("Kettlebells", size(20, count=1)),
        ]
    }
    groups = [
        weight_group([[ref(a)]], "bumper-plates", "Bumper plates"),
        weight_group([[ref(a, 2)]], "weight-plates", "Iron plates"),
        weight_group([[ref(a, 3)]], "kettlebells", "Kettlebells"),
    ]
    survey.queue.extend([scene, scene, {"groups": groups}])
    kettlebells, plates = survey.run(a).items
    assert kettlebells.id == "kettlebells" and kettlebells.weights[0].count == 1
    assert plates.id == "weight-plates" and plates.quantity == 1
    assert {s.detection_id for s in plates.sightings} == {ref(a), ref(a, 2)}
    assert {m.catalog_id for m in plates.mappings} == {"bumper-plates", "weight-plates"}
    assert [w.model_dump() for w in plates.weights] == [bumper, iron]
    assert len(survey.requests) == 3


def test_duplicate_fixed_bars_within_and_across_batches(survey, monkeypatch):
    monkeypatch.setattr(ai_merge, "MAX_VISUAL_GROUP", 2)
    a = survey.first
    scene = {
        "detections": [
            weight_station("EZ bar", size(10)),
            weight_station("EZ bar", size(15)),
            weight_station("EZ bar", size(20)),
            weight_station("Straight bar", size(10)),
        ]
    }
    groups = [weight_group([[ref(a, i)]], "fixed-weight-ez-bar", "EZ bar") for i in range(1, 4)]
    groups.append(weight_group([[ref(a, 4)]], "fixed-weight-straight-bar", "Straight bar"))
    survey.queue.extend(
        [scene, scene, {"groups": groups[:2]}, {"groups": groups[2:]}, {"groups": groups}]
    )
    result = survey.run(a)
    ez, straight = result.items
    # The first batch contributes one representative to the final merge, the second two.
    parts = survey.requests[-1]["input"][0]["content"]
    assert sum(part["type"] == "input_image" for part in parts) == 3
    assert ez.id == "fixed-weight-ez-bar" and ez.quantity == 1
    assert [w.value for w in ez.weights] == [10, 15, 20]
    assert straight.id == "fixed-weight-straight-bar" and straight.quantity == 1
    assert [w.value for w in straight.weights] == [10]
    assert survey.run(a) == result
    assert len(survey.requests) == 5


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


def test_rejected_merge_is_private_and_must_pass_validation_before_reuse(survey, tmp_path, capsys):
    a = survey.first
    scene = {"detections": [station()]}
    invalid = {"groups": [group([[ref(a)]], best="unknown-id")]}
    survey.queue.extend([scene, scene, invalid, invalid])
    with pytest.raises(identify.IdentificationError, match=r"merge batch 1/1.*Power Rack"):
        survey.run(a)
    cache = tmp_path / "cache"
    assert not list((cache / "merge").glob("*.json"))
    saved = sorted((cache / "rejected/merge").glob("*/*.json"))
    assert len(saved) == 2
    for attempt, path in enumerate(saved, 1):
        raw = path.read_text()
        assert SECRET not in raw and "data:image" not in raw
        record = json.loads(raw)
        assert record["attempt"] == attempt
        assert record["result"] == invalid
        assert "Power Rack" in record["reason"]
    # A local correction to one result must still pass the same evidence checks.
    record["result"]["groups"][0]["best"] = ref(a)
    saved[1].write_text(json.dumps(record))
    result = survey.run(a)
    assert result.items[0].best_detection_id == ref(a)
    assert "recovered saved result" in capsys.readouterr().out
    assert survey.run(a) == result
    assert "cache hit" in capsys.readouterr().out
    assert len(survey.requests) == 4


def test_sensitive_invalid_merge_never_saved_or_logged(survey, tmp_path, capsys):
    a = survey.first
    scene = {"detections": [station()]}
    bad = {"groups": [group([[ref(a)]], best=SECRET)]}
    survey.queue.extend([scene, scene, bad])
    with pytest.raises(identify.IdentificationError, match="sensitive"):
        survey.run(a)
    assert not (tmp_path / "cache/rejected").exists()
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err


def test_resume_second_of_three_merge_batches(survey, capsys):
    a = survey.first
    # Mirror a 184-sighting run, including an interrupted second batch.
    scene = {
        "detections": [station(category="Accessories and other")] * 64
        + [weight_station("Dumbbells", size(10))] * 64
        + [station()] * 56
    }
    refs = sorted(ref(a, n) for n in range(1, 185))

    def batch(start, end):
        selected = {ref(a, n) for n in range(start, end)}
        return [[k] for k in refs if k in selected]

    first = group(batch(1, 65), "yoga-blocks", category="Accessories and other")
    light = weight_group(batch(65, 97), "dumbbells", "Light rack")
    heavy = weight_group(batch(97, 129), "dumbbells", "Heavy rack")
    last = group(batch(129, 185))
    survey.queue.extend([scene, scene, {"groups": [first]}, 401])
    with pytest.raises(identify.IdentificationError, match=r"merge batch 2/3.*401"):
        survey.run(a)
    capsys.readouterr()
    survey.queue.extend(
        [{"groups": [light, heavy]}, {"groups": [last]}, {"groups": [first, light, heavy, last]}]
    )
    result = survey.run(a)
    output = capsys.readouterr().out
    assert "merge batch 1/3 (64 sightings): cache hit" in output
    assert "merge batch 2/3 (64 sightings): combined 2 groups for Dumbbells" in output
    assert "merge batch 3/3 (56 sightings)" in output
    assert "merge final reconciliation (184 sightings)" in output
    assert len(survey.requests) == 7
    assert len(result.items) == 3
    assert sum(len(item.sightings) for item in result.items) == 184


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
    assert "usage:" not in captured.err
    assert "HTTP 401" in captured.err
    html = Path("dist/index.html").read_text()
    assert "Example" in html and "Power Rack" in html
    assert a.name not in html and b.name not in html
    assert all(SECRET.encode() not in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
