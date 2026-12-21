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


def station_review(ids, **overrides):
    mechanics = {
        "views": [
            {"detection_id": key, "visible": "High cable over thigh pads", "limitations": ""}
            for key in ids
        ],
        "movement": "Seated vertical pull",
    }
    review = {
        "name": "Lat pulldown",
        "category": "Cable stations",
        "confidence": "clear",
        "basis": "Pulley and seat line up",
        "best": ids[-1],
        "is_equipment": True,
        "question": "",
        "candidates": [
            {
                "catalog_id": "pin-loaded-cable-lat-pulldown",
                "level": "confirmed",
                "views": ids,
                "support": "High cable over thigh pads",
                "limitations": "",
            }
        ],
    }
    return [mechanics, review | overrides]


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


def decision(item_id, **changes):
    return {
        "item_id": item_id,
        "action": "keep",
        "duplicate_of": None,
        "reason": "",
        "revision": None,
        "condition": None,
        "movements": [],
    } | changes


@pytest.fixture
def survey(monkeypatch, tmp_path):
    queue, requests = deque(), []
    challenge_queue, challenge_requests = deque(), []
    final_queue, final_requests = deque(), []

    def handle(request):
        body = json.loads(request.content)
        if body["text"]["format"]["name"] == "Challenge":
            challenge_requests.append(body)
            targets = [
                json.loads(p["text"]) | {"verdict": "unresolved", "basis": "Obstructed."}
                for p in body["input"][0]["content"]
                if p.get("text", "").startswith('{"ref":')
            ]
            output = challenge_queue.popleft() if challenge_queue else {"assessments": targets}
        elif body["text"]["format"]["name"] == "Consistency":
            final_requests.append(body)
            # Existing stage-specific tests leave the item decisions unchanged.
            ids = [
                json.loads(p["text"])["item_id"]
                for p in body["input"][0]["content"]
                if p.get("text", "").startswith('{"item_id":')
            ]
            output = (
                final_queue.popleft() if final_queue else {"decisions": list(map(decision, ids))}
            )
        else:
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
    return SimpleNamespace(
        run=run,
        queue=queue,
        requests=requests,
        first=first,
        second=second,
        final_requests=final_requests,
        final_queue=final_queue,
        challenge_queue=challenge_queue,
        challenge_requests=challenge_requests,
    )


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
    assert len(survey.final_requests) == 1
    survey.queue.extend([corrected, before])
    survey.run(alias, b, audit_only=True)
    assert len(survey.requests) == 7
    assert all("overlay" in req["instructions"] for req in survey.requests[-2:])
    survey.queue.extend([before, corrected, before, before, merged])
    survey.run(alias, b, force=True)
    assert len(survey.requests) == 12
    assert len(survey.final_requests) == 2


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


def test_split_dumbbell_groups_keep_availability_and_uncertain_counts_without_retry(survey):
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
    assert item.confidence == "clear"
    (mapping,) = item.mappings
    assert mapping.catalog_id == "dumbbells" and not mapping.uncertain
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
    assert not {"Check bottom row.", "Check top row."}.intersection(item.checks)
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
    # The final merge has the room and all four views, including non-representatives.
    parts = survey.requests[-1]["input"][0]["content"]
    assert sum(part["type"] == "input_image" for part in parts) == 5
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
    invalid = {"groups": [group([[ref(a)]], best="unknown-id")], "ignored": []}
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
    for key in ids:
        survey.queue.extend(station_review([key]))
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


def test_cross_photo_station_review_survives_interruption(survey, capsys):
    a, b = survey.first, survey.second
    ids = [ref(a), ref(b)]
    category = "Selectorized machines"
    scene = {"detections": [station(category=category)]}
    provisional = group([ids], category=category, matches=[], checks=["Inspect model number."])
    ignored = {"detection_id": ref(a, 2), "reason": "Storage furniture only"}
    compare = {
        "catalog_id": "seated-pin-loaded-leg-curl",
        "level": "possible",
        "views": ids,
        "support": "Knee pivot",
        "limitations": "Direction unresolved",
    }
    alternative = compare | {"level": "alternative", "catalog_id": "pin-loaded-leg-extension"}
    rejected = compare | {"level": "ruled_out", "catalog_id": "power-rack"}
    question = "Does it resist flexion or extension?"
    mechanics, review = station_review(
        ids,
        name="Seated leg machine",
        category=category,
        question=question,
        candidates=[compare, alternative, rejected],
    )
    for view in mechanics["views"]:
        view["visible"] = "Backrest and pivot"
    mechanics["movement"] = "Seated knee movement"
    audited = {"detections": [station(category=category), station(name="Storage cubby")]}
    survey.queue.extend(
        [
            scene,
            audited,
            scene,
            scene,
            {"groups": [provisional], "ignored": [ignored]},
            mechanics,
            401,
        ]
    )
    with pytest.raises(identify.IdentificationError, match="station 1/1 compare.*401"):
        survey.run(a, b)
    capsys.readouterr()
    survey.queue.append(review)
    (item,) = survey.run(a, b, concurrency=2).items
    assert "station 1/1 mechanics: cache hit" in capsys.readouterr().out
    assert item.best_photo == b.name and item.quantity == 1
    assert item.confidence == "clear" and item.name == "Seated leg machine"
    assert item.id == compare["catalog_id"]
    assert [m.level for m in item.mappings] == ["possible"]
    assert [m.catalog_id for m in item.alternatives] == [alternative["catalog_id"]]
    assert item.checks[0] == question and len(item.checks) == 2 and "stack" in item.checks[1]
    assert len(survey.requests) == 8
    assert survey.run(a, b).items == [item]


def test_machine_with_no_credible_match_is_retained(survey):
    a = survey.first
    category = "Plate-loaded machines"
    scene = {"detections": [station(category=category)]}
    key = ref(a)
    survey.queue.extend([scene, scene, {"groups": [group([[key]], category=category)]}])
    survey.queue.extend(
        station_review(
            [key],
            name="Inclined sled machine",
            category=category,
            confidence="uncertain",
            candidates=[],
            question="Are there shoulder pads?",
        )
    )
    (item,) = survey.run(a).items
    assert item.id == "inclined-sled-machine"
    assert not item.mappings and not item.alternatives
    assert item.checks == ["Are there shoulder pads?"]


def test_uncertain_extra_does_not_create_a_task_or_override_availability(survey):
    a = survey.first
    scene = {"detections": [station(name="Barbell", category="Free weights")] * 2}
    found = group(
        [[ref(a)]],
        "barbell",
        name="Barbell",
        category="Free weights",
        checks=["Inspect manufacturer lettering."],
        count_uncertain=True,
    )
    maybe = group(
        [[ref(a, 2)]],
        "barbell",
        name="Possible bar",
        category="Free weights",
        confidence="uncertain",
        checks=["Check if it is another bar."],
    )
    maybe["matches"][0]["uncertain"] = True
    survey.queue.extend([scene, scene, {"groups": [found, maybe]}])
    result = survey.run(a)
    extra = next(i for i in result.items if i.name == "Possible bar")
    main = next(i for i in result.items if i.name == "Barbell")
    assert not extra.verify_in_person and len(result.items) == 2
    assert main.quantity is None and main.checks == ["Read the available weights for Barbell."]
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_benchmark_preserves_baseline_and_compares_the_same_inputs(
    survey, tmp_path, monkeypatch, capsys
):
    import sys

    from gym_equipment.benchmark import snapshot
    from gym_equipment.cli import identify_equipment

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PHOTOS_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("CONCURRENCY", "1")
    a, b = survey.first, survey.second
    scene = {"detections": [station()]}
    ids = [ref(a), ref(b)]
    old = group([ids])
    old["matches"][0]["uncertain"] = True
    hint = {"groups": [old]}
    survey.queue.extend([scene, scene, scene, scene, hint, *station_review(ids)])
    monkeypatch.setattr(sys, "argv", ["identify_equipment"])
    identify_equipment()
    before = (tmp_path / "equipment.json").read_bytes()
    survey.queue.extend([scene, scene, scene, scene, {"groups": [group([ids])]}])
    monkeypatch.setattr(sys, "argv", ["identify_equipment", "--benchmark", "--force"])
    identify_equipment()
    output = capsys.readouterr().out
    assert "Newly confirmed · Power Rack" in output
    assert "No longer confirmed · Pin-Loaded Cable Lat Pulldown" in output
    assert SECRET not in output
    (original,) = (tmp_path / ".work/baselines").glob("*/equipment.json")
    assert original.read_bytes() == before and (tmp_path / "equipment.json").read_bytes() != before
    with pytest.raises(ValueError, match="filenames"):
        snapshot([a], [SECRET])
    b.write_bytes(a.read_bytes())
    with pytest.raises(ValueError, match="Photo evidence changed"):
        snapshot([a, b], [SECRET])


def test_final_review_recovers_function_without_claiming_a_subtype(survey, tmp_path):
    a = survey.first
    key = ref(a)
    family = "Selectorized machines"
    scene = {
        "detections": [station(name="Seated leg station", confidence="probable", category=family)]
    }
    merged = group([[key]], category=family, name="Leg machine", matches=[])
    mechanics, review = station_review(
        [key],
        name="Weight stack",
        category=family,
        confidence="uncertain",
        candidates=[],
        question="What movement does it support?",
    )
    mechanics["movement"] = "Knee movement, direction unclear"
    mechanics["views"][0]["visible"] = "Pivot at knee height and one ankle roller."
    survey.queue.extend([scene, scene, {"groups": [merged]}, mechanics, review])
    revised = decision(
        "weight-stack",
        revision={
            "name": "Seated leg machine",
            "confidence": "probable",
            "basis": "The roller and knee pivot line up with the seat.",
            "category": family,
            "identity_question": "Does the roller resist flexion or extension?",
            "capability_question": "",
            "configuration_question": "",
            "matches": [],
        },
        movements=[
            {
                "name": "Seated knee flexion or extension",
                "level": "probable",
                "views": [key],
                "basis": "Ankle roller and pivot beside the seat.",
            }
        ],
    )
    bad = revised | {"movements": [revised["movements"][0] | {"views": ["foreign"]}]}
    survey.final_queue.extend([{"decisions": [bad]}, {"decisions": [revised]}])
    (item,) = survey.run(a).items
    assert item.id == "weight-stack" and item.name == "Seated leg machine"
    assert not item.mappings and item.movements[0].level == "probable"
    assert item.sightings[0].observed_name == "Seated leg station"
    assert item.sightings[0].observed_confidence == "probable"
    assert item.checks[0].startswith("Does the roller") and "stack" in item.checks[1]
    assert list(item.check_kinds.values()) == ["identity", "configuration"]
    first, retry = survey.final_requests
    assert first["store"] is False and first["text"]["format"]["strict"]
    assert first["reasoning"]["effort"] == "high"
    content = first["input"][0]["content"]
    assert sum(p["type"] == "input_image" for p in content) == 2
    assert all(
        s in str(content)
        for s in (merged["name"], review["name"], mechanics["movement"], "Seated leg station")
    )
    assert a.name not in str(content) and "foreign" not in str(retry)
    assert "detection IDs" in retry["instructions"]
    assert len(list((tmp_path / "cache/rejected/consistency").glob("*/*.json"))) == 1
    assert survey.run(a).items == [item]
    assert len(survey.final_requests) == 2


def test_final_review_resolves_match_and_preserves_stack_task(survey):
    a = survey.first
    key = ref(a)
    scene = {"detections": [station(category="Cable stations")]}
    mechanics, review = station_review([key], question="Can the bar detach?")
    candidate = review["candidates"][0]
    candidate.update(level="probable", limitations="End of the cable obscured.")
    review["candidates"].append(
        candidate | {"catalog_id": "pin-loaded-fixed-lat-pulldown", "level": "alternative"}
    )
    survey.queue.extend(
        [scene, scene, {"groups": [group([[key]], category="Cable stations")]}, mechanics, review]
    )
    change = {
        "name": "Lat pulldown",
        "confidence": "clear",
        "category": "Cable stations",
        "identity_question": "",
        "capability_question": "",
        "configuration_question": "",
        "matches": [
            {
                "catalog_id": candidate["catalog_id"],
                "level": "confirmed",
                "views": [key],
                "basis": "A clip joins the overhead cable to the wide bar.",
            }
        ],
        "basis": "A clip joins the overhead cable to the wide bar.",
    }
    row = decision(
        candidate["catalog_id"],
        revision=change,
        movements=[
            {
                "name": "Lat pulldown",
                "level": "confirmed",
                "basis": "Long bar above the seat.",
                "views": [key],
            }
        ],
    )
    survey.final_queue.extend(
        [
            {"decisions": [row | {"revision": change | {"confidence": "uncertain"}}]},
            {"decisions": [row]},
        ]
    )
    (item,) = survey.run(a).items
    assert item.mappings[0].level == "confirmed" and not item.alternatives
    assert item.mappings[0].basis == change["basis"] and item.movements[0].views == [key]
    assert len(item.checks) == 1 and "stack" in item.checks[0] and not item.stack.ranges


def test_consistency_combines_only_identified_overlaps_and_rejects_artifacts(survey):
    a = survey.first
    scene = {
        "detections": [
            station(),
            station(bbox=BOX | {"x": 7}),
            station(bbox=BOX | {"x": 57}),
            station(name="Possible bar", category="Free weights"),
        ]
    }
    ids = [ref(a, n) for n in range(1, 5)]
    groups = [group([[k]]) for k in ids[:3]]
    groups.append(group([[ids[3]]], "ez-bar", category="Free weights", name="Possible bar"))
    survey.queue.extend([scene, scene, {"groups": groups}])
    main, overlap, neighbor = [
        "power-rack-" + hashlib.sha256(key.encode()).hexdigest()[:10] for key in ids[:3]
    ]
    duplicate = decision(
        overlap, action="duplicate", duplicate_of=main, reason="The same hooks and feet align."
    )
    artifact = decision("ez-bar", action="artifact", reason="Reflection on the floor trim.")
    survey.final_queue.extend(
        [
            {
                "decisions": [
                    decision(main),
                    duplicate | {"duplicate_of": neighbor},
                    decision(neighbor),
                    artifact,
                ]
            },
            {"decisions": [decision(main), duplicate, decision(neighbor), artifact]},
        ]
    )
    inventory = survey.run(a)
    results = {item.id: item for item in inventory.items}
    assert results.keys() == {main, neighbor}
    assert results[main].quantity == 1
    assert [s.detection_id for s in results[main].sightings] == ids[:2]
    assert results[neighbor].best_detection_id == ids[2]
    assert len(survey.final_requests) == 2


def test_consistency_cannot_discard_readings_or_hide_disagreement(survey):
    a = survey.first
    scene = {
        "detections": [
            weight_station("Dumbbells", size(10, count=2)),
            weight_station("Dumbbells", size(10, count=4)),
        ]
    }
    group_data = weight_group([[ref(a), ref(a, 2)]], "dumbbells", "Dumbbells")
    survey.queue.extend([scene, scene, {"groups": [group_data]}])
    survey.final_queue.extend(
        [
            {"decisions": [decision("dumbbells", action="artifact", reason="Glare.")]},
            {
                "decisions": [
                    decision(
                        "dumbbells",
                        revision={
                            "name": "Fixed dumbbells",
                            "confidence": "clear",
                            "basis": "Two rows of hex weights.",
                            "category": "Free weights",
                            "identity_question": "",
                            "capability_question": "",
                            "configuration_question": "",
                            "matches": [
                                {
                                    "catalog_id": "dumbbells",
                                    "level": "confirmed",
                                    "views": [ref(a)],
                                    "basis": "Fixed hex weights.",
                                }
                            ],
                        },
                    )
                ]
            },
        ]
    )
    (item,) = survey.run(a).items
    assert item.weights[0].value == 10 and item.weights[0].count is None
    assert any("different counts" in check for check in item.checks)
    assert len(survey.final_requests) == 2


def test_conflicting_stack_observations_survive_an_exclusion_attempt(survey):
    a = survey.first
    keys = [ref(a), ref(a, 2)]
    photo = {
        "detections": [
            station(
                readings=READINGS
                | {"ranges": [{"start": 5, "end": end, "increment": 5, "unit": "kg"}]}
            )
            for end in [50, 80]
        ]
    }
    survey.queue.extend(
        [
            photo,
            photo,
            {"groups": [group([keys], category="Cable stations")]},
            *station_review(keys),
        ]
    )
    key = "pin-loaded-cable-lat-pulldown"
    survey.final_queue.extend(
        [
            {"decisions": [decision(key, action="artifact", reason="A reflection.")]},
            {"decisions": [decision(key)]},
        ]
    )
    (item,) = survey.run(a).items
    assert not item.stack.ranges and any("disagree" in q for q in item.checks)
    assert len(survey.final_requests) == 2


def test_new_exercise_resolves_generic_question_without_a_catalog_match(survey):
    from gym_equipment.guide import guide

    a = survey.first
    key = ref(a)
    photo = {"detections": [station(category="Selectorized machines")]}
    survey.queue.extend(
        [
            photo,
            photo,
            {"groups": [group([[key]], category="Selectorized machines")]},
            *station_review(
                [key], category="Selectorized machines", candidates=[], name="Pull station"
            ),
        ]
    )
    movement = {
        "name": "Lat pulldown",
        "level": "confirmed",
        "views": [key],
        "basis": "High bar over thigh pads.",
    }
    survey.final_queue.append({"decisions": [decision("pull-station", movements=[movement])]})
    result = survey.run(a)
    (item,) = result.items
    assert len(item.checks) == 1 and item.checks[0].startswith("Read the stack")
    (task,) = guide(result, "Gym", "lb", False, {}, {})["tasks"]
    assert task["kind"] == "configuration" and task["deferred"] and not task["requires"]


def reviewed_match(key, catalog_id, level="confirmed"):
    return {
        "catalog_id": catalog_id,
        "level": level,
        "basis": "Bar rests on catches.",
        "views": [key],
    }


def revised_station(matches, **changes):
    return {
        "name": "Incline bench press station",
        "category": CATEGORY,
        "confidence": "clear",
        "basis": "The inclined bench has separate bar catches.",
        "matches": matches,
        "identity_question": "",
        "capability_question": "",
        "configuration_question": "",
    } | changes


@pytest.mark.parametrize("remap", [True, False])
def test_revised_identity_replaces_obsolete_mappings_and_editor_tasks(survey, remap):
    from gym_equipment.guide import checklist

    a = survey.first
    key = ref(a)
    old = "seated-plate-loaded-chest-press"
    new = "incline-bench-press-station"
    machine = "Plate-loaded machines"
    scene = {"detections": [station(category=machine)]}
    mechanics, review = station_review([key], category=machine)
    choice = review["candidates"][0] | {
        "catalog_id": old,
        "level": "probable",
        "limitations": "The rear bench overlaps.",
    }
    review["candidates"] = [
        choice,
        choice | {"catalog_id": "seated-plate-loaded-incline-press", "level": "alternative"},
    ]
    survey.queue.extend(
        [scene, scene, {"groups": [group([[key]], old, category=machine)]}, mechanics, review]
    )
    matches = [reviewed_match(key, new)] if remap else []
    survey.final_queue.append({"decisions": [decision(old, revision=revised_station(matches))]})
    result = survey.run(a)
    (item,) = result.items
    assert item.id == old and item.category == CATEGORY and not item.alternatives
    assert not item.checks and not item.check_kinds
    assert [m.catalog_id for m in item.mappings] == ([new] if remap else [])
    if remap:
        assert item.mappings[0].views == [key]
    (row,) = checklist(result.items, "lb")
    assert row["availability"] == ("Confirmed" if remap else "Unmatched")
    assert "base weight" not in str(row).lower()
    assert survey.run(a) == result and len(survey.final_requests) == 1
    assert new in str(survey.final_requests[0]["input"])
    assert "another-human" not in str(survey.final_requests[0])


@pytest.mark.parametrize(
    "invalid", ["foreign", "duplicate", "unsupported", "alternative", "identity"]
)
def test_final_review_retries_invalid_matches_and_preserves_capability_questions(survey, invalid):
    a = survey.first
    key = ref(a)
    scene = {"detections": [station()]}
    survey.queue.extend([scene, scene, {"groups": [group([[key]])]}])
    match = reviewed_match(key, "power-rack")
    change = revised_station(
        [match],
        name="Squat rack",
        capability_question="Are the safety arms removable?",
        configuration_question="Which pin positions are available?",
    )
    bad = {
        "foreign": {"matches": [match | {"views": ["foreign"]}]},
        "duplicate": {"matches": [match, match]},
        "unsupported": {"matches": [match | {"catalog_id": "another-human"}]},
        "alternative": {"matches": [match, reviewed_match(key, "squat-stand", "alternative")]},
        "identity": {"identity_question": "Is it actually a squat stand?"},
    }[invalid]
    survey.final_queue.extend(
        {"decisions": [decision("power-rack", revision=x)]} for x in (change | bad, change)
    )
    (item,) = survey.run(a).items
    assert len(survey.final_requests) == 2
    assert item.mappings[0].level == "confirmed"
    assert item.checks == [change["capability_question"], change["configuration_question"]]
    assert [item.check_kind(i) for i in range(2)] == ["capability", "configuration"]


def test_final_review_keeps_a_confirmed_mapping_with_a_service_warning(survey):
    a = survey.first
    key = ref(a)
    scene = {"detections": [station(quantity=2)]}
    survey.queue.extend([scene, scene, {"groups": [group([[key]])]}])
    notice = {"note": "One rack has a closure sign.", "unavailable_count": 1, "views": [key]}
    survey.final_queue.extend(
        {"decisions": [decision("power-rack", condition=c)]}
        for c in (notice | {"unavailable_count": 3}, notice)
    )
    (item,) = survey.run(a).items
    assert item.condition.unavailable_count == 1 and item.quantity == 2
    assert not item.unavailable and item.mappings[0].level == "confirmed"
    assert survey.run(a).items == [item] and len(survey.final_requests) == 2


@pytest.mark.parametrize("verdict", ["artifact", "unresolved", "equipment"])
def test_questionable_object_gets_a_blind_check_and_only_agreed_artifacts_are_removed(
    survey, verdict
):
    a = survey.first
    key = ref(a)
    scene = {
        "detections": [
            station(name="Possible EZ bar", confidence="uncertain", category="Free weights")
        ]
    }
    found = group(
        [[key]], "ez-bar", name="Possible EZ bar", confidence="uncertain", category="Free weights"
    )
    found["matches"][0]["uncertain"] = True
    survey.queue.extend([scene, scene, {"groups": [found]}])
    survey.challenge_queue.append(
        {
            "assessments": [
                {"ref": key, "views": [key], "basis": "Check trim continuity.", "verdict": verdict}
            ]
        }
    )
    exclude = decision(
        "ez-bar", action="artifact", reason="Repeated highlights continue across trim."
    )
    survey.final_queue.append({"decisions": [exclude]})
    result = survey.run(a)
    assert bool(result.items) == (verdict != "artifact")
    assert len(survey.final_requests) == (1 if verdict == "artifact" else 2)
    assert "Check trim continuity." in str(survey.final_requests[0]["input"])
    assert "EZ bar" not in str(survey.challenge_requests[0]) and a.name not in str(
        survey.challenge_requests[0]
    )
    assert survey.run(a) == result and len(survey.challenge_requests) == 1
