"""Independent false-positive review of weak detections."""

from base64 import b64decode
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from gym_equipment import ai_client
from gym_equipment.ai_challenge import Assessment, Challenge, _check, _needs_challenge, challenge
from gym_equipment.ai_client import EvidenceError, Requests
from gym_equipment.ai_consistency import Target
from gym_equipment.ai_merge import Group
from gym_equipment.ai_vision import Detection, Observation, Readings
from gym_equipment.models import Box, Item, Sighting

EDGE = Box(x=82, y=92, width=18, height=8)
CENTER = Box(x=30, y=35, width=20, height=30)


def target(*keys, confidence="uncertain", category="Cardio", box=EDGE):
    name = "private.png"
    item = Item(
        id="prior-guess",
        name="Prior guess",
        category=category,
        confidence=confidence,
        basis="Earlier report",
        mappings=[{"catalog_id": "ez-bar", "level": "possible"}],
        best_photo=name,
        sightings=[Sighting(detection_id=k, photo=name, bbox=box) for k in keys],
    )
    group = Group.model_construct(best=keys[0], instances=[list(keys)], is_set=False)
    readings = Readings(brand_model_note="", weights=[], ranges=[], adjustments=[])
    data = Detection.model_construct(name=item.name, bbox=box, readings=readings)
    return Target(item, group, None, {k: Observation(name, data, {}) for k in keys})


def test_only_challenge_questionable_physical_items():
    assert _needs_challenge(target("a", "b", box=CENTER))
    assert _needs_challenge(target("a", confidence="probable"))
    assert _needs_challenge(target("a", confidence="probable", category="Free weights", box=CENTER))
    thin = Box(x=40, y=50, width=3, height=30)
    assert _needs_challenge(target("a", confidence="probable", box=thin))
    protected = target("a")
    protected.views["a"].data.readings.adjustments = ["Adjustment knob"]
    family = target("b")
    family.group.is_set = True
    skip = [
        protected,
        family,
        target("c", confidence="clear"),
        target("d", confidence="probable", box=CENTER),
        target("e", "f", confidence="probable"),
    ]
    assert challenge(None, skip, {}, "Batch") == {}


def test_assessments_must_cover_targets_and_cite_their_own_views():
    targets = {"a": target("a", "b"), "c": target("c")}
    one = Assessment(ref="a", verdict="artifact", basis="Pattern continues.", views=["a", "b"])
    two = Assessment(ref="c", verdict="equipment", basis="Attached handles.", views=["c"])
    _check(Challenge(assessments=[two, one]), targets)
    for rows in (
        [one],
        [one, one],
        [one, two.model_copy(update={"ref": "b"})],
        [one, two.model_copy(update={"views": ["b"]})],
        [one.model_copy(update={"views": ["b"]}), two],
    ):
        with pytest.raises(EvidenceError):
            _check(Challenge(assessments=rows), targets)


def test_challenge_uses_only_unmarked_pixels_and_reuses_validated_results(monkeypatch, tmp_path):
    path = tmp_path / "private.png"
    image = Image.new("RGB", (400, 200), "red")
    image.paste("blue", (328, 184, 400, 200))
    image.save(path)
    calls = []

    def parse(**kwargs):
        calls.append(kwargs)
        ref = "foreign" if len(calls) == 1 else "a"
        row = Assessment(ref=ref, verdict="unresolved", basis="Cropped edge.", views=["a"])
        return SimpleNamespace(
            output_parsed=Challenge(assessments=[row]), status="completed", usage=None
        )

    client = SimpleNamespace(api_key="test-secret", responses=SimpleNamespace(parse=parse))
    monkeypatch.setattr(ai_client, "OpenAI", lambda **kwargs: client)
    api = Requests("gpt-6.3-astra", "lb", client.api_key, tmp_path / "cache", False, False)
    candidate = target("a")
    result = challenge(api, [candidate], {path.name: path}, "Batch 1")
    assert result[candidate.item.id].verdict == "unresolved"
    assert len(calls) == 2
    parts = calls[0]["input"][0]["content"]
    for hidden in ("prior-guess", "Prior guess", "ez-bar", "Earlier report", path.name):
        assert hidden not in str(parts)
    room, context, detail = [
        Image.open(BytesIO(b64decode(part["image_url"].split(",")[1])))
        for part in parts
        if part["type"] == "input_image"
    ]
    assert room.size == image.size and context.width > detail.width > 72
    assert context.getpixel((0, 0))[0] > 240
    assert detail.getpixel((detail.width // 2, detail.height // 2))[2] > 240
    candidate.item.name = "A changed hypothesis"
    assert challenge(api, [candidate], {path.name: path}, "Batch 2") == result
    assert len(calls) == 2
