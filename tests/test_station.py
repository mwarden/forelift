"""Exercise the two station passes, including validation of their checkpoints."""

from base64 import b64decode
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from gym_equipment import ai_client
from gym_equipment.ai_client import EvidenceError, Requests
from gym_equipment.ai_merge import Group
from gym_equipment.ai_station import (
    Mechanics,
    StationReview,
    _check_mechanics,
    _check_review,
    review_station,
)
from gym_equipment.ai_vision import Detection, Observation
from gym_equipment.models import Box

MECHANICS = {
    "views": [
        {"detection_id": "a", "visible": "Pivot by the seat", "limitations": "Roller hidden"},
        {"detection_id": "b", "visible": "Ankle roller", "limitations": "Start position hidden"},
        {"detection_id": "c", "visible": "", "limitations": "Working parts blocked"},
    ],
    "movement": "A seated knee movement. Direction unclear.",
}
PRIMARY = {
    "catalog_id": "seated-pin-loaded-leg-curl",
    "level": "possible",
    "views": ["a", "b"],
    "support": "Knee pivot and ankle roller.",
    "limitations": "Resistance direction hidden.",
}
OTHER = PRIMARY | {
    "catalog_id": "pin-loaded-leg-extension",
    "level": "alternative",
    "limitations": "Shin contact unclear.",
}
REVIEW = {
    "name": "Seated leg machine",
    "category": "Selectorized machines",
    "confidence": "clear",
    "basis": "Seat with knee lever.",
    "best": "b",
    "is_equipment": True,
    "question": "Does the lever resist bending the knee or extending it?",
    "candidates": [PRIMARY, OTHER],
}


def test_station_reviews_originals_and_caches_independently(monkeypatch, tmp_path):
    photos, observations = {}, {}
    for filename, color in [("private.png", "red"), ("other.png", "blue")]:
        photos[filename] = tmp_path / filename
        Image.new("RGB", (480, 320), color).save(photos[filename])
    for index, key in enumerate("abc"):
        station = Detection.model_construct(
            name="Prior guess", bbox=Box(x=10 + 25 * index, y=20, width=10, height=10)
        )
        observations[key] = Observation(
            "private.png" if key == "a" else "other.png", station, {"thumbnail": "unused"}
        )
    group = Group.model_construct(name="Prior guess", instances=[["a", "b"], ["c"]])

    requests = []
    replies = iter([MECHANICS, REVIEW | {"best": "foreign"}, REVIEW])

    def parse(**kwargs):
        requests.append(kwargs)
        result = kwargs["text_format"].model_validate(next(replies))
        return SimpleNamespace(output_parsed=result, status="completed", usage=None)

    client = SimpleNamespace(api_key="fake-secret", responses=SimpleNamespace(parse=parse))
    monkeypatch.setattr(ai_client, "OpenAI", lambda **kwargs: client)
    api = Requests("gpt-6.3-astra", "lb", client.api_key, tmp_path / "cache", False, False)
    result = review_station(api, group, observations, photos, "Station 1")
    assert result.primary.catalog_id == PRIMARY["catalog_id"]
    assert result.primary.level == "possible"
    assert result.alternatives[0].basis == "Knee pivot and ankle roller. Shin contact unclear."
    assert [request["text_format"] for request in requests] == [
        Mechanics,
        StationReview,
        StationReview,
    ]
    assert "Choose best" in requests[-1]["instructions"]
    for i, request in enumerate(requests):
        parts = request["input"][0]["content"]
        images = [part for part in parts if part["type"] == "input_image"]
        # One room view for each of two photos plus three unmarked, enlarged close-ups.
        assert len(images) == 5
        with Image.open(BytesIO(b64decode(images[1]["image_url"].split(",")[1]))) as crop:
            assert crop.width > 300
            assert crop.getpixel((0, 0))[0] > 240
        assert "Prior guess" not in str(parts) and "private.png" not in str(parts)
        assert "unused" not in str(parts)
        assert ("Instance 2, detection c" in str(parts)) and "Instance 1, detection b" in str(parts)
        assert ("seated-pin-loaded-leg-curl" in str(parts)) == (i > 0)
        assert (MECHANICS["movement"] in str(parts)) == (i > 0)
        assert "another-human" not in str(parts)

    group.instances = [["c"], ["b", "a"]]
    assert review_station(api, group, observations, photos, "Station 2") == result
    assert len(requests) == 3


def test_mechanics_requires_all_views_once():
    observations = Mechanics.model_validate(MECHANICS)
    observations.views[-1] = observations.views[0]
    with pytest.raises(EvidenceError, match="exactly once"):
        _check_mechanics(observations, {"a", "b", "c"})


@pytest.mark.parametrize(
    "changes",
    [
        {"best": "wrong"},
        {"candidates": [PRIMARY | {"catalog_id": "another-human"}]},
        {"candidates": [PRIMARY | {"views": ["wrong"]}]},
        {"candidates": [PRIMARY | {"views": ["c"]}]},
        {"candidates": [PRIMARY | {"support": ""}]},
        {"candidates": [PRIMARY | {"limitations": ""}]},
        {"candidates": [PRIMARY, OTHER | {"catalog_id": PRIMARY["catalog_id"]}]},
        {"candidates": [PRIMARY, OTHER | {"level": "possible"}]},
        {"candidates": [PRIMARY | {"level": "confirmed"}]},
        {"candidates": [PRIMARY | {"level": "confirmed", "limitations": ""}, OTHER]},
        {"candidates": [OTHER]},
        {"is_equipment": False},
    ],
)
def test_station_rejects_unsupported_or_ambiguous_confirmations(changes):
    with pytest.raises(EvidenceError):
        _check_review(
            StationReview.model_validate(REVIEW | changes), Mechanics.model_validate(MECHANICS)
        )


@pytest.mark.parametrize("is_equipment", [True, False])
def test_no_match_is_a_valid_result(is_equipment):
    review = StationReview.model_validate(
        REVIEW | {"is_equipment": is_equipment, "candidates": [], "question": ""}
    )
    _check_review(review, Mechanics.model_validate(MECHANICS))
    assert review.primary is None and not review.alternatives
