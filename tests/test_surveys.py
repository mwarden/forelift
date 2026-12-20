"""Independent crop evidence is input to one authoritative photo audit."""

import base64
import hashlib
import io
import itertools
import json
from types import SimpleNamespace

import pytest
from PIL import Image, ImageOps

from gym_equipment import ai_client
from gym_equipment.ai_vision import Detections, Readings, Survey, _regions, inspect_photo


@pytest.mark.parametrize(
    "size,count",
    [((240, 120), 0), ((574, 1020), 2), ((1354, 1020), 4), ((4097, 3001), 9)],
)
def test_regions_cover_the_photo_with_overlap(size, count):
    image = Image.new("L", size)
    bounds = _regions(image)
    assert len(bounds) == count
    if count:
        for window in bounds:
            image.paste(1, window)
        assert image.getextrema() == (1, 1)
        for axis in (0, 1):
            spans = sorted({(b[axis], b[axis + 2]) for b in bounds})
            for (_, end), (start, _) in itertools.pairwise(spans):
                assert end > start


def decode(part):
    return Image.open(io.BytesIO(base64.b64decode(part["image_url"].split(",")[1])))


def test_independent_survey_cache_upright_geometry_and_mirror_audit(tmp_path, monkeypatch):
    photo = tmp_path / "private.png"
    scene = Image.new("RGB", (1000, 800), "red")
    scene.paste("blue", (500, 0, 1000, 800))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 degrees clockwise to view upright.
    scene.transpose(Image.Transpose.ROTATE_90).save(photo, exif=exif)
    digest = hashlib.sha256(photo.read_bytes()).hexdigest()
    local = {"x": 10, "y": 20, "width": 40, "height": 60}
    readings = Readings(brand_model_note="", weights=[], ranges=[], adjustments=[])
    finding = {
        "name": "Power rack",
        "visual_cues": "Uprights in mirror",
        "readings": readings,
        "bbox": local,
    }
    audited = Detections(
        detections=[
            finding
            | {
                "bbox": {"x": 41.5, "y": 48, "width": 26, "height": 39},
                "category": "Racks, benches and platforms",
                "polygon": [],
                "highlight_note": "",
                "quantity": 1,
                "confidence": "clear",
                "basis": "Safety arms",
                "checks": [],
                "focus_box": {"x": 47, "y": 55, "width": 6, "height": 8},
            }
        ]
    )
    calls = []

    def parse(**request):
        schema = request["text_format"]
        calls.append(schema)
        parts = request["input"][0]["content"]
        assert photo.name not in json.dumps(parts)
        if schema is Survey:
            # No scene hypotheses or other tiles can anchor this inspection.
            (image,) = parts
            assert decode(image).size == (1300, 1040)
            result = Survey(findings=[finding | {"view": "reflected"}])
        elif schema is Readings:
            original, flipped = map(decode, parts[-2:])
            assert original.width > 60
            assert original.getpixel((5, 5)) == ImageOps.mirror(flipped).getpixel((5, 5))
            assert original.getpixel((5, 5)) != flipped.getpixel((5, 5))
            result = readings
        elif len(parts) == 1:
            assert schema is Detections and decode(parts[0]).size == scene.size
            result = Detections(detections=[])
        else:
            assert schema is Detections and decode(parts[0]).size == scene.size
            proposals = [
                json.loads(p["text"])["findings"][0]
                for p in parts
                if p.get("text", "").startswith('{"findings"')
            ]
            assert [p["bbox"] for p in proposals] == [
                {"x": x, "y": y, "width": 26, "height": 39} for y in (13, 48) for x in (6.5, 41.5)
            ]
            assert all(p["view"] == "reflected" for p in proposals)
            result = audited
        return SimpleNamespace(output_parsed=result, status="completed", usage=None)

    def fake_client(api_key, **kwargs):
        return SimpleNamespace(api_key=api_key, responses=SimpleNamespace(parse=parse))

    monkeypatch.setattr(ai_client, "OpenAI", fake_client)
    api = ai_client.Requests("gpt-6.3-astra", "lb", "test-secret", tmp_path, False, False)
    sightings = inspect_photo(api, photo, digest)
    (observation,) = sightings.values()
    assert observation.data == audited.detections[0]
    assert calls == [Detections, *[Survey] * 4, Detections, Readings]
    cached = list((tmp_path / "survey").glob("*.json"))
    assert len(cached) == 4
    assert all(json.loads(p.read_text())["findings"][0]["bbox"] == local for p in cached)
    assert hashlib.sha256(photo.read_bytes()).hexdigest() == digest

    calls.clear()
    renamed = photo.rename(tmp_path / "renamed.png")
    assert next(iter(inspect_photo(api, renamed, digest).values())).photo == renamed.name
    assert not calls
    api.audit_only = True
    inspect_photo(api, renamed, digest)
    assert calls == [Detections]
