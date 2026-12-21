"""Build an allowlisted static site from local files without involving the API client."""

import re
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from PIL import Image
from pydantic import Field

from .guide import guide, summary
from .imaging import crop_image, load_image
from .models import Inventory, Item, Record, Sighting
from .settings import Settings, atomic_text, configured_keys, ensure_private

HERE = Path(__file__).parent
PUBLIC_FILE = re.compile(
    r"index\.html|app\.(js|css)|(?:room|crop)-[0-9a-f]{16}\.webp|\.assetsignore"
)


class Corrections(Record):
    items: dict[str, dict] = Field(default_factory=dict)
    exclude_photos: list[str] = Field(default_factory=list)


def corrected(inventory: Inventory, changes: Corrections) -> Inventory:
    by_id = {i.id: i for i in inventory.items}
    for item_id, patch in changes.items.items():
        if item_id not in by_id:
            print(f"Warning: skipped correction for missing item {item_id}.")
            continue
        original = by_id[item_id]
        values = original.model_dump(exclude_computed_fields=True)
        if "id" in patch or set(patch) - set(values):
            raise ValueError(f"Unknown or read-only correction field for {item_id}.")
        if "best_photo" in patch and "best_detection_id" not in patch:
            values["best_detection_id"] = ""
        if "mappings" in patch and "alternatives" not in patch:
            values["alternatives"] = []
        if "checks" in patch and "check_kinds" not in patch:
            values["check_kinds"] = {
                text: kind
                for text, kind in original.check_kinds.items()
                if isinstance(patch["checks"], list) and text in patch["checks"]
            }
        corrected_item = Item.model_validate(values | patch)
        if "sightings" in patch:
            # Corrections can change geometry, but cannot silently transfer it to a new view.
            expected = {(s.photo, s.detection_id) for s in original.sightings}
            actual = {(s.photo, s.detection_id) for s in corrected_item.sightings}
            if expected != actual:
                raise ValueError(f"Sightings changed for {item_id}. Review its corrections.")
        by_id[item_id] = corrected_item
    unknown = set(changes.exclude_photos) - set(inventory.photos)
    if unknown:
        raise ValueError(
            "An excluded photo is absent from the inventory. Review exclusions before publishing."
        )
    return Inventory(photos=inventory.photos, items=list(by_id.values()))


def region(sighting: Sighting) -> dict:
    return {
        "bbox": sighting.bbox.model_dump(),
        "polygon": " ".join(f"{x:g},{y:g}" for x, y in sighting.polygon),
    }


def save_image(image, stage: Path, prefix: str, size: int) -> str:
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    out = BytesIO()
    image.save(out, "WEBP", quality=90, method=4)
    blob = out.getvalue()
    name = f"{prefix}-{sha256(blob).hexdigest()[:16]}.webp"
    (stage / name).write_bytes(blob)
    return name


def render_media(inventory: Inventory, folder: Path, excluded: set[str], stage: Path):
    # Only generate rooms selected for at least one card. Other items in each
    # room still receive interactive regions using their own local coordinates.
    chosen, neighbors = defaultdict(list), defaultdict(list)
    for item in inventory.items:
        eligible = [s for s in item.sightings if s.photo not in excluded]
        if not eligible:
            print(f"Warning: no eligible photo for {item.id}.")
            continue
        best = item.best if item.best in eligible else eligible[0]
        chosen[best.photo].append((item, best))
        for view in eligible:
            neighbors[view.photo].append(dict(id=item.id, name=item.name, **region(view)))

    media, photos = {}, {}
    for filename, items in chosen.items():
        path = folder / filename
        if not path.is_file():
            raise ValueError(f"Missing photo for {items[0][0].id}. Check PHOTOS_DIR.")
        image = load_image(path)
        for item, view in items:
            crop = save_image(crop_image(image, view.bbox), stage, "crop", 960)
            media[item.id] = dict(crop=crop, **region(view))
        url = save_image(image, stage, "room", 2400)
        photos[url] = neighbors[filename]
        for item, _ in items:
            media[item.id]["photo"] = url
    return media, photos


def validate_public(folder: Path):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("dist must be a regular directory.")
    for file in folder.iterdir():
        if file.is_symlink() or not file.is_file() or not PUBLIC_FILE.fullmatch(file.name):
            raise ValueError(
                "Unexpected file in build directory. Move it outside dist before rebuilding."
            )


def build(settings: Settings, *, sample: bool = False):
    base = HERE / "sample" if sample else Path.cwd()
    inventory_path = base / "equipment.json"
    if not inventory_path.is_file():
        raise ValueError("No equipment.json. Run identify_equipment or use build_app --sample.")
    secrets = configured_keys()
    inventory_text = inventory_path.read_text(encoding="utf-8")
    changes_path = base / "corrections.json"
    edits = (
        changes_path.read_text(encoding="utf-8") if not sample and changes_path.is_file() else "{}"
    )
    ensure_private(inventory_text + edits + settings.gym_name, secrets)
    changes = Corrections.model_validate_json(edits)
    inventory = corrected(Inventory.model_validate_json(inventory_text), changes)
    folder = base / "photos" if sample else settings.photos_dir
    dest = Path("dist")
    if folder.resolve().is_relative_to(dest.resolve()):
        raise ValueError("Keep PHOTOS_DIR outside dist to protect the originals.")
    if dest.exists() or dest.is_symlink():
        validate_public(dest)
    with TemporaryDirectory(dir=".", prefix=".build-") as tmp:
        stage = Path(tmp) / "dist"
        stage.mkdir()
        media, photos = render_media(inventory, folder, set(changes.exclude_photos), stage)
        data = guide(inventory, settings.gym_name, settings.units, sample, media, photos)
        environment = Environment(
            loader=FileSystemLoader(HERE / "templates"),
            autoescape=True,
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        html = environment.get_template("index.html").render(**data)
        report = summary(data, inventory)
        ensure_private(html + report, secrets)
        (stage / "index.html").write_text(html, encoding="utf-8")
        for name in ["app.css", "app.js"]:
            asset = (HERE / "static" / name).read_text(encoding="utf-8")
            ensure_private(asset, secrets)
            (stage / name).write_text(asset, encoding="utf-8")
        validate_public(stage)
        # Only this build's named files are eligible for a Wrangler upload.
        allowed = sorted(file.name for file in stage.iterdir())
        (stage / ".assetsignore").write_text(
            "*\n" + "".join(f"!/{name}\n" for name in allowed), encoding="utf-8"
        )
        previous = Path(tmp) / "previous"
        if dest.exists():
            dest.rename(previous)
        try:
            stage.rename(dest)
        except OSError:
            if previous.exists():
                previous.rename(dest)
            raise
        atomic_text(Path("equipment-summary.md"), report)
    rows = data["checklist"]
    needs_setup = sum(r["stage"] == "setup" for r in rows)
    setup_checks = sum(t["kind"] == "configuration" for t in data["active"])
    print(
        f"Built dist/ and equipment-summary.md · {len(inventory.items)} items · "
        f"{len(rows)} entries · {len(photos)} public photos"
    )
    print(
        f"MacroFactor · {sum(r['stage'] == 'ready' for r in rows)} ready · "
        f"{needs_setup} {'needs' if needs_setup == 1 else 'need'} setup · "
        f"{sum(r['stage'] == 'review' for r in rows)} to review"
    )
    print(
        f"Verify in person · {setup_checks} setup {'check' if setup_checks == 1 else 'checks'} · "
        f"{len(data['active'])} active checks in total · "
        f"{len(data['tasks']) - len(data['active'])} deferred settings"
    )
    print("Review full photos and crops before publishing. All site images are public when hosted.")
