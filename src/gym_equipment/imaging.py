"""Every coordinate refers to the upright, uncropped image."""

from math import ceil, floor
from pathlib import Path

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from .models import Box

register_heif_opener()
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}


def load_image(path: Path) -> Image.Image:
    if path.suffix.lower() not in EXTENSIONS or path.is_symlink():
        raise ValueError("Expected a supported photo file, not a link")
    with Image.open(path, formats=["JPEG", "PNG", "WEBP", "HEIF"]) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.info.clear()
    return image


def crop_image(image: Image.Image, bbox: Box, padding: float = 0.15) -> Image.Image:
    w, h = image.width / 100, image.height / 100
    dx, dy = bbox.width * padding, bbox.height * padding
    return image.crop(
        (
            max(0, floor((bbox.x - dx) * w)),
            max(0, floor((bbox.y - dy) * h)),
            min(image.width, ceil((bbox.x + bbox.width + dx) * w)),
            min(image.height, ceil((bbox.y + bbox.height + dy) * h)),
        )
    )
