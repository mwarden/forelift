"""Shared, versioned contract between identification and the offline builder."""

import json
import math
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

CATALOG_DATE = "2026-12-20"
CATALOG = {
    entry["id"]: entry
    for entry in json.loads(Path(__file__).with_name("catalog.json").read_text(encoding="utf-8"))
}
Category = Literal[
    "Selectorized machines",
    "Plate-loaded machines",
    "Racks, benches and platforms",
    "Cable stations",
    "Free weights",
    "Cardio",
    "Accessories and other",
]
CATEGORIES = get_args(Category)
Units = Literal["lb", "kg"]
Confidence = Literal["clear", "probable", "uncertain"]
Level = Literal["confirmed", "probable", "possible"]
LEVELS = get_args(Level)
AVAILABILITY = {"clear": "confirmed", "probable": "probable", "uncertain": "possible"}
MACHINES = {"Selectorized machines", "Plate-loaded machines", "Cable stations"}
STACK_CHECK = "Read the stack start, end and increment or use Scan with AI in MacroFactor."
Positive = Annotated[float, Field(gt=0)]
Text = Annotated[str, Field(min_length=1)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class Box(Record):
    x: float = Field(ge=0, lt=100)
    y: float = Field(ge=0, lt=100)
    width: Positive
    height: Positive

    @model_validator(mode="after")
    def within_image(self):
        if self.x + self.width > 100.000001 or self.y + self.height > 100.000001:
            raise ValueError("Box extends beyond the image")
        return self


class Sighting(Record):
    detection_id: Text
    photo: Text
    bbox: Box
    polygon: list[tuple[float, float]] = []
    observed_name: str = ""
    observed_confidence: Confidence | None = None
    observed_basis: str = ""

    @field_validator("polygon", mode="wrap")
    @classmethod
    def optional_outline(cls, raw, handler):
        # An unusable outline must never prevent display of a valid rectangle.
        try:
            points = handler(raw)
        except ValueError:
            return []
        if not 3 <= len(points) <= 100 or not all(
            0 <= x <= 100 and 0 <= y <= 100 for x, y in points
        ):
            return []
        twice_area = sum(x * b - a * y for (x, y), (a, b) in zip(points, points[1:] + points[:1]))
        return points if math.isfinite(twice_area) and abs(twice_area) > 0.001 else []


class Candidate(Record):
    catalog_id: str
    basis: str = ""

    @field_validator("catalog_id")
    @classmethod
    def valid_id(cls, value):
        if value not in CATALOG or value == "another-human":
            raise ValueError("Unknown or unsupported equipment catalog ID")
        return value


class Mapping(Candidate):
    level: Level = "confirmed"

    @model_validator(mode="before")
    @classmethod
    def legacy_mapping(cls, data):
        # Accept older inventories and hand-written corrections. A legacy
        # warning alone cannot establish that a candidate is probable.
        if isinstance(data, dict) and "uncertain" in data:
            data = data.copy()
            uncertain = data.pop("uncertain")
            if not isinstance(uncertain, bool):
                raise ValueError("Expected a boolean mapping warning")
            data.setdefault("level", "possible" if uncertain else "confirmed")
            if uncertain != (data["level"] != "confirmed"):
                raise ValueError("Conflicting mapping confidence")
        return data

    @computed_field
    @property
    def uncertain(self) -> bool:
        return self.level != "confirmed"


class Weight(Record):
    value: Positive
    unit: Units
    count: int | None = Field(default=None, gt=0)
    pairs: Positive | None = None
    kind: str = ""
    source: Literal["observed", "inferred", "confirmed"] = "observed"


class StackRange(Record):
    start: float = Field(ge=0)
    end: Positive
    increment: Positive
    unit: Units
    source: Literal["observed", "confirmed"] = "observed"

    @model_validator(mode="after")
    def valid_range(self):
        if self.end <= self.start or self.increment > self.end - self.start + 1e-8:
            raise ValueError("Invalid stack range")
        return self


class Stack(Record):
    ranges: list[StackRange] = []
    adjustments: list[Text] = []


class Movement(Record):
    """An activity supported by visible equipment, independent of the catalog."""

    name: Text
    level: Level
    basis: Text
    views: list[Text] = Field(min_length=1)

    @property
    def key(self) -> str:
        return " ".join(self.name.casefold().replace("-", " ").split())


class Item(Record):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    name: Text
    category: Category
    brand_model_note: str = ""
    quantity: int | None = Field(default=None, gt=0)
    weights: list[Weight] = []
    stack: Stack = Stack()
    mappings: list[Mapping] = []
    alternatives: list[Candidate] = []
    movements: list[Movement] = []
    sightings: list[Sighting] = Field(min_length=1)
    best_photo: Text
    best_detection_id: str = ""
    confidence: Confidence
    basis: Text
    checks: list[Text] = []
    highlight_note: str = ""

    @model_validator(mode="before")
    @classmethod
    def recompute_summaries(cls, data):
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in cls.model_computed_fields}
        return data

    @property
    def best(self) -> Sighting:
        for sighting in self.sightings:
            if sighting.photo == self.best_photo and (
                not self.best_detection_id or sighting.detection_id == self.best_detection_id
            ):
                return sighting
        raise ValueError("Best photo and detection must match a sighting")

    @model_validator(mode="after")
    def valid_links(self):
        candidates = self.mappings + self.alternatives
        if len({m.catalog_id for m in candidates}) != len(candidates):
            raise ValueError("Duplicate mapping")
        if self.alternatives and (len(self.mappings) != 1 or not self.mappings[0].uncertain):
            raise ValueError("Alternatives require one tentative primary match")
        refs = {s.detection_id for s in self.sightings}
        for movement in self.movements:
            if not set(movement.views) <= refs:
                raise ValueError("An exercise must cite sightings of its own equipment")
        _ = self.best  # Validate the selected sighting before rendering.
        # Explicit lists include manual corrections and reviewed decisions to
        # skip redundant checks. Fill defaults only for inventories missing them.
        if "checks" not in self.model_fields_set:
            self.checks = self.default_checks()
        return self

    def default_checks(self, question: str = "") -> list[str]:
        """Ask only about decisions needed for the workout or the profile."""
        checks = []
        unresolved = [m for m in self.mappings if m.uncertain]
        if question:
            checks.append(question)
        elif unresolved or self.alternatives:
            names = [CATALOG[m.catalog_id]["name"] for m in unresolved + self.alternatives]
            checks.append("Confirm whether this is " + " or ".join(names) + ".")
        elif (
            not self.mappings
            and self.category in MACHINES
            and not any(m.level == "confirmed" for m in self.movements)
        ):
            checks.append("Identify the movement from the exercise diagram or working parts.")
        elif self.mappings and self.confidence != "clear":
            checks.append(f"Confirm the equipment type. {self.basis}")
        editors = {CATALOG[m.catalog_id]["editor"] for m in self.mappings}
        if (
            not self.stack.ranges
            and (self.category == "Selectorized machines" or "stack_ranges" in editors)
            and not any("stack" in question.lower() for question in self.checks)
        ):
            if not self.mappings and checks:
                checks[0] += " " + STACK_CHECK
            else:
                checks.append(STACK_CHECK)
        if "base_weight" in editors:
            checks.append("Check the starting resistance before entering the base weight.")
        if "inventory" in editors:
            checks.append("Check the available options for Edit Inventory.")
        if not self.weights and ({"weights_only", "weights_with_quantity"} & editors):
            checks.append(f"Read the available weights for {self.name}.")
        inferred = [f"{w.value:g} {w.unit}" for w in self.weights if w.source == "inferred"]
        if inferred:
            checks.append("Verify the inferred sizes (" + ", ".join(inferred) + ") before entry.")
        return checks

    @computed_field
    @property
    def bbox(self) -> Box:
        return self.best.bbox

    @computed_field
    @property
    def seen_in(self) -> list[str]:
        return sorted({s.photo for s in self.sightings} - {self.best_photo})

    @computed_field
    @property
    def macrofactor_name(self) -> list[dict]:
        return [
            {
                "name": CATALOG[m.catalog_id]["name"],
                "category": CATALOG[m.catalog_id]["category"],
                "uncertain": m.uncertain,
            }
            for m in self.mappings
        ]

    @computed_field
    @property
    def verify_in_person(self) -> bool:
        return bool(self.checks)


class Inventory(Record):
    version: Literal[1] = 1
    photos: list[Text]
    items: list[Item]

    @model_validator(mode="after")
    def validate_inventory(self):
        for name in self.photos:
            if "/" in name or "\\" in name or name in {".", ".."}:
                raise ValueError("Photo references must be plain filenames")
        if len(set(self.photos)) != len(self.photos):
            raise ValueError("Duplicate photo name")
        if len({i.id for i in self.items}) != len(self.items):
            raise ValueError("Duplicate equipment ID")
        detections = set()
        for item in self.items:
            for sighting in item.sightings:
                if sighting.photo not in self.photos or sighting.detection_id in detections:
                    raise ValueError("Unknown photo or duplicate detection")
                detections.add(sighting.detection_id)
        return self
