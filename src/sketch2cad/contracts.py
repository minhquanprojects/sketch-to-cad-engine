"""Schemas and input validation for mechanical plate sketches."""

from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PlateOutline(BaseModel):
    """A closed polygonal or circular plate outline."""

    model_config = ConfigDict(extra="forbid")

    vertices: list[tuple[float, float]] | None = None
    center: tuple[float, float] | None = None
    radius: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_representation(self) -> "PlateOutline":
        polygon_defined = self.vertices is not None
        disk_defined = self.center is not None or self.radius is not None
        if polygon_defined == disk_defined:
            raise ValueError("Provide either vertices or center and radius")
        if polygon_defined and len(self.vertices) < 3:
            raise ValueError(
                "A polygon outline requires at least three vertices"
            )
        if disk_defined and (self.center is None or self.radius is None):
            raise ValueError("A circular outline requires center and radius")
        return self


class Hole(BaseModel):
    """A circular hole inside the plate."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    center: tuple[float, float]
    radius: float = Field(gt=0)


class Centerline(BaseModel):
    """A centerline and the holes it passes through."""

    model_config = ConfigDict(extra="forbid")

    start: tuple[float, float]
    end: tuple[float, float]
    through_hole_ids: list[str] = Field(default_factory=list)


class SketchIR(BaseModel):
    """Versioned intermediate representation of a mechanical plate."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = "1.0"
    outline: PlateOutline
    holes: list[Hole] = Field(default_factory=list)
    centerlines: list[Centerline] = Field(default_factory=list)


def _to_grayscale(image: np.ndarray) -> np.ndarray | None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        return None
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return None


def _has_multiple_large_parts(gray: np.ndarray) -> bool:
    height, width = gray.shape
    block_size = min(51, min(height, width) // 2 * 2 - 1)
    block_size = max(3, block_size)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        7,
    )
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8)
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    minimum_area = max(20, int(height * width * 0.0005))
    minimum_box_area = height * width * 0.002
    candidates: list[tuple[int, int, int, int, int]] = []
    for label in range(1, count):
        x, y, box_width, box_height, area = stats[label]
        box_area = int(box_width * box_height)
        aspect_ratio = max(box_width, box_height) / max(
            1, min(box_width, box_height)
        )
        if (
            area >= minimum_area
            and box_area >= minimum_box_area
            and aspect_ratio <= 12
        ):
            candidates.append(
                (int(x), int(y), int(box_width), int(box_height), int(area))
            )
    roots: list[tuple[int, int, int, int, int]] = []
    for candidate in candidates:
        x, y, box_width, box_height, _ = candidate
        contained = any(
            other is not candidate
            and other[2] * other[3] > box_width * box_height
            and other[0] <= x
            and other[1] <= y
            and other[0] + other[2] >= x + box_width
            and other[1] + other[3] >= y + box_height
            for other in candidates
        )
        if not contained:
            roots.append(candidate)
    return len(roots) > 1


def validate_input(image: np.ndarray) -> tuple[bool, list[str]]:
    """Validate image size, line contrast, and the number of large parts."""
    gray = _to_grayscale(image)
    if gray is None:
        error = (
            "INPUT_IMAGE_EMPTY"
            if isinstance(image, np.ndarray) and image.size == 0
            else "INPUT_IMAGE_INVALID"
        )
        return False, [error]
    if gray.shape[0] < 100 or gray.shape[1] < 100:
        return False, ["INPUT_IMAGE_TOO_SMALL"]

    low, high = np.percentile(gray, [0.1, 99.9])
    contrast_ratio = (float(high) + 12.75) / (float(low) + 12.75)
    errors = []
    if contrast_ratio < 1.8:
        errors.append("INPUT_CONTRAST_TOO_LOW")
    if _has_multiple_large_parts(gray):
        errors.append("MULTIPLE_PARTS_DETECTED")
    return not errors, errors
