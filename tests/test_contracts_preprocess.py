"""Tests for sketch contracts and image preprocessing."""

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from sketch2cad.contracts import (
    Centerline,
    Hole,
    PlateOutline,
    SketchIR,
    validate_input,
)
from sketch2cad.preprocess import extract_clean_strokes


def test_sketch_ir_accepts_polygon_and_circular_outlines():
    polygon_ir = SketchIR(
        outline=PlateOutline(vertices=[(0, 0), (10, 0), (10, 5), (0, 5)]),
        holes=[Hole(id="h1", center=(5, 2.5), radius=1)],
        centerlines=[
            Centerline(start=(0, 2.5), end=(10, 2.5), through_hole_ids=["h1"])
        ],
    )
    disk_ir = SketchIR(outline=PlateOutline(center=(0, 0), radius=10))

    assert polygon_ir.version == "1.0"
    assert polygon_ir.holes[0].id == "h1"
    assert disk_ir.outline.radius == 10


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"vertices": [(0, 0), (1, 0)]},
        {"vertices": [(0, 0), (1, 0), (1, 1)], "center": (0, 0), "radius": 1},
        {"center": (0, 0)},
        {"center": (0, 0), "radius": 0},
    ],
)
def test_plate_outline_rejects_invalid_representation(values):
    with pytest.raises(ValidationError):
        PlateOutline(**values)


def test_sketch_ir_rejects_unsupported_version_and_nonpositive_hole_radius():
    with pytest.raises(ValidationError):
        SketchIR(version="2.0", outline=PlateOutline(center=(0, 0), radius=10))
    with pytest.raises(ValidationError):
        Hole(id="h1", center=(0, 0), radius=-1)


def test_validate_input_rejects_empty_and_small_images():
    assert validate_input(np.empty((0, 0), dtype=np.uint8)) == (
        False,
        ["INPUT_IMAGE_EMPTY"],
    )
    assert validate_input(np.full((99, 300), 255, dtype=np.uint8)) == (
        False,
        ["INPUT_IMAGE_TOO_SMALL"],
    )


def test_validate_input_rejects_low_contrast():
    image = np.full((300, 400), 245, dtype=np.uint8)
    cv2.rectangle(image, (50, 50), (350, 250), 240, 2)

    valid, errors = validate_input(image)

    assert not valid
    assert "INPUT_CONTRAST_TOO_LOW" in errors


def test_validate_input_accepts_faint_thin_pencil_on_white_paper():
    image = np.full((400, 600), 255, dtype=np.uint8)
    cv2.rectangle(image, (50, 50), (550, 350), 220, 2, cv2.LINE_AA)

    valid, errors = validate_input(image)

    assert valid
    assert errors == []


def test_validate_input_rejects_multiple_large_parts():
    image = np.full((500, 700), 255, dtype=np.uint8)
    cv2.rectangle(image, (40, 100), (270, 400), 20, 5)
    cv2.circle(image, (540, 250), 120, 20, 5)

    valid, errors = validate_input(image)

    assert not valid
    assert "MULTIPLE_PARTS_DETECTED" in errors


def test_validate_input_allows_one_part_with_internal_hole_and_centerline():
    image = np.full((500, 700), 255, dtype=np.uint8)
    cv2.rectangle(image, (60, 60), (640, 440), 20, 5)
    cv2.circle(image, (350, 250), 70, 20, 4)
    cv2.line(image, (100, 250), (600, 250), 20, 3)

    valid, errors = validate_input(image)

    assert valid
    assert errors == []


def test_extract_clean_strokes_keeps_faint_pencil_on_gradient():
    height, width = 400, 600
    y, x = np.indices((height, width))
    image = np.clip(
        225 + 20 * x / width + 8 * y / height, 0, 255
    ).astype(np.uint8)
    cv2.rectangle(image, (100, 100), (500, 300), 207, 2, cv2.LINE_AA)

    mask, stroke_width = extract_clean_strokes(image)

    assert mask.shape == image.shape
    assert mask.dtype == np.uint8
    assert 1 <= stroke_width <= 10
    assert np.count_nonzero(mask[98:103, 200:400]) > 150
    assert np.count_nonzero(mask[150:250, 200:400]) < 100
