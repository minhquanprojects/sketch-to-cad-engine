"""Layered tests for raw geometry detection and IR solving."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from sketch2cad.contracts import SketchIR
from sketch2cad.detector import detect_raw_geometry
from sketch2cad.solver import solve_sketch_ir


def _drawing(size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    height, width = size
    image = np.full((height, width), 255, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    return image, mask


def _circle(
    image: np.ndarray,
    mask: np.ndarray,
    center: tuple[int, int],
    radius: int,
    thickness: int = 4,
) -> None:
    cv2.circle(image, center, radius, 20, thickness, cv2.LINE_AA)
    cv2.circle(mask, center, radius, 255, thickness, cv2.LINE_AA)


def _line(
    image: np.ndarray,
    mask: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    thickness: int = 4,
) -> None:
    cv2.line(image, start, end, 20, thickness, cv2.LINE_AA)
    cv2.line(mask, start, end, 255, thickness, cv2.LINE_AA)


def _detect(
    image: np.ndarray, mask: np.ndarray, model_path: str | Path
) -> tuple[dict, SketchIR]:
    raw = detect_raw_geometry(image, mask, 4.0, model_path=model_path)
    return raw, solve_sketch_ir(raw, 4.0)


def test_large_circle_with_two_diameters_has_no_phantom_circles(tmp_path):
    image, mask = _drawing((640, 640))
    _circle(image, mask, (320, 320), 300)
    _line(image, mask, (20, 320), (620, 320))
    _line(image, mask, (320, 20), (320, 620))

    raw, sketch = _detect(image, mask, tmp_path / "missing.onnx")

    assert raw["outline_circle"] is not None
    assert raw["holes"] == []
    assert sketch.outline.center is not None
    assert sketch.outline.radius == pytest.approx(300, abs=5)
    assert len(sketch.centerlines) == 2
    first, second = sketch.centerlines
    first_direction = np.array(first.end) - np.array(first.start)
    second_direction = np.array(second.end) - np.array(second.start)
    assert abs(float(first_direction @ second_direction)) < 1e-6
    center = np.array(sketch.outline.center)
    for line, direction in (
        (first, first_direction),
        (second, second_direction),
    ):
        offset = center - np.array(line.start)
        distance = abs(
            float(direction[0] * offset[1] - direction[1] * offset[0])
        ) / np.linalg.norm(direction)
        assert distance < 0.01


def test_square_outline_is_not_misclassified_by_circularity(tmp_path):
    image, mask = _drawing((400, 400))
    cv2.rectangle(image, (70, 70), (330, 330), 20, 5, cv2.LINE_AA)
    cv2.rectangle(mask, (70, 70), (330, 330), 255, 5, cv2.LINE_AA)

    raw, sketch = _detect(image, mask, tmp_path / "missing.onnx")

    assert raw["outline_circle"] is None
    assert len(sketch.outline.vertices or []) == 4


def test_skew_quad_and_intersecting_holes_have_clean_geometry(tmp_path):
    image, mask = _drawing((650, 750))
    vertices = [(90, 100), (650, 180), (570, 540), (140, 470)]
    cv2.polylines(
        image, [np.asarray(vertices, dtype=np.int32)], True, 20, 5, cv2.LINE_AA
    )
    cv2.polylines(
        mask, [np.asarray(vertices, dtype=np.int32)], True, 255, 5, cv2.LINE_AA
    )
    _circle(image, mask, (320, 290), 55)
    _circle(image, mask, (395, 315), 55)

    raw, sketch = _detect(image, mask, tmp_path / "missing.onnx")

    assert raw["outline_circle"] is None
    assert len(sketch.outline.vertices or []) == 4
    assert len(sketch.holes) == 2
    assert not sketch.centerlines
    solved_vertices = np.asarray(sketch.outline.vertices)
    for vertex in vertices:
        distances = np.linalg.norm(solved_vertices - np.asarray(vertex), axis=1)
        assert float(np.min(distances)) < 15
    for hole in sketch.holes:
        assert hole.radius == pytest.approx(55, abs=8)
        x, y = np.rint(hole.center).astype(int)
        assert raw["residual_mask"][y, x] == 0


def test_solver_keeps_only_two_longest_orthogonal_centerlines():
    raw = {
        "outline_circle": {"center": (200.0, 200.0), "radius": 100.0},
        "outline_vertices": None,
        "holes": [],
        "centerlines": [
            {"start": (110, 200), "end": (290, 200)},
            {"start": (200, 110), "end": (200, 290)},
            {"start": (136, 136), "end": (264, 264)},
            {"start": (136, 264), "end": (264, 136)},
            {"start": (160, 200), "end": (240, 200)},
            {"start": (110, 230), "end": (290, 230)},
        ],
    }

    sketch = solve_sketch_ir(raw, 4.0)

    assert len(sketch.centerlines) == 2
    first = np.asarray(sketch.centerlines[0].end) - np.asarray(
        sketch.centerlines[0].start
    )
    second = np.asarray(sketch.centerlines[1].end) - np.asarray(
        sketch.centerlines[1].start
    )
    assert abs(float(first @ second)) < 1e-6


def test_broken_centerline_through_hole_is_joined_and_extended(tmp_path):
    image, mask = _drawing((500, 700))
    cv2.rectangle(image, (100, 100), (600, 400), 20, 5, cv2.LINE_AA)
    cv2.rectangle(mask, (100, 100), (600, 400), 255, 5, cv2.LINE_AA)
    _circle(image, mask, (350, 250), 48)
    _line(image, mask, (100, 250), (342, 250))
    _line(image, mask, (358, 250), (600, 250))

    raw, sketch = _detect(image, mask, tmp_path / "missing.onnx")

    assert len(sketch.holes) == 1
    assert len(sketch.centerlines) == 1
    centerline = sketch.centerlines[0]
    assert sketch.holes[0].id in centerline.through_hole_ids
    assert abs(sketch.holes[0].center[1] - 250) < 3
    assert min(centerline.start[0], centerline.end[0]) < 100
    assert max(centerline.start[0], centerline.end[0]) > 600


def test_onnx_circle_boxes_filter_class_and_apply_expected_nms(
    tmp_path, monkeypatch
):
    image, mask = _drawing((400, 400))
    _circle(image, mask, (200, 200), 90)
    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    model_path = tmp_path / "fake.onnx"
    model_path.touch()
    output = np.zeros((1, 7, 8400), dtype=np.float32)
    output[0, :5, 0] = (320, 320, 320, 320, 0.9)
    output[0, :5, 1] = (321, 320, 318, 320, 0.8)
    output[0, :4, 2] = (320, 320, 320, 320)
    output[0, 5, 2] = 0.99

    class FakeNet:
        def setInput(self, blob):
            self.blob = blob

        def forward(self):
            return output

    nms_calls = []

    def select_boxes(boxes, confidences, conf_threshold, nms_threshold):
        nms_calls.append((len(boxes), conf_threshold, nms_threshold))
        return np.array([[0]])

    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda _: FakeNet())
    monkeypatch.setattr(cv2.dnn, "NMSBoxes", select_boxes)

    raw = detect_raw_geometry(image, mask, 4.0, model_path=model_path)

    assert nms_calls == [(2, 0.25, 0.40)]
    assert raw["outline_circle"] is not None
    assert raw["outline_circle"]["radius"] == pytest.approx(90, abs=5)
