"""End-to-end tests on synthetic hand-drawn sketches (no image files needed)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from sketch2cad.main import main
from sketch2cad.models import LineSegment, Point
from sketch2cad.processor import detect, detect_file, snap_line
from sketch2cad.renderer import render


def _stroke(image, points, rng, closed=False, thickness=5) -> None:
    """Draw a wobbly polyline through ``points``."""
    points = [np.array(p, dtype=float) for p in points]
    if closed:
        points.append(points[0])
    path = []
    for start, end in zip(points, points[1:]):
        steps = max(2, int(np.linalg.norm(end - start) / 25))
        for t in np.linspace(0, 1, steps):
            path.append(start + (end - start) * t + rng.normal(0, 1.2, 2))
        path[-1] = end
    cv2.polylines(
        image, [np.array(path, np.int32)], False, 30, thickness, cv2.LINE_AA
    )


def _paper(rng) -> np.ndarray:
    """Slightly noisy light-gray background."""
    return np.clip(rng.normal(235, 4, (900, 1200)), 0, 255).astype(np.uint8)


@pytest.fixture
def sketch() -> np.ndarray:
    """A rectangle, a circle and a slightly tilted line."""
    rng = np.random.default_rng(42)
    image = _paper(rng)
    _stroke(image, [(100, 120), (500, 128), (495, 420), (96, 412)], rng, True)
    angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    circle = [(850 + 150 * np.cos(a), 280 + 150 * np.sin(a)) for a in angles]
    _stroke(image, circle, rng, True)
    _stroke(image, [(150, 650), (900, 690)], rng)  # about 3 degrees
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def test_detects_and_regularises(sketch):
    drawing = detect(sketch)

    assert len(drawing.rectangles) == 1
    rect = drawing.rectangles[0]
    assert rect.angle == 0
    assert rect.width == pytest.approx(400, abs=15)
    assert rect.height == pytest.approx(292, abs=15)

    assert len(drawing.circles) == 1
    assert drawing.circles[0].radius == pytest.approx(150, abs=8)
    assert drawing.circles[0].center.x == pytest.approx(850, abs=8)

    assert len(drawing.lines) == 1
    line = drawing.lines[0]
    assert line.start.y == line.end.y
    assert line.length == pytest.approx(750, abs=20)


def test_detect_file_uses_onnx_and_refines_detections(sketch, tmp_path, monkeypatch):
    source = tmp_path / "sketch.png"
    model = tmp_path / "best.onnx"
    model.touch()
    cv2.imwrite(str(source), sketch)

    output = np.zeros((1, 7, 8400), dtype=np.float32)
    detections = [
        (0, (453, 199, 180, 220)),
        (1, (160, 192, 220, 220)),
        (2, (280, 477, 400, 35)),
        (2, (160, 88, 220, 12)),
    ]
    for index, (class_id, box) in enumerate(detections):
        output[0, :4, index] = box
        output[0, 4 + class_id, index] = 0.9

    class FakeNet:
        def setInput(self, blob):
            self.blob = blob

        def forward(self):
            return output

    net = FakeNet()
    loaded_models = []

    def read_model(path):
        loaded_models.append(path)
        return net

    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", read_model)

    drawing = detect_file(source, model_path=model)

    assert loaded_models == [str(model)]
    assert net.blob.shape == (1, 3, 640, 640)
    assert len(drawing.rectangles) == 1
    assert drawing.rectangles[0].width == pytest.approx(400, abs=15)
    assert len(drawing.circles) == 1
    assert drawing.circles[0].center.x == pytest.approx(850, abs=10)
    assert len(drawing.lines) == 1
    assert drawing.lines[0].length == pytest.approx(750, abs=20)


def test_detect_file_falls_back_when_model_is_missing(
    sketch, tmp_path, monkeypatch
):
    source = tmp_path / "sketch.png"
    cv2.imwrite(str(source), sketch)

    def fail_if_loaded(path):
        raise AssertionError(f"Unexpected model load: {path}")

    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", fail_if_loaded)

    actual = detect_file(source, model_path=tmp_path / "missing.onnx")
    expected = detect(cv2.imread(str(source)))

    assert actual == expected


def test_joined_strokes_become_two_lines():
    rng = np.random.default_rng(7)
    image = _paper(rng)
    _stroke(image, [(200, 150), (205, 700), (900, 695)], rng)

    drawing = detect(image)

    assert len(drawing.lines) == 2
    assert sum(line.start.x == line.end.x for line in drawing.lines) == 1
    assert sum(line.start.y == line.end.y for line in drawing.lines) == 1


def test_blank_page_is_empty():
    assert detect(_paper(np.random.default_rng(1))).is_empty


@pytest.mark.parametrize(
    ("end", "snapped"),
    [((100, 15), True), ((15, 100), True), ((100, 30), False)],
)
def test_snap_line(end, snapped):
    line = LineSegment(start=Point(x=0, y=0), end=Point(x=end[0], y=end[1]))
    result = snap_line(line, 10)
    axis_aligned = (
        result.start.x == result.end.x or result.start.y == result.end.y
    )
    assert axis_aligned is snapped


def test_render_writes_png_and_pdf(sketch, tmp_path: Path):
    png, pdf = render(detect(sketch), tmp_path, title="Bản vẽ $01")

    assert png.stat().st_size > 0
    assert pdf.stat().st_size > 0
    assert pdf.read_bytes().startswith(b"%PDF")
    image = cv2.imread(str(png))
    assert image.shape[1] == pytest.approx(297 / 25.4 * 300, abs=2)


def test_cli_end_to_end(sketch, tmp_path: Path):
    source = tmp_path / "sketch.jpg"
    cv2.imwrite(str(source), sketch)
    out = tmp_path / "out"

    code = main(["--input", str(source), "--output_dir", str(out)])

    assert code == 0
    assert (out / "sketch.png").stat().st_size > 0
    assert (out / "sketch.pdf").stat().st_size > 0


def test_cli_missing_input(tmp_path: Path):
    assert main(["--input", str(tmp_path / "missing.jpg")]) == 1
