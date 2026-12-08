"""End-to-end tests on synthetic hand-drawn sketches (no image files needed)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from sketch2cad.main import main
from sketch2cad.models import Circle, LineSegment, Point
from sketch2cad.processor import (
    _predict_boxes,
    _refine_line,
    _snap_line_vertices,
    debug_detect_file,
    detect,
    detect_file,
    snap_line,
)
from sketch2cad.pipeline import run_sketch_pipeline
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
    _stroke(image, [(150, 650), (900, 690)], rng)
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


def test_detects_faint_pencil_rectangle():
    height, width = 900, 1200
    y, x = np.indices((height, width))
    image = np.clip(
        225 + 20 * x / width + 8 * y / height, 0, 255
    ).astype(np.uint8)
    cv2.rectangle(image, (100, 120), (500, 420), 210, 2, cv2.LINE_AA)

    drawing = detect(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))

    assert len(drawing.rectangles) == 1
    assert drawing.rectangles[0].width == pytest.approx(400, abs=20)
    assert drawing.rectangles[0].height == pytest.approx(300, abs=20)


def test_overlapping_circle_boxes_survive_nms(monkeypatch):
    output = np.zeros((1, 7, 8400), dtype=np.float32)
    detections = [
        ((250, 300, 120, 120), 0.95),
        ((300, 300, 120, 120), 0.85),
        ((252, 300, 120, 120), 0.80),
    ]
    for index, (box, confidence) in enumerate(detections):
        output[0, :4, index] = box
        output[0, 4, index] = confidence

    class FakeNet:
        def setInput(self, blob):
            self.blob = blob

        def forward(self):
            return output

    thresholds = []
    nms_boxes = cv2.dnn.NMSBoxes

    def record_thresholds(boxes, confidences, conf_threshold, nms_threshold):
        thresholds.append((conf_threshold, nms_threshold))
        return nms_boxes(boxes, confidences, conf_threshold, nms_threshold)

    monkeypatch.setattr(cv2.dnn, "NMSBoxes", record_thresholds)

    boxes = _predict_boxes(
        np.full((640, 640, 3), 255, dtype=np.uint8), FakeNet()
    )

    assert len(boxes) == 2
    assert thresholds == [(0.25, 0.40)]


def test_refine_line_masks_circle_outline():
    mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(mask, (150, 150), 70, 255, 5)
    circle = Circle(center=Point(x=150, y=150), radius=70)

    line = _refine_line(mask, (80, 80, 140, 140), [circle], 15)

    assert line is None


def test_narrow_line_roi_and_vertex_snapping():
    mask = np.zeros((200, 240), dtype=np.uint8)
    cv2.line(mask, (20, 100), (210, 100), 255, 3)

    line = _refine_line(mask, (18, 96, 194, 8), [], 10)
    assert line is not None
    assert line.length == pytest.approx(190, abs=5)

    segments = _snap_line_vertices(
        [
            LineSegment(
                start=Point(x=10, y=10), end=Point(x=100, y=10)
            ),
            LineSegment(
                start=Point(x=115, y=15), end=Point(x=115, y=100)
            ),
        ]
    )

    assert segments[0].end == segments[1].start
    assert segments[0].end.x == pytest.approx(115)
    assert segments[0].end.y == pytest.approx(10)


def test_hybrid_finds_large_circle_and_crossing_diameters(
    tmp_path, monkeypatch
):
    source = tmp_path / "large_circle.png"
    model = tmp_path / "best.onnx"
    model.touch()
    image = np.full((900, 900, 3), 255, dtype=np.uint8)
    cv2.circle(image, (450, 450), 300, (30, 30, 30), 5)
    cv2.line(image, (150, 450), (750, 450), (30, 30, 30), 5)
    cv2.line(image, (450, 150), (450, 750), (30, 30, 30), 5)
    cv2.imwrite(str(source), image)
    output = np.zeros((1, 7, 8400), dtype=np.float32)
    output[0, :4, 0] = (320, 320, 460, 460)
    output[0, 4, 0] = 0.9

    class FakeNet:
        def setInput(self, blob):
            self.blob = blob

        def forward(self):
            return output

    monkeypatch.setattr(
        cv2.dnn, "readNetFromONNX", lambda _: FakeNet()
    )

    drawing = detect_file(source, model_path=model)
    fallback = detect(image)

    assert len(drawing.circles) == 1
    assert drawing.circles[0].radius == pytest.approx(300, abs=10)
    assert not drawing.rectangles
    assert len(drawing.lines) == 2
    assert sum(line.start.y == line.end.y for line in drawing.lines) == 1
    assert sum(line.start.x == line.end.x for line in drawing.lines) == 1
    assert len(fallback.circles) == 1
    assert not fallback.rectangles
    assert len(fallback.lines) == 2


def test_open_half_circle_is_not_accepted_as_circle():
    image = np.full((700, 900), 255, dtype=np.uint8)
    cv2.ellipse(image, (450, 350), (180, 180), 0, 0, 180, 30, 5)

    drawing = detect(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))

    assert not drawing.circles


def test_model_circle_box_outputs_one_measured_circle_for_open_arc(
    tmp_path, monkeypatch
):
    source = tmp_path / "open_arc.png"
    model = tmp_path / "best.onnx"
    model.touch()
    image = np.full((900, 900, 3), 255, dtype=np.uint8)
    cv2.ellipse(image, (450, 450), (180, 180), 0, 0, 180, (25, 25, 25), 5)
    cv2.imwrite(str(source), image)
    output = np.zeros((1, 7, 8400), dtype=np.float32)
    output[0, :4, 0] = (320, 320, 260, 260)
    output[0, 4, 0] = 0.95

    class FakeNet:
        def setInput(self, blob):
            self.blob = blob

        def forward(self):
            return output

    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda _: FakeNet())
    drawing = detect_file(source, model_path=model)

    assert len(drawing.circles) == 1
    assert drawing.circles[0].center.x == pytest.approx(450, abs=5)
    assert drawing.circles[0].radius == pytest.approx(180, abs=8)


def test_hybrid_does_not_add_circles_outside_yolo_boxes(
    tmp_path, monkeypatch
):
    source = tmp_path / "model_count.png"
    model = tmp_path / "best.onnx"
    model.touch()
    image = np.full((800, 1000, 3), 255, dtype=np.uint8)
    cv2.circle(image, (250, 400), 90, (25, 25, 25), 5)
    cv2.circle(image, (720, 400), 130, (25, 25, 25), 5)
    cv2.imwrite(str(source), image)
    output = np.zeros((1, 7, 8400), dtype=np.float32)
    output[0, :4, 0] = (
        250 * 640 / 1000,
        400 * 640 / 800,
        180 * 640 / 1000,
        180 * 640 / 800,
    )
    output[0, 4, 0] = 0.95

    class FakeNet:
        def setInput(self, blob):
            self.blob = blob

        def forward(self):
            return output

    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda _: FakeNet())
    drawing = detect_file(source, model_path=model)

    assert len(drawing.circles) == 1
    assert drawing.circles[0].center.x == pytest.approx(250, abs=5)


def test_intersecting_circles_and_skew_quadrilateral(tmp_path, monkeypatch):
    source = tmp_path / "intersections.png"
    model = tmp_path / "best.onnx"
    model.touch()
    image = np.full((900, 1200, 3), 255, dtype=np.uint8)
    cv2.circle(image, (190, 300), 100, (25, 25, 25), 5)
    cv2.circle(image, (330, 300), 100, (25, 25, 25), 5)
    quad = np.array(
        [[550, 200], [1000, 250], [820, 650], [580, 600]], dtype=np.int32
    )
    cv2.polylines(image, [quad], True, (25, 25, 25), 5)
    cv2.imwrite(str(source), image)

    output = np.zeros((1, 7, 8400), dtype=np.float32)
    boxes = [
        (0, (190 * 640 / 1200, 300 * 640 / 900, 200 * 640 / 1200, 200 * 640 / 900)),
        (0, (330 * 640 / 1200, 300 * 640 / 900, 200 * 640 / 1200, 200 * 640 / 900)),
        (1, (775 * 640 / 1200, 425 * 640 / 900, 450 * 640 / 1200, 450 * 640 / 900)),
    ]
    for index, (class_id, box) in enumerate(boxes):
        output[0, :4, index] = box
        output[0, 4 + class_id, index] = 0.95

    class FakeNet:
        def setInput(self, blob):
            self.blob = blob

        def forward(self):
            return output

    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda _: FakeNet())
    drawing = detect_file(source, model_path=model)

    assert len(drawing.circles) == 2
    assert not drawing.rectangles
    assert len(drawing.lines) == 4


def test_debug_detect_file_writes_pipeline_stages(tmp_path):
    source = tmp_path / "debug.png"
    image = np.full((400, 500, 3), 255, dtype=np.uint8)
    cv2.line(image, (50, 200), (450, 205), (20, 20, 20), 4)
    cv2.imwrite(str(source), image)

    drawing = debug_detect_file(source, tmp_path / "stages")

    assert len(drawing.lines) == 1
    assert (tmp_path / "stages" / "01_enhanced.png").is_file()
    assert (tmp_path / "stages" / "02_binary_mask.png").is_file()
    assert (tmp_path / "stages" / "04_line_mask.png").is_file()
    assert (tmp_path / "stages" / "07_result.png").is_file()


def test_line_through_circle_remains_a_line():
    image = np.full((700, 900, 3), 255, dtype=np.uint8)
    cv2.circle(image, (450, 350), 150, (25, 25, 25), 5)
    cv2.line(image, (150, 350), (750, 350), (25, 25, 25), 5)

    drawing = detect(image)

    assert len(drawing.circles) == 1
    assert len(drawing.lines) == 1
    assert drawing.lines[0].start.y == drawing.lines[0].end.y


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


def test_cli_end_to_end(tmp_path: Path):
    source = tmp_path / "sketch.jpg"
    image = np.full((900, 1200, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (100, 120), (800, 700), (30, 30, 30), 5)
    cv2.circle(image, (450, 410), 90, (30, 30, 30), 5)
    cv2.line(image, (150, 410), (750, 410), (30, 30, 30), 4)
    cv2.imwrite(str(source), image)
    out = tmp_path / "out"

    code = main(["--input", str(source), "--output_dir", str(out)])

    assert code == 0
    assert (out / "sketch.png").stat().st_size > 0
    assert (out / "sketch.pdf").stat().st_size > 0


def test_cli_missing_input(tmp_path: Path):
    assert main(["--input", str(tmp_path / "missing.jpg")]) == 1


def test_run_sketch_pipeline_returns_ir_and_exports_png_pdf(tmp_path: Path):
    image = np.full((600, 800, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (100, 100), (700, 500), (30, 30, 30), 5)
    cv2.circle(image, (400, 300), 60, (30, 30, 30), 5)
    cv2.line(image, (150, 300), (650, 300), (30, 30, 30), 4)

    sketch_ir, figure = run_sketch_pipeline(image, tmp_path / "missing.onnx")

    assert sketch_ir.outline.vertices is not None
    assert len(sketch_ir.holes) == 1
    assert len(sketch_ir.centerlines) == 1
    png = tmp_path / "result.png"
    pdf = tmp_path / "result.pdf"
    figure.savefig(png, dpi=100)
    figure.savefig(pdf)

    assert png.stat().st_size > 0
    assert pdf.read_bytes().startswith(b"%PDF")
    rendered_png, rendered_pdf = render(
        sketch_ir, tmp_path, basename="rendered"
    )
    assert rendered_png.stat().st_size > 0
    assert rendered_pdf.read_bytes().startswith(b"%PDF")


def test_run_sketch_pipeline_reports_input_validation_errors():
    image = np.full((80, 120), 255, dtype=np.uint8)

    with pytest.raises(ValueError, match="Ảnh đầu vào không hợp lệ"):
        run_sketch_pipeline(image)


def test_pipeline_keeps_near_edge_circle_and_two_diameters(tmp_path: Path):
    image = np.full((640, 640, 3), 255, dtype=np.uint8)
    cv2.circle(image, (320, 320), 300, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.line(image, (20, 320), (620, 320), (20, 20, 20), 4, cv2.LINE_AA)
    cv2.line(image, (320, 20), (320, 620), (20, 20, 20), 4, cv2.LINE_AA)

    sketch_ir, _ = run_sketch_pipeline(image, tmp_path / "missing.onnx")

    assert sketch_ir.outline.center is not None
    assert sketch_ir.outline.radius == pytest.approx(300, abs=5)
    assert len(sketch_ir.centerlines) == 2
    directions = [
        np.asarray(line.end) - np.asarray(line.start)
        for line in sketch_ir.centerlines
    ]
    assert abs(float(directions[0] @ directions[1])) < 1e-6


def test_pipeline_finds_two_intersecting_holes_in_skew_quad(tmp_path: Path):
    image = np.full((650, 750, 3), 255, dtype=np.uint8)
    vertices = np.asarray(
        [(90, 100), (650, 180), (570, 540), (140, 470)],
        dtype=np.int32,
    )
    cv2.polylines(image, [vertices], True, (20, 20, 20), 5, cv2.LINE_AA)
    cv2.circle(image, (320, 290), 55, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.circle(image, (395, 315), 55, (20, 20, 20), 4, cv2.LINE_AA)

    sketch_ir, _ = run_sketch_pipeline(image, tmp_path / "missing.onnx")

    assert sketch_ir.outline.vertices is not None
    solved_vertices = np.asarray(sketch_ir.outline.vertices)
    assert len(solved_vertices) == 4
    for vertex in vertices:
        distances = np.linalg.norm(solved_vertices - vertex, axis=1)
        assert float(np.min(distances)) < 15
    assert len(sketch_ir.holes) == 2
    assert all(
        hole.radius == pytest.approx(55, abs=8) for hole in sketch_ir.holes
    )
    expected_centers = np.asarray([(320, 290), (395, 315)])
    actual_centers = np.asarray([hole.center for hole in sketch_ir.holes])
    for center in expected_centers:
        distances = np.linalg.norm(actual_centers - center, axis=1)
        assert float(np.min(distances)) < 10
