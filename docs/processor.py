"""Hybrid sketch geometry detection with an OpenCV-only fallback.

The file pipeline uses YOLOv8 ONNX proposals refined against OpenCV contours.
The array-based detector remains available and is used when the model is absent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import Circle, LineSegment, Point, Rectangle, TechnicalDrawing

_CONF_THRESHOLD = 0.25
_NMS_THRESHOLD = 0.40
_CIRCLE_DUPLICATE_DISTANCE_RATIO = 0.15
_MAX_BACKGROUND_NOISE = 30.0
_MIN_MARK_AREA = 4


@dataclass(frozen=True)
class DetectorConfig:
    """Tunable parameters of the detector."""

    max_side: int = 1600
    """Larger images are downscaled so the longest side equals this value."""
    threshold_offset: int = 6
    """How much darker than its neighbourhood a pixel must be to count as ink."""
    min_size_ratio: float = 0.03
    """Features smaller than this fraction of the image diagonal are ignored."""
    snap_angle_deg: float = 10.0
    """Geometry within this angle of horizontal/vertical is snapped."""


def load_image(path: str | Path) -> np.ndarray:
    """Read an image file as BGR. Works with non-ASCII paths.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be decoded as an image.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Not a readable image: {path}")
    return image


def _enhance_image(image: np.ndarray) -> np.ndarray:
    """Normalize paper illumination and stretch pencil-mark contrast."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel_size = max(31, min(101, (min(gray.shape) // 18) | 1))
    background = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)
    darkness = np.maximum(255.0 - normalized.astype(np.float32), 0)
    high_noise_floor = float(np.percentile(darkness, 99.5))
    noise_floor = (
        high_noise_floor
        if high_noise_floor <= _MAX_BACKGROUND_NOISE
        else float(np.percentile(darkness, 90))
    )
    dark_pixels = (darkness > noise_floor).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        dark_pixels, connectivity=8
    )
    retained_labels = (
        stats[:, cv2.CC_STAT_AREA] >= _MIN_MARK_AREA
    ).astype(np.uint8)
    retained_labels[0] = 0
    retained = retained_labels[labels]
    signal = np.maximum(darkness - noise_floor, 0)
    signal *= retained
    active = signal[retained > 0]
    if active.size == 0:
        stretched = normalized
    else:
        high = float(np.percentile(active, 99))
        if high <= 0:
            stretched = normalized
        else:
            stretched = np.clip(
                255.0 - signal * (255.0 / high), 0, 255
            ).astype(np.uint8)
    return cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)


def preprocess(image: np.ndarray, config: DetectorConfig) -> np.ndarray:
    """Return a binary mask (ink = 255) of the sketch."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    if min(gray.shape) < 3:
        _, binary = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )
        return binary
    max_block = min(gray.shape)
    if max_block % 2 == 0:
        max_block -= 1
    block = min(max_block, max(31, (max(gray.shape) // 20) | 1))
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        config.threshold_offset,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def _stroke_width(mask: np.ndarray) -> float:
    """Estimate pen thickness as 2 * area / perimeter."""
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    if perimeter == 0:
        return 1.0
    return max(1.0, 2.0 * cv2.countNonZero(mask) / perimeter)


def _fit_circle(contour: np.ndarray) -> tuple[float, float, float, float] | None:
    """Fit a least-squares circle and return centre, radius, and radial error."""
    points = contour.reshape(-1, 2).astype(np.float64)
    if len(points) < 8:
        return None
    x_values, y_values = points.T
    matrix = np.column_stack(
        (2 * x_values, 2 * y_values, np.ones_like(x_values))
    )
    target = x_values**2 + y_values**2
    solution, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
    if rank < 3:
        return None
    center_x, center_y, constant = solution
    radius_squared = constant + center_x**2 + center_y**2
    if radius_squared <= 0:
        return None
    radius = float(math.sqrt(radius_squared))
    distances = np.hypot(x_values - center_x, y_values - center_y)
    radial_error = float(np.std(distances) / radius)
    return float(center_x), float(center_y), radius, radial_error


def _circle_coverage(
    mask: np.ndarray, center_x: float, center_y: float, radius: float
) -> tuple[int, int]:
    """Count occupied ten-degree arcs and the longest empty arc run."""
    tolerance = max(4.0, 0.07 * radius)
    left = max(0, int(math.floor(center_x - radius - tolerance)))
    right = min(mask.shape[1], int(math.ceil(center_x + radius + tolerance + 1)))
    top = max(0, int(math.floor(center_y - radius - tolerance)))
    bottom = min(mask.shape[0], int(math.ceil(center_y + radius + tolerance + 1)))
    region = mask[top:bottom, left:right]
    ys, xs = np.nonzero(region)
    dx = xs + left - center_x
    dy = ys + top - center_y
    distances = np.hypot(dx, dy)
    in_ring = np.abs(distances - radius) <= tolerance
    angles = np.mod(np.arctan2(dy[in_ring], dx[in_ring]), 2 * math.pi)
    bins = np.minimum((angles * (36 / (2 * math.pi))).astype(int), 35)
    occupied = np.bincount(bins, minlength=36) > 0
    longest_gap = 0
    current_gap = 0
    for is_occupied in np.tile(occupied, 2):
        current_gap = 0 if is_occupied else current_gap + 1
        longest_gap = max(longest_gap, current_gap)
    return int(np.count_nonzero(occupied)), min(longest_gap, 36)


def _verify_circle(
    mask: np.ndarray,
    contour: np.ndarray,
    offset: tuple[int, int],
    image_shape: tuple[int, int],
    stroke_adjustment: float = 0.0,
) -> Circle | None:
    """Accept only circles with uniform radii and near-complete angular support."""
    fitted = _fit_circle(contour)
    if fitted is None:
        return None
    center_x, center_y, radius, radial_error = fitted
    min_radius = max(12.0, 0.02 * min(image_shape))
    if radius < min_radius or radial_error > 0.08:
        return None
    occupied_arcs, longest_gap = _circle_coverage(
        mask, center_x, center_y, radius
    )
    if occupied_arcs < 28 or longest_gap > 6:
        return None
    adjusted_radius = radius + stroke_adjustment
    if adjusted_radius <= 0:
        return None
    return Circle(
        center=Point(x=offset[0] + center_x, y=offset[1] + center_y),
        radius=adjusted_radius,
    )


def _verify_box_circle(
    mask: np.ndarray,
    box: tuple[float, float, float, float],
    image_shape: tuple[int, int],
) -> Circle | None:
    """Fit a circle near a model proposal centre when contours overlap."""
    cropped = _roi(mask, box)
    if cropped is None:
        return None
    region, left, top = cropped
    _, _, box_width, box_height = box
    center_x = box[0] + box_width / 2 - left
    center_y = box[1] + box_height / 2 - top
    expected_radius = (box_width + box_height) / 4
    if expected_radius <= 0:
        return None
    ys, xs = np.nonzero(region)
    distances = np.hypot(xs - center_x, ys - center_y)
    tolerance = max(6.0, 0.12 * expected_radius)
    selected = np.abs(distances - expected_radius) <= tolerance
    points = np.column_stack((xs[selected], ys[selected])).astype(np.int32)
    if len(points) < 20:
        return None
    contour = points.reshape(-1, 1, 2)
    stroke = _stroke_width(region)
    return _verify_circle(
        region,
        contour,
        (left, top),
        image_shape,
        stroke_adjustment=-stroke / 2,
    )


def _verify_rectangle(
    mask: np.ndarray,
    contour: np.ndarray,
    offset: tuple[int, int],
    image_shape: tuple[int, int],
) -> Rectangle | None:
    """Accept a rectangle only when all four orthogonal edges have ink support."""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    _, _, width, height = cv2.boundingRect(contour)
    if (
        area < 0.01 * image_shape[0] * image_shape[1]
        or perimeter <= 0
        or width <= 0
        or height <= 0
        or area / (width * height) < 0.82
    ):
        return None

    hull = cv2.convexHull(contour)
    approximation = cv2.approxPolyDP(hull, 0.02 * perimeter, True)
    if len(approximation) != 4:
        return None
    vertices = approximation.reshape(-1, 2).astype(np.float32)
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths == 0):
        return None
    cosines = np.sum(edges * np.roll(edges, -1, axis=0), axis=1)
    cosines /= lengths * np.roll(lengths, -1)
    if np.any(np.abs(cosines) > math.sin(math.radians(15))):
        return None

    supported_mask = cv2.dilate(
        mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
        sample_count = max(2, int(math.ceil(np.linalg.norm(end - start))))
        samples = np.linspace(start, end, sample_count).round().astype(int)
        coverage = np.mean(
            supported_mask[samples[:, 1], samples[:, 0]] > 0
        )
        if coverage < 0.65:
            return None

    (center_x, center_y), (rect_width, rect_height), angle = cv2.minAreaRect(
        contour
    )
    rect_width, rect_height, angle = _snap_rect_angle(
        rect_width, rect_height, angle, 7.0
    )
    return Rectangle(
        center=Point(x=offset[0] + float(center_x), y=offset[1] + float(center_y)),
        width=float(rect_width),
        height=float(rect_height),
        angle=float(angle),
    )


def _verify_ring_candidate(
    mask: np.ndarray,
    center_x: float,
    center_y: float,
    radius: float,
    image_shape: tuple[int, int],
) -> Circle | None:
    """Validate a proposed circle against the local stroke pixels."""
    tolerance = max(6.0, 0.12 * radius)
    left = max(0, int(math.floor(center_x - radius - tolerance)))
    right = min(mask.shape[1], int(math.ceil(center_x + radius + tolerance + 1)))
    top = max(0, int(math.floor(center_y - radius - tolerance)))
    bottom = min(mask.shape[0], int(math.ceil(center_y + radius + tolerance + 1)))
    region = mask[top:bottom, left:right]
    ys, xs = np.nonzero(region)
    distances = np.hypot(xs + left - center_x, ys + top - center_y)
    selected = np.abs(distances - radius) <= tolerance
    points = np.column_stack((xs[selected], ys[selected])).astype(np.int32)
    if len(points) < 20:
        return None
    return _verify_circle(
        region,
        points.reshape(-1, 1, 2),
        (left, top),
        image_shape,
    )


def _detect_circles(mask: np.ndarray) -> tuple[list[Circle], np.ndarray]:
    """Find circular outer contours and return their perimeter mask."""
    contours, _ = cv2.findContours(
        mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    circle_mask = np.zeros_like(mask)
    circles: list[Circle] = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if min(width, height) < 2 * max(12.0, 0.02 * min(mask.shape)):
            continue
        local_mask = mask[y : y + height, x : x + width]
        stroke = _stroke_width(local_mask)
        circle = _verify_circle(
            mask,
            contour,
            (0, 0),
            mask.shape,
            stroke_adjustment=-stroke / 2,
        )
        if circle is None:
            continue
        if any(_same_circle(circle, known) for known in circles):
            continue
        circles.append(circle)
        cv2.circle(
            circle_mask,
            (int(round(circle.center.x)), int(round(circle.center.y))),
            int(round(circle.radius)),
            255,
            max(6, int(math.ceil(0.06 * circle.radius))),
        )
    min_radius = max(12, int(round(0.02 * min(mask.shape))))
    hough_circles = cv2.HoughCircles(
        mask,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, int(0.08 * min(mask.shape))),
        param1=100,
        param2=30,
        minRadius=min_radius,
        maxRadius=max(min_radius, min(mask.shape) // 2),
    )
    if hough_circles is not None:
        for center_x, center_y, radius in hough_circles[0]:
            circle = _verify_ring_candidate(
                mask,
                float(center_x),
                float(center_y),
                float(radius),
                mask.shape,
            )
            if circle is None or any(
                _same_circle(circle, known) for known in circles
            ):
                continue
            circles.append(circle)
            cv2.circle(
                circle_mask,
                (int(round(circle.center.x)), int(round(circle.center.y))),
                int(round(circle.radius)),
                255,
                max(6, int(math.ceil(0.06 * circle.radius))),
            )
    return circles, circle_mask


def _detect_large_circle(
    mask: np.ndarray,
) -> tuple[Circle, np.ndarray] | None:
    """Find a near-frame-size circular contour and its perimeter mask."""
    contours, _ = cv2.findContours(
        mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    min_diameter = 0.6 * min(mask.shape[:2])
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, width, height = cv2.boundingRect(contour)
        if min(width, height) < min_diameter:
            continue
        local_mask = mask[y : y + height, x : x + width]
        stroke = _stroke_width(local_mask)
        circle = _verify_circle(
            mask,
            contour,
            (0, 0),
            mask.shape,
            stroke_adjustment=-stroke / 2,
        )
        if circle is None:
            continue
        perimeter_mask = np.zeros_like(mask)
        cv2.circle(
            perimeter_mask,
            (int(round(circle.center.x)), int(round(circle.center.y))),
            int(round(circle.radius)),
            255,
            max(6, int(math.ceil(0.06 * circle.radius))),
        )
        return circle, perimeter_mask
    return None


def _snap_rect_angle(
    width: float, height: float, angle: float, tolerance: float
) -> tuple[float, float, float]:
    """Normalise angle to (-45, 45] and snap small rotations to zero."""
    while angle > 45:
        angle -= 90
        width, height = height, width
    while angle <= -45:
        angle += 90
        width, height = height, width
    if abs(angle) < tolerance:
        angle = 0.0
    return width, height, angle


def snap_line(line: LineSegment, tolerance_deg: float = 10.0) -> LineSegment:
    """Make a nearly horizontal or vertical segment exactly so."""
    dx = line.end.x - line.start.x
    dy = line.end.y - line.start.y
    angle = math.degrees(math.atan2(abs(dy), abs(dx)))
    if angle < tolerance_deg:
        y = (line.start.y + line.end.y) / 2
        return LineSegment(
            start=Point(x=line.start.x, y=y), end=Point(x=line.end.x, y=y)
        )
    if angle > 90 - tolerance_deg:
        x = (line.start.x + line.end.x) / 2
        return LineSegment(
            start=Point(x=x, y=line.start.y), end=Point(x=x, y=line.end.y)
        )
    return line


def _segment(p1: np.ndarray, p2: np.ndarray) -> LineSegment:
    """Build a segment with a stable direction (left-to-right, top-down)."""
    a, b = sorted(
        ((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])))
    )
    return LineSegment(start=Point(x=a[0], y=a[1]), end=Point(x=b[0], y=b[1]))


def _try_merge(
    a: LineSegment, b: LineSegment, offset_tol: float, gap_tol: float
) -> LineSegment | None:
    """Merge two segments if they are nearly collinear and touching."""
    long, short = (a, b) if a.length >= b.length else (b, a)
    origin = np.array([long.start.x, long.start.y])
    axis = np.array([long.end.x, long.end.y]) - origin
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])
    ends = [
        np.array([short.start.x, short.start.y]) - origin,
        np.array([short.end.x, short.end.y]) - origin,
    ]
    direction = ends[1] - ends[0]
    cos_between = abs(direction @ axis) / max(np.linalg.norm(direction), 1e-9)
    if short.length > 3 * offset_tol and cos_between < math.cos(math.radians(5)):
        return None
    if any(abs(e @ normal) > offset_tol for e in ends):
        return None
    positions = sorted(float(e @ axis) for e in ends)
    if positions[0] > long.length + gap_tol or positions[1] < -gap_tol:
        return None
    low = min(0.0, positions[0])
    high = max(long.length, positions[1])
    return _segment(origin + axis * low, origin + axis * high)


def _merge_segments(
    segments: list[LineSegment], offset_tol: float, gap_tol: float
) -> list[LineSegment]:
    """Repeatedly merge duplicate/fragmented segments."""
    merged: list[LineSegment] = []
    for segment in sorted(segments, key=lambda s: s.length, reverse=True):
        index = 0
        while index < len(merged):
            union = _try_merge(segment, merged[index], offset_tol, gap_tol)
            if union is None:
                index += 1
            else:
                segment = union
                del merged[index]
                index = 0
        merged.append(segment)
    return merged


def _discard_duplicate_subsegments(
    segments: list[LineSegment], tolerance: float = 8.0
) -> list[LineSegment]:
    """Drop short noisy fragments already covered by a longer aligned stroke."""
    ordered = sorted(segments, key=lambda segment: segment.length, reverse=True)
    retained: list[LineSegment] = []
    for candidate in ordered:
        candidate_start = np.array([candidate.start.x, candidate.start.y])
        candidate_end = np.array([candidate.end.x, candidate.end.y])
        candidate_axis = candidate_end - candidate_start
        candidate_length = np.linalg.norm(candidate_axis)
        duplicate = False
        for known in retained:
            if candidate.length > max(80.0, 0.2 * known.length):
                continue
            known_start = np.array([known.start.x, known.start.y])
            known_end = np.array([known.end.x, known.end.y])
            known_axis = known_end - known_start
            known_length = np.linalg.norm(known_axis)
            known_axis /= known_length
            direction_cosine = abs(candidate_axis @ known_axis) / max(
                candidate_length, 1e-9
            )
            if direction_cosine < math.cos(math.radians(10)):
                continue
            normal = np.array([-known_axis[1], known_axis[0]])
            if max(
                abs((candidate_start - known_start) @ normal),
                abs((candidate_end - known_start) @ normal),
            ) > tolerance:
                continue
            projections = sorted(
                (
                    (candidate_start - known_start) @ known_axis,
                    (candidate_end - known_start) @ known_axis,
                )
            )
            overlap = max(
                0.0,
                min(projections[1], known_length)
                - max(projections[0], 0.0),
            )
            if overlap >= 0.75 * candidate_length:
                duplicate = True
                break
        if not duplicate:
            retained.append(candidate)
    return retained


def _detect_lines(
    mask: np.ndarray, stroke: float, min_length: float
) -> list[LineSegment]:
    """Find straight strokes in a mask that contains no closed shapes."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    segments: list[LineSegment] = []
    for label in range(1, count):
        width = stats[label, cv2.CC_STAT_WIDTH]
        height = stats[label, cv2.CC_STAT_HEIGHT]
        if math.hypot(width, height) < min_length:
            continue
        ys, xs = np.nonzero(labels == label)
        points = np.column_stack((xs, ys)).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(
            points, cv2.DIST_L2, 0, 0.01, 0.01
        ).ravel()
        axis = np.array([vx, vy])
        origin = np.array([x0, y0])
        along = (points - origin) @ axis
        across = (points - origin) @ np.array([-vy, vx])
        length = float(along.max() - along.min())
        if np.abs(across).max() <= max(2.0 * stroke, 0.025 * length):
            segments.append(
                _segment(
                    origin + axis * along.min(), origin + axis * along.max()
                )
            )
            continue
        blob = np.where(labels == label, 255, 0).astype(np.uint8)
        found = cv2.HoughLinesP(
            blob,
            1,
            np.pi / 360,
            threshold=max(20, int(min_length * 0.6)),
            minLineLength=min_length,
            maxLineGap=3 * stroke,
        )
        if found is None:
            continue
        raw = [_segment(r[:2], r[2:]) for r in found.reshape(-1, 4)]
        segments.extend(
            _merge_segments(raw, 2.0 * stroke, min(20.0, 8.0 * stroke))
        )
    return [s for s in segments if s.length >= min_length]


def _classify_hole(
    contour: np.ndarray,
    stroke: float,
    mask: np.ndarray,
    image_shape: tuple[int, int],
) -> Rectangle | Circle | None:
    """Classify a closed inner boundary using the geometric invariants."""
    circle = _verify_circle(
        mask, contour, (0, 0), image_shape, stroke_adjustment=stroke / 2
    )
    if circle is not None:
        return circle
    rectangle = _verify_rectangle(mask, contour, (0, 0), image_shape)
    if rectangle is not None:
        return Rectangle(
            center=rectangle.center,
            width=rectangle.width + stroke,
            height=rectangle.height + stroke,
            angle=rectangle.angle,
        )
    return None


def detect(
    image: np.ndarray, config: DetectorConfig | None = None
) -> TechnicalDrawing:
    """Detect lines, rectangles and circles in a sketch image.

    Args:
        image: BGR or grayscale ``uint8`` image with dark ink on light paper.
        config: Optional detector parameters.

    Returns:
        The regularised drawing, in the coordinates of the (possibly
        downscaled) working image.

    Raises:
        ValueError: If ``image`` is empty or not ``uint8``.
    """
    return _detect_opencv(image, config or DetectorConfig())


def _draw_stages_geometry(
    image: np.ndarray,
    lines: list[LineSegment],
    rectangles: list[Rectangle],
    circles: list[Circle],
) -> np.ndarray:
    """Render detected geometry over an image for pipeline inspection."""
    overlay = image.copy()
    for circle in circles:
        cv2.circle(
            overlay,
            (int(round(circle.center.x)), int(round(circle.center.y))),
            int(round(circle.radius)),
            (0, 180, 255),
            2,
        )
    for rectangle in rectangles:
        corners = np.array(
            [
                [round(point.x), round(point.y)]
                for point in rectangle.corners()
            ],
            dtype=np.int32,
        )
        cv2.polylines(overlay, [corners], True, (255, 0, 255), 2)
    for line in lines:
        cv2.line(
            overlay,
            (int(round(line.start.x)), int(round(line.start.y))),
            (int(round(line.end.x)), int(round(line.end.y))),
            (0, 200, 0),
            2,
        )
    return overlay


def _detect_opencv(
    image: np.ndarray,
    config: DetectorConfig,
    stages: dict[str, np.ndarray] | None = None,
    include_lines: bool = True,
) -> TechnicalDrawing:
    """Run the geometric detector using OpenCV proposals only."""
    if image is None or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("Expected a non-empty uint8 image.")

    scale = config.max_side / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    image = _enhance_image(image)
    height, width = image.shape[:2]
    if stages is not None:
        stages["01_enhanced"] = image.copy()
    min_size = config.min_size_ratio * math.hypot(width, height)
    line_min_length = max(20.0, 0.045 * min(width, height))

    binary = preprocess(image, config)
    if stages is not None:
        stages["02_binary_mask"] = binary.copy()
    circles, circle_mask = _detect_circles(binary)
    binary = cv2.bitwise_and(binary, cv2.bitwise_not(circle_mask))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)

    rectangles: list[Rectangle] = []
    lines: list[LineSegment] = []

    for label in range(1, count):
        x, y, w, h = stats[label, :4]
        if math.hypot(w, h) < min_size:
            continue
        pad = 4
        mask = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
        mask[pad : pad + h, pad : pad + w][
            labels[y : y + h, x : x + w] == label
        ] = 255
        offset = np.array([x - pad, y - pad], dtype=float)
        stroke = _stroke_width(mask)
        residual = mask.copy()

        contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
        )
        for contour, info in zip(contours, hierarchy[0]):
            if info[3] < 0:
                continue
            _, _, hole_w, hole_h = cv2.boundingRect(contour)
            if min(hole_w, hole_h) < min_size / 2:
                continue
            shape = _classify_hole(
                contour, stroke, mask, (height, width)
            )
            if shape is None:
                continue
            erase = max(2, int(math.ceil(stroke * 3.0)))
            cv2.drawContours(residual, [contour], -1, 0, erase)
            if isinstance(shape, Rectangle):
                center = Point(
                    x=shape.center.x + offset[0], y=shape.center.y + offset[1]
                )
                rectangles.append(shape.model_copy(update={"center": center}))
            elif isinstance(shape, Circle):
                center = Point(
                    x=shape.center.x + offset[0], y=shape.center.y + offset[1]
                )
                local_circle = shape.model_copy(update={"center": center})
                if not any(
                    math.hypot(
                        known.center.x - local_circle.center.x,
                        known.center.y - local_circle.center.y,
                    )
                    <= max(stroke, 3.0)
                    and abs(known.radius - local_circle.radius)
                    <= max(stroke, 3.0)
                    for known in circles
                ):
                    circles.append(local_circle)

        if include_lines:
            for line in _detect_lines(residual, stroke, line_min_length):
                lines.append(
                    _segment(
                        np.array([line.start.x, line.start.y]) + offset,
                        np.array([line.end.x, line.end.y]) + offset,
                    )
                )

    if stages is not None:
        stages["05_line_candidates"] = _draw_stages_geometry(
            image, lines, [], []
        )
    lines = _merge_segments(lines, 8.0, 20.0)
    lines = _discard_duplicate_subsegments(
        lines, max(8.0, 0.025 * min(width, height))
    )
    lines = _merge_segments(
        [snap_line(line, min(6.0, config.snap_angle_deg)) for line in lines],
        8.0,
        20.0,
    )
    lines = _discard_duplicate_subsegments(
        lines, max(8.0, 0.025 * min(width, height))
    )
    drawing = TechnicalDrawing(
        image_width=width,
        image_height=height,
        lines=tuple(lines),
        rectangles=tuple(rectangles),
        circles=tuple(circles),
    )
    if stages is not None:
        stages["03_verified_shapes"] = _draw_stages_geometry(
            image, [], rectangles, circles
        )
        line_mask = _build_line_mask(binary, circles, rectangles)
        stages["04_line_mask"] = line_mask.copy()
        stages["06_regularized_lines"] = _draw_stages_geometry(
            image, list(drawing.lines), [], []
        )
        stages["07_result"] = _draw_stages_geometry(
            image, list(drawing.lines), rectangles, circles
        )
    return drawing


def _predict_boxes(
    image: np.ndarray,
    net: cv2.dnn_Net,
    conf_threshold: float = _CONF_THRESHOLD,
    nms_threshold: float = _NMS_THRESHOLD,
) -> list[tuple[int, float, float, float, float]]:
    """Return class-aware, non-overlapping model boxes."""
    blob = cv2.dnn.blobFromImage(
        image, 1 / 255.0, (640, 640), swapRB=True, crop=False
    )
    net.setInput(blob)
    output = np.asarray(net.forward())
    if output.shape != (1, 7, 8400):
        raise ValueError(
            f"Expected model output shape (1, 7, 8400), got {output.shape}."
        )

    predictions = output[0].T
    boxes: list[tuple[int, float, float, float, float]] = []
    for class_id in range(3):
        class_boxes: list[list[int]] = []
        confidences: list[float] = []
        coordinates: list[tuple[float, float, float, float]] = []
        for prediction in predictions:
            scores = prediction[4:]
            detected_class = int(np.argmax(scores))
            confidence = float(scores[detected_class])
            if detected_class != class_id or confidence < conf_threshold:
                continue
            center_x, center_y, width, height = prediction[:4]
            x = float(center_x - width / 2)
            y = float(center_y - height / 2)
            box_width = float(width)
            box_height = float(height)
            class_boxes.append(
                [
                    int(round(x)),
                    int(round(y)),
                    max(1, int(round(box_width))),
                    max(1, int(round(box_height))),
                ]
            )
            confidences.append(confidence)
            coordinates.append((x, y, box_width, box_height))

        if not class_boxes:
            continue
        selected = cv2.dnn.NMSBoxes(
            class_boxes, confidences, conf_threshold, nms_threshold
        )
        selected_indices = (
            {int(index) for index in np.asarray(selected).reshape(-1)}
            if selected is not None
            else set()
        )
        if class_id == 0:
            ordered_indices = sorted(
                range(len(class_boxes)),
                key=lambda index: confidences[index],
                reverse=True,
            )
            for index in ordered_indices:
                if index in selected_indices:
                    continue
                center_x = coordinates[index][0] + coordinates[index][2] / 2
                center_y = coordinates[index][1] + coordinates[index][3] / 2
                min_dimension = min(coordinates[index][2:])
                is_distinct = all(
                    math.hypot(
                        center_x
                        - (coordinates[kept][0] + coordinates[kept][2] / 2),
                        center_y
                        - (coordinates[kept][1] + coordinates[kept][3] / 2),
                    )
                    >= _CIRCLE_DUPLICATE_DISTANCE_RATIO
                    * min(
                        min_dimension,
                        coordinates[kept][2],
                        coordinates[kept][3],
                    )
                    for kept in selected_indices
                )
                if is_distinct:
                    selected_indices.add(index)
        for index in sorted(
            selected_indices, key=lambda item: confidences[item], reverse=True
        ):
            x, y, width, height = coordinates[int(index)]
            boxes.append((class_id, x, y, width, height))
    return boxes


def _roi(
    mask: np.ndarray, box: tuple[float, float, float, float]
) -> tuple[np.ndarray, int, int] | None:
    """Crop a detector box to the image bounds."""
    x, y, width, height = box
    left = max(0, int(math.floor(x)))
    top = max(0, int(math.floor(y)))
    right = min(mask.shape[1], int(math.ceil(x + width)))
    bottom = min(mask.shape[0], int(math.ceil(y + height)))
    if left >= right or top >= bottom:
        return None
    return mask[top:bottom, left:right], left, top


def _refine_shape(
    mask: np.ndarray,
    box: tuple[float, float, float, float],
    class_id: int | None = None,
) -> Circle | Rectangle | None:
    """Verify and measure the largest contour inside a model box."""
    cropped = _roi(mask, box)
    if cropped is None:
        return None
    region, left, top = cropped
    if class_id == 0:
        circle = _verify_box_circle(mask, box, mask.shape[:2])
        if circle is not None:
            return circle
    contours, _ = cv2.findContours(
        region.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    stroke = _stroke_width(region)
    circle = _verify_circle(
        region,
        contour,
        (left, top),
        mask.shape[:2],
        stroke_adjustment=-stroke / 2,
    )
    if circle is not None:
        return circle
    rectangle = _verify_rectangle(
        region, contour, (left, top), mask.shape[:2]
    )
    if rectangle is None:
        return _verify_box_circle(mask, box, mask.shape[:2])
    width = rectangle.width - stroke
    height = rectangle.height - stroke
    if width <= 0 or height <= 0:
        return None
    return Rectangle(
        center=rectangle.center,
        width=float(width),
        height=float(height),
        angle=rectangle.angle,
    )


def _refine_line(
    mask: np.ndarray,
    box: tuple[float, float, float, float],
    circles: list[Circle],
    min_length: float,
) -> LineSegment | None:
    """Extract the longest straight stroke inside a model box."""
    cropped = _roi(mask, box)
    if cropped is None:
        return None
    region, left, top = cropped
    region = region.copy()
    for circle in circles:
        center = (
            int(round(circle.center.x - left)),
            int(round(circle.center.y - top)),
        )
        cv2.circle(
            region,
            center,
            int(round(circle.radius)),
            0,
            max(6, int(math.ceil(0.06 * circle.radius))),
        )
    if not cv2.countNonZero(region):
        return None
    found = cv2.HoughLinesP(
        region,
        1,
        np.pi / 360,
        threshold=max(8, int(min_length * 0.4)),
        minLineLength=max(1, int(round(min_length))),
        maxLineGap=20,
    )
    if found is None:
        return None
    segments = [
        _segment(
            np.array([x1 + left, y1 + top]),
            np.array([x2 + left, y2 + top]),
        )
        for x1, y1, x2, y2 in found.reshape(-1, 4)
    ]
    merged = _merge_segments(segments, 8.0, 20.0)
    valid = [segment for segment in merged if segment.length >= min_length]
    return max(valid, key=lambda segment: segment.length, default=None)


def _build_line_mask(
    mask: np.ndarray,
    circles: list[Circle],
    rectangles: list[Rectangle],
) -> np.ndarray:
    """Remove validated closed-shape strokes before extracting line geometry."""
    line_mask = mask.copy()
    for circle in circles:
        cv2.circle(
            line_mask,
            (int(round(circle.center.x)), int(round(circle.center.y))),
            int(round(circle.radius)),
            0,
            max(6, int(math.ceil(0.06 * circle.radius))),
        )
    for rectangle in rectangles:
        corners = rectangle.corners()
        points = np.array(
            [[round(point.x), round(point.y)] for point in corners],
            dtype=np.int32,
        )
        cv2.polylines(line_mask, [points], True, 0, 5)
    return line_mask


def _hough_segments(
    mask: np.ndarray,
    min_length: float,
    offset: tuple[int, int] = (0, 0),
) -> list[LineSegment]:
    """Find line segments in a mask and translate them to image coordinates."""
    found = cv2.HoughLinesP(
        mask,
        1,
        np.pi / 360,
        threshold=max(12, int(min_length * 0.45)),
        minLineLength=max(1, int(round(min_length))),
        maxLineGap=20,
    )
    if found is None:
        return []
    shift = np.asarray(offset)
    return [
        _segment(
            np.asarray([x1, y1]) + shift,
            np.asarray([x2, y2]) + shift,
        )
        for x1, y1, x2, y2 in found.reshape(-1, 4)
    ]


def _is_rectangle_edge(
    line: LineSegment, rectangle: Rectangle, tolerance: float = 8.0
) -> bool:
    """Check whether a line overlaps one of a rectangle's edges."""
    line_start = np.array([line.start.x, line.start.y])
    line_end = np.array([line.end.x, line.end.y])
    line_axis = line_end - line_start
    line_length = np.linalg.norm(line_axis)
    if line_length == 0:
        return False
    line_axis /= line_length
    corners = rectangle.corners()
    for start, end in zip(corners, corners[1:] + corners[:1]):
        edge_start = np.array([start.x, start.y])
        edge_end = np.array([end.x, end.y])
        edge = edge_end - edge_start
        edge_length = np.linalg.norm(edge)
        if edge_length == 0:
            continue
        edge_axis = edge / edge_length
        cross = line_axis[0] * edge_axis[1] - line_axis[1] * edge_axis[0]
        if abs(cross) > math.sin(math.radians(10)):
            continue
        normal = np.array([-edge_axis[1], edge_axis[0]])
        if max(
            abs((line_start - edge_start) @ normal),
            abs((line_end - edge_start) @ normal),
        ) > tolerance:
            continue
        projections = sorted(
            (
                (line_start - edge_start) @ edge_axis,
                (line_end - edge_start) @ edge_axis,
            )
        )
        overlap = max(
            0.0, min(projections[1], edge_length) - max(projections[0], 0.0)
        )
        if overlap >= 0.5 * min(line_length, edge_length):
            return True
    return False


def _snap_line_vertices(
    lines: list[LineSegment], radius: float = 18.0
) -> list[LineSegment]:
    """Snap nearby segment endpoints to shared vertex coordinates."""
    endpoints = [
        np.array([point.x, point.y], dtype=float)
        for line in lines
        for point in (line.start, line.end)
    ]
    original_endpoints = [point.copy() for point in endpoints]
    parents = list(range(len(endpoints)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for first in range(len(endpoints)):
        for second in range(first + 1, len(endpoints)):
            if first // 2 == second // 2:
                continue
            if np.linalg.norm(endpoints[first] - endpoints[second]) <= radius:
                root_first = find(first)
                root_second = find(second)
                if root_first != root_second:
                    parents[root_second] = root_first

    clusters: dict[int, list[int]] = {}
    for index in range(len(endpoints)):
        clusters.setdefault(find(index), []).append(index)
    for indices in clusters.values():
        if len(indices) < 2:
            continue
        normals = []
        offsets = []
        for index in indices:
            line_index = index // 2
            start = original_endpoints[2 * line_index]
            end = original_endpoints[2 * line_index + 1]
            direction = end - start
            length = np.linalg.norm(direction)
            if length == 0:
                continue
            normal = np.array([-direction[1], direction[0]]) / length
            normals.append(normal)
            offsets.append(normal @ start)
        vertex = np.mean(
            [original_endpoints[index] for index in indices], axis=0
        )
        if len(normals) >= 2 and np.linalg.matrix_rank(normals) >= 2:
            intersection = np.linalg.lstsq(
                np.asarray(normals), np.asarray(offsets), rcond=None
            )[0]
            if max(
                np.linalg.norm(intersection - original_endpoints[index])
                for index in indices
            ) <= radius:
                vertex = intersection
        for index in indices:
            endpoints[index] = vertex

    return [
        _segment(endpoints[index], endpoints[index + 1])
        for index in range(0, len(endpoints), 2)
    ]


def _same_circle(first: Circle, second: Circle) -> bool:
    """Check whether two measured circles represent the same contour."""
    scale = max(first.radius, second.radius)
    return (
        math.hypot(
            first.center.x - second.center.x,
            first.center.y - second.center.y,
        )
        < _CIRCLE_DUPLICATE_DISTANCE_RATIO * scale
        and abs(first.radius - second.radius)
        < _CIRCLE_DUPLICATE_DISTANCE_RATIO * scale
    )


def _same_rectangle(first: Rectangle, second: Rectangle) -> bool:
    """Check whether two rectangle candidates represent the same object."""
    center_distance = math.hypot(
        first.center.x - second.center.x,
        first.center.y - second.center.y,
    )
    dimension_difference = max(
        abs(first.width - second.width), abs(first.height - second.height)
    )
    tolerance = max(8.0, 0.04 * max(first.width, first.height))
    return center_distance <= tolerance and dimension_difference <= tolerance


def _detect_hybrid(
    image: np.ndarray,
    config: DetectorConfig,
    net: cv2.dnn_Net,
    stages: dict[str, np.ndarray] | None = None,
) -> TechnicalDrawing:
    """Combine global OpenCV proposals with model proposals and ROI refinement."""
    if image is None or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("Expected a non-empty uint8 image.")

    global_drawing = _detect_opencv(
        image, config, stages, include_lines=False
    )
    scale = config.max_side / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    image = _enhance_image(image)
    height, width = image.shape[:2]
    mask = preprocess(image, config)
    if stages is not None:
        stages["01_enhanced"] = image.copy()
        stages["02_binary_mask"] = mask.copy()
    scale_x = width / 640
    scale_y = height / 640
    rectangles = list(global_drawing.rectangles)
    circles = list(global_drawing.circles)
    lines: list[LineSegment] = []
    line_boxes: list[tuple[float, float, float, float]] = []

    detections = _predict_boxes(image, net)
    candidate_overlay = image.copy()
    for class_id, x, y, box_width, box_height in detections:
        box = (
            x * scale_x,
            y * scale_y,
            box_width * scale_x,
            box_height * scale_y,
        )
        if stages is not None:
            left = int(round(box[0]))
            top = int(round(box[1]))
            right = int(round(box[0] + box[2]))
            bottom = int(round(box[1] + box[3]))
            color = (0, 180, 255) if class_id == 0 else (
                (255, 0, 255) if class_id == 1 else (0, 200, 0)
            )
            cv2.rectangle(candidate_overlay, (left, top), (right, bottom), color, 1)
        if class_id in (0, 1):
            shape = _refine_shape(mask, box, class_id)
            if isinstance(shape, Circle):
                if not any(_same_circle(shape, known) for known in circles):
                    circles.append(shape)
            elif isinstance(shape, Rectangle):
                if not any(
                    _same_rectangle(shape, known) for known in rectangles
                ):
                    rectangles.append(shape)
        else:
            line_boxes.append(box)

    large_circle = _detect_large_circle(mask)
    if large_circle is not None:
        circle, _ = large_circle
        if not any(_same_circle(circle, known) for known in circles):
            circles.append(circle)
    line_min_length = max(20.0, 0.045 * min(width, height))
    line_mask = _build_line_mask(mask, circles, rectangles)
    if stages is not None:
        stages["03_model_candidates"] = candidate_overlay
        stages["03_verified_shapes"] = _draw_stages_geometry(
            image, [], rectangles, circles
        )
        stages["04_line_mask"] = line_mask.copy()
    lines.extend(
        _detect_lines(line_mask, _stroke_width(line_mask), line_min_length)
    )
    lines.extend(_hough_segments(line_mask, line_min_length))
    for box in line_boxes:
        line = _refine_line(line_mask, box, [], line_min_length)
        if line is not None:
            lines.append(line)

    if stages is not None:
        stages["05_line_candidates"] = _draw_stages_geometry(
            image, lines, [], []
        )
    lines = [
        line
        for line in _merge_segments(lines, 8.0, 20.0)
        if not any(_is_rectangle_edge(line, rectangle) for rectangle in rectangles)
    ]
    lines = [
        snap_line(line, min(6.0, config.snap_angle_deg)) for line in lines
    ]
    lines = _merge_segments(lines, 8.0, 20.0)
    lines = _discard_duplicate_subsegments(
        lines, max(8.0, 0.025 * min(width, height))
    )
    if stages is not None:
        stages["06_regularized_lines"] = _draw_stages_geometry(
            image, lines, [], []
        )
    lines = _snap_line_vertices(
        lines, max(12.0, 0.025 * min(width, height))
    )
    drawing = TechnicalDrawing(
        image_width=width,
        image_height=height,
        lines=tuple(lines),
        rectangles=tuple(rectangles),
        circles=tuple(circles),
    )
    if stages is not None:
        stages["05_line_candidates"] = _draw_stages_geometry(
            image, lines, [], []
        )
        stages["07_result"] = _draw_stages_geometry(
            image, lines, rectangles, circles
        )
    return drawing


def _resolve_model_path(model_path: str | Path | None) -> Path:
    """Resolve the requested ONNX model or the project defaults."""
    if model_path is not None:
        return Path(model_path)
    module_dir = Path(__file__).resolve().parent
    model_candidates = (
        module_dir / "models" / "best.onnx",
        module_dir.parent / "models" / "best.onnx",
        module_dir.parent.parent / "models" / "best.onnx",
    )
    return next(
        (candidate for candidate in model_candidates if candidate.is_file()),
        model_candidates[-1],
    )


def detect_file(
    path: str | Path,
    config: DetectorConfig | None = None,
    model_path: str | Path | None = None,
) -> TechnicalDrawing:
    """Load an image and use the ONNX detector when its model is available."""
    image = load_image(path)
    selected_model = _resolve_model_path(model_path)
    if not selected_model.is_file():
        return detect(image, config)
    net = cv2.dnn.readNetFromONNX(str(selected_model))
    return _detect_hybrid(image, config or DetectorConfig(), net)


def debug_detect_file(
    path: str | Path,
    output_dir: str | Path,
    config: DetectorConfig | None = None,
    model_path: str | Path | None = None,
) -> TechnicalDrawing:
    """Run detection and write intermediate pipeline images as PNG files."""
    image = load_image(path)
    config = config or DetectorConfig()
    selected_model = _resolve_model_path(model_path)
    stages: dict[str, np.ndarray] = {}
    if selected_model.is_file():
        net = cv2.dnn.readNetFromONNX(str(selected_model))
        drawing = _detect_hybrid(image, config, net, stages)
    else:
        drawing = _detect_opencv(image, config, stages)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, stage in stages.items():
        encoded_ok, encoded = cv2.imencode(".png", stage)
        if not encoded_ok:
            raise OSError(f"Could not encode debug image: {name}")
        encoded.tofile(str(destination / f"{name}.png"))
    return drawing
