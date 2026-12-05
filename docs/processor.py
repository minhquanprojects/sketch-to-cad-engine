"""Computer-vision pipeline: sketch photo -> :class:`TechnicalDrawing`.

Steps:
    1. Preprocess (grayscale, blur, adaptive threshold, noise removal).
    2. For each connected ink blob, classify the enclosed regions (holes) as
       rectangles, circles or generic polygons. Using the hole avoids the
       double inner/outer outline that a thick stroke produces.
    3. Erase recognised shapes and detect straight strokes in what remains.
    4. Regularise (snap near-horizontal / near-vertical geometry).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import Circle, LineSegment, Point, Rectangle, TechnicalDrawing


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


def preprocess(image: np.ndarray, config: DetectorConfig) -> np.ndarray:
    """Return a binary mask (ink = 255) of the sketch."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    block = max(31, (max(gray.shape) // 20) | 1)  # must be odd
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        config.threshold_offset,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def _stroke_width(mask: np.ndarray) -> float:
    """Estimate pen thickness as 2 * area / perimeter."""
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    if perimeter == 0:
        return 1.0
    return max(1.0, 2.0 * cv2.countNonZero(mask) / perimeter)


def _detect_circles(
    mask: np.ndarray, min_size: float
) -> tuple[list[Circle], np.ndarray]:
    """Find circular outer contours and return their perimeter mask."""
    contours, _ = cv2.findContours(
        mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    circle_mask = np.zeros_like(mask)
    circles: list[Circle] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if area <= 0 or perimeter <= 0:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if min(width, height) < min_size or min(width, height) / max(
            width, height
        ) < 0.8:
            continue
        circularity = 4 * math.pi * area / perimeter**2
        if circularity <= 0.55:
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        local_mask = mask[y : y + height, x : x + width]
        stroke = _stroke_width(local_mask)
        circles.append(
            Circle(
                center=Point(x=float(cx), y=float(cy)),
                radius=max(1.0, float(radius) - stroke / 2),
            )
        )
        cv2.circle(
            circle_mask,
            (int(round(cx)), int(round(cy))),
            int(round(radius)),
            255,
            max(3, int(math.ceil(stroke * 2.8))),
        )
    return circles, circle_mask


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
    angle = math.degrees(math.atan2(abs(dy), abs(dx)))  # 0..90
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
    # Very short fragments have unreliable angles; rely on offset for those.
    if short.length > 3 * offset_tol and cos_between < math.cos(math.radians(8)):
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
            # A single straight stroke: use the whole blob.
            segments.append(
                _segment(
                    origin + axis * along.min(), origin + axis * along.max()
                )
            )
            continue
        # Joined strokes (L, T, X ...): fall back to a Hough transform.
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
            _merge_segments(raw, 2.0 * stroke, max(25.0, 8.0 * stroke))
        )
    return [s for s in segments if s.length >= min_length]


def _classify_hole(
    contour: np.ndarray, stroke: float, config: DetectorConfig
) -> Rectangle | Circle | np.ndarray | None:
    """Classify the inner boundary of a closed stroke.

    Returns a Rectangle, a Circle, an array of polygon vertices, or None when
    the region is too irregular to interpret.
    """
    hull = cv2.convexHull(contour)
    area = cv2.contourArea(hull)
    perimeter = cv2.arcLength(hull, True)
    if area <= 0 or perimeter <= 0:
        return None
    solidity = cv2.contourArea(contour) / area
    approx = cv2.approxPolyDP(hull, 0.03 * perimeter, True)
    (cx, cy), (w, h), angle = cv2.minAreaRect(hull)

    if len(approx) == 4 and solidity > 0.9 and area / (w * h) > 0.85:
        w, h, angle = _snap_rect_angle(w, h, angle, config.snap_angle_deg)
        # The hole is the inner edge; grow to the stroke centreline.
        return Rectangle(
            center=Point(x=cx, y=cy),
            width=w + stroke,
            height=h + stroke,
            angle=angle,
        )

    circularity = 4 * math.pi * area / perimeter**2
    (_, _), enclosing = cv2.minEnclosingCircle(hull)
    fill = area / (math.pi * enclosing**2)
    if solidity > 0.9 and circularity > 0.82 and fill > 0.75:
        moments = cv2.moments(hull)
        return Circle(
            center=Point(
                x=moments["m10"] / moments["m00"],
                y=moments["m01"] / moments["m00"],
            ),
            radius=math.sqrt(area / math.pi) + stroke / 2,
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
    config = config or DetectorConfig()
    if image is None or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("Expected a non-empty uint8 image.")

    scale = config.max_side / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    height, width = image.shape[:2]
    min_size = config.min_size_ratio * math.hypot(width, height)
    line_min_length = min_size * 1.1

    binary = preprocess(image, config)
    circles, circle_mask = _detect_circles(binary, min_size)
    binary = cv2.bitwise_and(binary, cv2.bitwise_not(circle_mask))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)

    rectangles: list[Rectangle] = []
    lines: list[LineSegment] = []

    for label in range(1, count):
        x, y, w, h = stats[label, :4]
        if math.hypot(w, h) < min_size:
            continue  # speckle noise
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
            if info[3] < 0:  # outer boundary, not a hole
                continue
            _, _, hole_w, hole_h = cv2.boundingRect(contour)
            if min(hole_w, hole_h) < min_size / 2:
                continue
            shape = _classify_hole(contour, stroke, config)
            if shape is None:
                continue
            # Erase this shape's stroke so it is not detected again as lines.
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
            else:
                vertices = shape + offset
                lines.extend(
                    _segment(p, q)
                    for p, q in zip(vertices, np.roll(vertices, -1, axis=0))
                )

        for line in _detect_lines(residual, stroke, line_min_length):
            lines.append(
                _segment(
                    np.array([line.start.x, line.start.y]) + offset,
                    np.array([line.end.x, line.end.y]) + offset,
                )
            )

    lines = _merge_segments(lines, 6.0, 45.0)
    return TechnicalDrawing(
        image_width=width,
        image_height=height,
        lines=tuple(snap_line(s, config.snap_angle_deg) for s in lines),
        rectangles=tuple(rectangles),
        circles=tuple(circles),
    )


def detect_file(
    path: str | Path, config: DetectorConfig | None = None
) -> TechnicalDrawing:
    """Load an image file and run :func:`detect` on it."""
    return detect(load_image(path), config)
