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
_CIRCLE_DUPLICATE_DISTANCE_RATIO = 0.2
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
    background = cv2.GaussianBlur(gray, (51, 51), 0)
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


def _contour_kind(contour: np.ndarray) -> str | None:
    """Classify a contour using roundness, extent, and corner geometry."""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    _, _, width, height = cv2.boundingRect(contour)
    if area <= 0 or perimeter <= 0 or width <= 0 or height <= 0:
        return None

    extent = area / (width * height)
    aspect = width / height
    circularity = 4 * math.pi * area / perimeter**2
    approximation = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
    is_orthogonal_quad = False
    if len(approximation) == 4:
        vertices = approximation.reshape(-1, 2).astype(float)
        edges = np.roll(vertices, -1, axis=0) - vertices
        edge_lengths = np.linalg.norm(edges, axis=1)
        if np.all(edge_lengths > 0):
            cosines = np.sum(edges * np.roll(edges, -1, axis=0), axis=1)
            cosines /= edge_lengths * np.roll(edge_lengths, -1)
            is_orthogonal_quad = bool(
                np.all(np.abs(cosines) <= math.sin(math.radians(15)))
            )
    if is_orthogonal_quad:
        return "rectangle"
    if circularity >= 0.72 or (
        0.70 <= extent <= 0.84 and 0.85 <= aspect <= 1.18
    ):
        return "circle"
    return None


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
        if min(width, height) < min_size or _contour_kind(contour) != "circle":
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
        if (
            min(width, height) < min_diameter
            or _contour_kind(contour) != "circle"
        ):
            continue
        (center_x, center_y), outer_radius = cv2.minEnclosingCircle(contour)
        local_mask = mask[y : y + height, x : x + width]
        stroke = _stroke_width(local_mask)
        circle = Circle(
            center=Point(x=float(center_x), y=float(center_y)),
            radius=max(1.0, float(outer_radius) - stroke / 2),
        )
        perimeter_mask = np.zeros_like(mask)
        cv2.circle(
            perimeter_mask,
            (int(round(center_x)), int(round(center_y))),
            int(round(outer_radius)),
            255,
            max(5, int(math.ceil(stroke * 2.8))),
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
    (cx, cy), (w, h), angle = cv2.minAreaRect(hull)
    kind = _contour_kind(hull)

    if kind == "rectangle" and solidity > 0.9:
        w, h, angle = _snap_rect_angle(w, h, angle, config.snap_angle_deg)
        return Rectangle(
            center=Point(x=cx, y=cy),
            width=w + stroke,
            height=h + stroke,
            angle=angle,
        )

    if kind == "circle" and solidity > 0.9:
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
    image = _enhance_image(image)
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
    config: DetectorConfig,
) -> Circle | Rectangle | None:
    """Verify and measure the largest contour inside a model box."""
    cropped = _roi(mask, box)
    if cropped is None:
        return None
    region, left, top = cropped
    contours, _ = cv2.findContours(
        region.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    kind = _contour_kind(contour)
    stroke = _stroke_width(region)
    if kind == "circle":
        (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
        return Circle(
            center=Point(x=left + float(center_x), y=top + float(center_y)),
            radius=max(1.0, float(radius) - stroke / 2),
        )
    if kind != "rectangle":
        return None
    (center_x, center_y), (width, height), angle = cv2.minAreaRect(contour)
    width, height, angle = _snap_rect_angle(
        width, height, angle, config.snap_angle_deg
    )
    width -= stroke
    height -= stroke
    if width <= 0 or height <= 0:
        return None
    return Rectangle(
        center=Point(x=left + float(center_x), y=top + float(center_y)),
        width=float(width),
        height=float(height),
        angle=float(angle),
    )


def _refine_line(
    mask: np.ndarray,
    box: tuple[float, float, float, float],
    circles: list[Circle],
    min_length: float,
) -> LineSegment | None:
    """Fit the dominant straight stroke inside a model box."""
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
        cv2.circle(region, center, int(round(circle.radius)), 0, 5)
    contours, _ = cv2.findContours(
        region.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    points = contour.reshape(-1, 2).astype(np.float32)
    if len(points) < 2:
        return None
    vx, vy, x0, y0 = cv2.fitLine(
        points, cv2.DIST_L2, 0, 0.01, 0.01
    ).ravel()
    axis = np.array([vx, vy])
    origin = np.array([x0, y0])
    projections = (points - origin) @ axis
    start = origin + axis * projections.min()
    end = origin + axis * projections.max()
    if np.linalg.norm(end - start) < min_length:
        return None
    return _segment(
        start + np.array([left, top]), end + np.array([left, top])
    )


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
    tolerance = max(8.0, 0.05 * min(first.radius, second.radius))
    return (
        math.hypot(
            first.center.x - second.center.x,
            first.center.y - second.center.y,
        )
        <= tolerance
        and abs(first.radius - second.radius) <= tolerance
    )


def _detect_hybrid(
    image: np.ndarray, config: DetectorConfig, net: cv2.dnn_Net
) -> TechnicalDrawing:
    """Detect model-proposed shapes and refine them with OpenCV."""
    if image is None or image.size == 0 or image.dtype != np.uint8:
        raise ValueError("Expected a non-empty uint8 image.")

    scale = config.max_side / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    image = _enhance_image(image)
    height, width = image.shape[:2]
    mask = preprocess(image, config)
    scale_x = width / 640
    scale_y = height / 640
    rectangles: list[Rectangle] = []
    circles: list[Circle] = []
    lines: list[LineSegment] = []

    detections = _predict_boxes(image, net)
    for class_id, x, y, box_width, box_height in detections:
        box = (
            x * scale_x,
            y * scale_y,
            box_width * scale_x,
            box_height * scale_y,
        )
        if class_id in (0, 1):
            shape = _refine_shape(mask, box, config)
            if isinstance(shape, Circle):
                if not any(_same_circle(shape, known) for known in circles):
                    circles.append(shape)
            elif isinstance(shape, Rectangle):
                rectangles.append(shape)
        else:
            line = _refine_line(mask, box, circles, 0.05 * width)
            if line is not None:
                lines.append(line)

    large_circle = _detect_large_circle(mask)
    if large_circle is not None:
        circle, perimeter_mask = large_circle
        if not any(_same_circle(circle, known) for known in circles):
            circles.append(circle)
        residual = cv2.bitwise_and(mask, cv2.bitwise_not(perimeter_mask))
        lines.extend(
            _detect_lines(
                residual, _stroke_width(residual), 0.05 * width
            )
        )

    lines = [
        line
        for line in _merge_segments(lines, 6.0, 45.0)
        if not any(_is_rectangle_edge(line, rectangle) for rectangle in rectangles)
    ]
    lines = _snap_line_vertices(
        [snap_line(line, config.snap_angle_deg) for line in lines]
    )
    return TechnicalDrawing(
        image_width=width,
        image_height=height,
        lines=tuple(lines),
        rectangles=tuple(rectangles),
        circles=tuple(circles),
    )


def detect_file(
    path: str | Path,
    config: DetectorConfig | None = None,
    model_path: str | Path | None = None,
) -> TechnicalDrawing:
    """Load an image and use the ONNX detector when its model is available."""
    image = load_image(path)
    module_dir = Path(__file__).resolve().parent
    model_candidates = (
        module_dir / "models" / "best.onnx",
        module_dir.parent / "models" / "best.onnx",
        module_dir.parent.parent / "models" / "best.onnx",
    )
    selected_model = Path(model_path) if model_path is not None else next(
        (candidate for candidate in model_candidates if candidate.is_file()),
        model_candidates[-1],
    )
    if not selected_model.is_file():
        return detect(image, config)
    net = cv2.dnn.readNetFromONNX(str(selected_model))
    return _detect_hybrid(image, config or DetectorConfig(), net)
