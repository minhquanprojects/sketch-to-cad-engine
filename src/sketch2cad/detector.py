"""Extract raw mechanical plate geometry from a sketch image."""

import math
from pathlib import Path

import cv2
import numpy as np


def _default_model_path() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "best.onnx"


def _circle_boxes(
    image: np.ndarray, model_path: Path
) -> list[tuple[float, float, float]]:
    net = cv2.dnn.readNetFromONNX(str(model_path))
    blob = cv2.dnn.blobFromImage(
        image, 1 / 255.0, (640, 640), swapRB=True, crop=False
    )
    net.setInput(blob)
    output = np.asarray(net.forward())
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] < 5:
        raise ValueError(f"Unexpected YOLO ONNX output shape: {output.shape}")

    predictions = output[0].T
    boxes: list[list[int]] = []
    confidences: list[float] = []
    coordinates: list[tuple[float, float, float, float]] = []
    scale_x = image.shape[1] / 640.0
    scale_y = image.shape[0] / 640.0
    for prediction in predictions:
        scores = prediction[4:]
        class_id = int(np.argmax(scores))
        confidence = float(scores[class_id])
        if class_id != 0 or confidence < 0.25:
            continue
        center_x, center_y, box_width, box_height = prediction[:4]
        x = float(center_x) * scale_x
        y = float(center_y) * scale_y
        width = float(box_width) * scale_x
        height = float(box_height) * scale_y
        boxes.append(
            [
                int(round(x - width / 2)),
                int(round(y - height / 2)),
                max(1, int(round(width))),
                max(1, int(round(height))),
            ]
        )
        confidences.append(confidence)
        coordinates.append((x, y, width, height))

    selected = cv2.dnn.NMSBoxes(boxes, confidences, 0.25, 0.40)
    indices = (
        np.asarray(selected).reshape(-1).astype(int).tolist()
        if selected is not None
        else []
    )
    return [
        (
            float(coordinates[index][0]),
            float(coordinates[index][1]),
            float(min(coordinates[index][2:]) / 2),
        )
        for index in indices
    ]


def _ring_coverage(
    mask: np.ndarray, center: tuple[float, float], radius: float, width: float
) -> float:
    return _ring_quality(mask, center, radius, width)[0]


def _ring_quality(
    mask: np.ndarray, center: tuple[float, float], radius: float, width: float
) -> tuple[float, int]:
    tolerance = max(2, int(round(max(2.0, width))))
    kernel_size = tolerance * 2 + 1
    expanded = cv2.dilate(
        mask, np.ones((kernel_size, kernel_size), dtype=np.uint8)
    )
    angles = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    xs = np.rint(center[0] + radius * np.cos(angles)).astype(int)
    ys = np.rint(center[1] + radius * np.sin(angles)).astype(int)
    valid = (
        (xs >= 0)
        & (xs < mask.shape[1])
        & (ys >= 0)
        & (ys < mask.shape[0])
    )
    if not np.any(valid):
        return 0.0, 36
    occupied_samples = expanded[ys[valid], xs[valid]] > 0
    coverage = float(np.mean(occupied_samples))
    bins = np.minimum(
        (angles[valid] * (36 / (2 * math.pi))).astype(int), 35
    )
    occupied_bins = np.zeros(36, dtype=bool)
    occupied_bins[bins[occupied_samples]] = True
    gaps = 0
    longest_gap = 0
    for occupied in np.tile(occupied_bins, 2):
        gaps = 0 if occupied else gaps + 1
        longest_gap = max(longest_gap, gaps)
    return coverage, min(longest_gap, 36)


def _refine_circle(
    mask: np.ndarray,
    center: tuple[float, float],
    predicted_radius: float,
    stroke_width: float,
) -> tuple[float, float, float] | None:
    if predicted_radius <= 1:
        return None
    radii = np.linspace(
        max(2.0, predicted_radius * 0.72),
        predicted_radius * 1.28,
        max(48, int(predicted_radius * 1.6)),
    )
    scores = [
        _ring_coverage(mask, center, float(radius), stroke_width * 0.5)
        for radius in radii
    ]
    best_score = max(scores)
    if best_score < 0.55:
        return None
    supported_radii = radii[np.asarray(scores) >= best_score - 0.02]
    return center[0], center[1], float(np.median(supported_radii))


def _hough_circles(
    mask: np.ndarray, stroke_width: float
) -> list[tuple[float, float, float]]:
    minimum_radius = max(12, int(round(min(mask.shape) * 0.025)))
    circles = cv2.HoughCircles(
        mask,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(18, int(round(minimum_radius * 0.65))),
        param1=100,
        param2=24,
        minRadius=minimum_radius,
        maxRadius=max(minimum_radius, min(mask.shape) // 2),
    )
    if circles is None:
        return []

    candidates: list[tuple[float, float, float]] = []
    for center_x, center_y, radius in circles[0]:
        coverage, longest_gap = _ring_quality(
            mask,
            (float(center_x), float(center_y)),
            float(radius),
            stroke_width,
        )
        if coverage < 0.72 or longest_gap > 8:
            continue
        candidate = (float(center_x), float(center_y), float(radius))
        if any(
            math.hypot(candidate[0] - known[0], candidate[1] - known[1])
            < max(8.0, min(candidate[2], known[2]) * 0.2)
            and abs(candidate[2] - known[2]) < max(8.0, known[2] * 0.15)
            for known in candidates
        ):
            continue
        candidates.append(candidate)
    accepted: list[tuple[float, float, float]] = []
    for candidate in sorted(
        candidates, key=lambda item: item[2], reverse=True
    ):
        contained = any(
            math.hypot(candidate[0] - known[0], candidate[1] - known[1])
            + candidate[2]
            <= known[2] + max(3.0, stroke_width)
            for known in accepted
        )
        if not contained:
            accepted.append(candidate)
    return accepted


def _find_outline_polygon(
    mask: np.ndarray,
) -> tuple[list[tuple[float, float]] | None, np.ndarray | None]:
    contours, _ = cv2.findContours(
        mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    minimum_area = mask.shape[0] * mask.shape[1] * 0.01
    candidates = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= minimum_area
    ]
    if not candidates:
        return None, None
    contour = max(candidates, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None, None

    approximations: list[np.ndarray] = []
    for factor in np.linspace(0.005, 0.03, 11):
        approximation = cv2.approxPolyDP(
            contour, float(factor * perimeter), True
        )
        approximations.append(approximation)
    counts = [len(approximation) for approximation in approximations]
    stable_count = max(
        set(counts), key=lambda count: (counts.count(count), count)
    )
    stable = [
        approximation
        for approximation in approximations
        if len(approximation) == stable_count
    ]
    approximation = stable[-1]
    if stable_count < 3 or stable_count > 12:
        return None, None
    vertices = [
        (float(point[0]), float(point[1]))
        for point in approximation.reshape(-1, 2)
    ]
    return vertices, contour


def _is_inside_polygon(
    circle: tuple[float, float, float], contour: np.ndarray | None
) -> bool:
    if contour is None:
        return False
    distance = cv2.pointPolygonTest(
        contour, (float(circle[0]), float(circle[1])), True
    )
    return distance > circle[2]


def _merge_segments(
    segments: list[tuple[float, float, float, float]],
) -> list[tuple[float, float, float, float]]:
    merged = [
        segment
        for segment in segments
        if math.dist(segment[:2], segment[2:]) > 1
    ]
    changed = True
    while changed:
        changed = False
        for first_index in range(len(merged)):
            if changed:
                break
            for second_index in range(first_index + 1, len(merged)):
                first = np.asarray(
                    merged[first_index], dtype=float
                ).reshape(2, 2)
                second = np.asarray(
                    merged[second_index], dtype=float
                ).reshape(2, 2)
                first_vector = first[1] - first[0]
                second_vector = second[1] - second[0]
                first_length = float(np.linalg.norm(first_vector))
                second_length = float(np.linalg.norm(second_vector))
                first_axis = first_vector / first_length
                second_axis = second_vector / second_length
                cross_product = (
                    first_axis[0] * second_axis[1]
                    - first_axis[1] * second_axis[0]
                )
                if abs(float(cross_product)) >= math.sin(math.radians(5)):
                    continue
                if float(np.dot(first_axis, second_axis)) < 0:
                    second_axis = -second_axis
                    second = second[::-1]
                axis = first_axis + second_axis
                axis_length = float(np.linalg.norm(axis))
                if axis_length == 0:
                    continue
                axis /= axis_length
                normal = np.array([-axis[1], axis[0]])
                first_midpoint = np.mean(first, axis=0)
                second_midpoint = np.mean(second, axis=0)
                perpendicular_distance = abs(
                    float((second_midpoint - first_midpoint) @ normal)
                )
                if perpendicular_distance >= 8:
                    continue
                first_interval = sorted(
                    float(point @ axis) for point in first
                )
                second_interval = sorted(
                    float(point @ axis) for point in second
                )
                gap = max(
                    0.0,
                    max(first_interval[0], second_interval[0])
                    - min(first_interval[1], second_interval[1]),
                )
                if gap >= 25:
                    continue
                first_weight = first_length
                second_weight = second_length
                offset = (
                    float(first_midpoint @ normal) * first_weight
                    + float(second_midpoint @ normal) * second_weight
                ) / (first_weight + second_weight)
                projections = first_interval + second_interval
                start = axis * min(projections) + normal * offset
                end = axis * max(projections) + normal * offset
                merged[first_index] = (
                    float(start[0]),
                    float(start[1]),
                    float(end[0]),
                    float(end[1]),
                )
                merged.pop(second_index)
                changed = True
                break
    return merged


def _extract_centerlines(
    mask: np.ndarray, stroke_width: float
) -> list[dict[str, tuple[float, float]]]:
    minimum_length = max(20, int(round(min(mask.shape) * 0.12)))
    lines = cv2.HoughLinesP(
        mask,
        1,
        np.pi / 360,
        threshold=max(12, int(round(minimum_length * 0.4))),
        minLineLength=minimum_length,
        maxLineGap=25,
    )
    if lines is None:
        return []
    segments = _merge_segments(
        [tuple(map(float, line)) for line in lines.reshape(-1, 4)]
    )
    return [
        {"start": (x1, y1), "end": (x2, y2)}
        for x1, y1, x2, y2 in segments
        if math.hypot(x2 - x1, y2 - y1) >= minimum_length
    ]


def detect_raw_geometry(
    image: np.ndarray,
    binary_mask: np.ndarray,
    stroke_width: float,
    model_path: str | Path | None = None,
) -> dict:
    """Detect circles, a plate outline, and candidate centerlines."""
    if image.size == 0 or binary_mask.size == 0:
        raise ValueError("Image and binary mask must be non-empty")
    if image.shape[:2] != binary_mask.shape[:2]:
        raise ValueError("Image and binary mask dimensions must match")
    if binary_mask.ndim != 2:
        raise ValueError("Binary mask must be a single-channel image")

    selected_path = (
        Path(model_path) if model_path is not None else _default_model_path()
    )
    if selected_path.is_file():
        proposals = _circle_boxes(image, selected_path)
        circles = [
            refined
            for proposal in proposals
            if (
                refined := _refine_circle(
                    binary_mask,
                    (proposal[0], proposal[1]),
                    proposal[2],
                    stroke_width,
                )
            )
            is not None
        ]
    else:
        circles = _hough_circles(binary_mask, stroke_width)

    residual_mask = binary_mask.copy()
    for center_x, center_y, radius in circles:
        erase_width = max(12, int(0.08 * radius))
        cv2.circle(
            residual_mask,
            (int(round(center_x)), int(round(center_y))),
            int(round(radius)),
            0,
            erase_width,
        )

    outline_vertices, outline_contour = _find_outline_polygon(residual_mask)
    drawing_points = cv2.findNonZero(binary_mask)
    if drawing_points is None:
        drawing_bounds = (0, 0, 0, 0)
    else:
        x, y, width, height = cv2.boundingRect(drawing_points)
        drawing_bounds = (x, y, width, height)

    outline_circle: dict[str, object] | None = None
    hole_circles: list[tuple[float, float, float]] = []
    for circle in sorted(circles, key=lambda item: item[2], reverse=True):
        diameter = circle[2] * 2
        large_enough = (
            diameter > 0.55 * drawing_bounds[2]
            and diameter > 0.55 * drawing_bounds[3]
        )
        inside_polygon = _is_inside_polygon(
            circle, outline_contour
        )
        if outline_circle is None and large_enough and not inside_polygon:
            outline_circle = {
                "center": (circle[0], circle[1]),
                "radius": circle[2],
            }
        else:
            hole_circles.append(circle)

    if outline_circle is not None:
        outline_vertices = None
    elif outline_vertices is None:
        outline_vertices, outline_contour = _find_outline_polygon(binary_mask)
    if outline_circle is None and outline_vertices is not None:
        points = np.asarray(outline_vertices, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            residual_mask,
            [points],
            True,
            0,
            max(12, int(round(4 * stroke_width))),
        )

    holes = [
        {
            "id": f"hole_{index}",
            "center": (circle[0], circle[1]),
            "radius": circle[2],
        }
        for index, circle in enumerate(
            sorted(hole_circles, key=lambda item: (item[1], item[0])), 1
        )
    ]
    return {
        "outline_circle": outline_circle,
        "outline_vertices": outline_vertices,
        "holes": holes,
        "centerlines": _extract_centerlines(residual_mask, stroke_width),
        "residual_mask": residual_mask,
    }
