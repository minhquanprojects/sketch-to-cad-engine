"""Extract raw mechanical plate geometry from a sketch image."""

import math
from collections import Counter
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np


class CircleData(TypedDict):
    center: tuple[float, float]
    radius: float


class HoleData(TypedDict):
    id: str
    center: tuple[float, float]
    radius: float


class RawLineData(TypedDict):
    start: tuple[float, float]
    end: tuple[float, float]


class RawGeometry(TypedDict):
    outline_circle: CircleData | None
    outline_vertices: list[tuple[float, float]] | None
    holes: list[HoleData]
    centerlines: list[RawLineData]
    residual_mask: np.ndarray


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


def _approximate_polygon(
    contour: np.ndarray,
) -> tuple[list[tuple[float, float]] | None, int | None]:
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None, None

    epsilons = np.arange(0.01, 0.0401, 0.005) * perimeter
    approximations = [
        cv2.approxPolyDP(contour, float(epsilon), True)
        for epsilon in epsilons
    ]
    counts = [len(approximation) for approximation in approximations]
    valid_counts = [count for count in counts if 3 <= count <= 8]
    if not valid_counts:
        return None, None
    stable_count, frequency = Counter(valid_counts).most_common(1)[0]
    if frequency < 3:
        return None, None
    candidates = [
        approximation
        for approximation in approximations
        if len(approximation) == stable_count
    ]
    approximation = candidates[len(candidates) // 2]
    vertices = [
        (float(point[0]), float(point[1]))
        for point in approximation.reshape(-1, 2)
    ]
    return vertices, stable_count


def _is_inside_polygon(
    circle: tuple[float, float, float], contour: np.ndarray | None
) -> bool:
    if contour is None:
        return False
    distance = cv2.pointPolygonTest(
        contour, (float(circle[0]), float(circle[1])), True
    )
    return distance > circle[2]


def _fit_circle(contour: np.ndarray) -> tuple[float, float, float]:
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        center_x, center_y = cv2.minEnclosingCircle(contour)[0]
    else:
        center_x = moments["m10"] / moments["m00"]
        center_y = moments["m01"] / moments["m00"]
    points = contour.reshape(-1, 2).astype(float)
    distances = np.hypot(points[:, 0] - center_x, points[:, 1] - center_y)
    return float(center_x), float(center_y), float(np.mean(distances))


def _inside_outline(
    circle: tuple[float, float, float],
    outline_circle: CircleData | None,
    outline_contour: np.ndarray | None,
) -> bool:
    center_x, center_y, radius = circle
    if outline_circle is not None:
        outline_center = outline_circle["center"]
        outline_radius = float(outline_circle["radius"])
        return (
            math.hypot(
                center_x - float(outline_center[0]),
                center_y - float(outline_center[1]),
            )
            + radius
            < outline_radius
        )
    return _is_inside_polygon(circle, outline_contour)


def _deduplicate_circles(
    circles: list[tuple[float, float, float]],
) -> list[tuple[float, float, float]]:
    unique: list[tuple[float, float, float]] = []
    for circle in sorted(circles, key=lambda item: item[2], reverse=True):
        duplicate = any(
            math.hypot(circle[0] - known[0], circle[1] - known[1])
            < max(8.0, min(circle[2], known[2]) * 0.2)
            and abs(circle[2] - known[2]) < max(8.0, known[2] * 0.15)
            for known in unique
        )
        if not duplicate:
            unique.append(circle)
    return unique


def _contour_circle_candidates(
    mask: np.ndarray,
    minimum_area: float,
) -> list[tuple[float, float, float]]:
    contours, _ = cv2.findContours(
        mask.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates: list[tuple[float, float, float]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if area < minimum_area or perimeter <= 0:
            continue
        circularity = 4 * math.pi * area / (perimeter * perimeter)
        if circularity < 0.75:
            continue
        candidates.append(_fit_circle(contour))
    return candidates


def _erase_circle_band(
    mask: np.ndarray,
    circle: tuple[float, float, float],
    band: int,
) -> None:
    center_x, center_y, radius = circle
    cv2.circle(
        mask,
        (int(round(center_x)), int(round(center_y))),
        int(round(radius)),
        0,
        max(1, 2 * band),
    )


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
                    second = second[::-1]
                    second_axis = -second_axis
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
                if perpendicular_distance >= 10:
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
                if gap >= 35:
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
    mask: np.ndarray,
) -> list[dict[str, tuple[float, float]]]:
    height, width = mask.shape
    minimum_length = max(25, int(0.08 * min(height, width)))
    lines = cv2.HoughLinesP(
        mask,
        1,
        np.pi / 180,
        threshold=30,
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
) -> RawGeometry:
    """Detect circles, a plate outline, and candidate centerlines."""
    if image.size == 0 or binary_mask.size == 0:
        raise ValueError("Image and binary mask must be non-empty")
    if image.shape[:2] != binary_mask.shape[:2]:
        raise ValueError("Image and binary mask dimensions must match")
    if binary_mask.ndim != 2:
        raise ValueError("Binary mask must be a single-channel image")

    kernel_size = max(5, int(round(stroke_width * 2.5)) | 1)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    closed_mask = cv2.morphologyEx(
        binary_mask, cv2.MORPH_CLOSE, kernel
    )
    outer_contours, _ = cv2.findContours(
        closed_mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not outer_contours:
        return {
            "outline_circle": None,
            "outline_vertices": None,
            "holes": [],
            "centerlines": [],
            "residual_mask": closed_mask.copy(),
        }

    outer_contour = max(outer_contours, key=cv2.contourArea)
    outline_area = float(cv2.contourArea(outer_contour))
    outline_perimeter = float(cv2.arcLength(outer_contour, True))
    if outline_area <= 0 or outline_perimeter <= 0:
        raise ValueError("The outer contour has no measurable area")
    circularity = (
        4 * math.pi * outline_area / (outline_perimeter * outline_perimeter)
    )
    outline_vertices, stable_vertex_count = _approximate_polygon(outer_contour)
    is_polygon = stable_vertex_count == 4 and circularity >= 0.78
    is_circle = circularity >= 0.78 and not is_polygon

    outline_circle: CircleData | None = None
    if is_circle:
        center_x, center_y, radius = _fit_circle(outer_contour)
        outline_circle = {
            "center": (center_x, center_y),
            "radius": radius,
        }
        outline_vertices = None
    elif outline_vertices is None:
        raise ValueError("The outer polygon could not be approximated")

    selected_path = (
        Path(model_path) if model_path is not None else _default_model_path()
    )
    model_available = selected_path.is_file()
    proposals = _circle_boxes(image, selected_path) if model_available else []
    if outline_circle is not None:
        if model_available:
            outline_radius = float(outline_circle["radius"])
            hole_candidates = [
                proposal
                for proposal in proposals
                if proposal[2] < 0.45 * outline_radius
                and _inside_outline(proposal, outline_circle, None)
            ]
        else:
            hole_candidates = []
    elif model_available:
        hole_candidates = [
            proposal
            for proposal in proposals
            if _inside_outline(proposal, None, outer_contour)
        ]
    else:
        hole_candidates = _contour_circle_candidates(
            closed_mask, 0.005 * outline_area
        )
        hole_candidates.extend(_hough_circles(closed_mask, stroke_width))

    refined_holes: list[tuple[float, float, float]] = []
    for candidate in _deduplicate_circles(hole_candidates):
        if not _inside_outline(candidate, outline_circle, outer_contour):
            continue
        refined = _refine_circle(
            closed_mask,
            (candidate[0], candidate[1]),
            candidate[2],
            stroke_width,
        )
        if (
            refined is not None
            and _inside_outline(refined, outline_circle, outer_contour)
        ):
            refined_holes.append(refined)
    refined_holes = _deduplicate_circles(refined_holes)
    refined_holes.sort(key=lambda item: (item[1], item[0]))
    holes: list[HoleData] = [
        {
            "id": f"hole_{index}",
            "center": (circle[0], circle[1]),
            "radius": circle[2],
        }
        for index, circle in enumerate(refined_holes, 1)
    ]

    clean_line_mask = binary_mask.copy()
    if outline_circle is not None:
        outline_data = (
            float(outline_circle["center"][0]),
            float(outline_circle["center"][1]),
            float(outline_circle["radius"]),
        )
        _erase_circle_band(
            clean_line_mask,
            outline_data,
            max(16, int(0.09 * outline_data[2])),
        )
    for circle in refined_holes:
        _erase_circle_band(
            clean_line_mask,
            circle,
            max(12, int(0.09 * circle[2])),
        )
    if outline_vertices is not None:
        vertices = np.asarray(outline_vertices, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            clean_line_mask,
            [vertices],
            True,
            0,
            max(10, int(stroke_width * 3.0)),
        )

    return {
        "outline_circle": outline_circle,
        "outline_vertices": outline_vertices,
        "holes": holes,
        "centerlines": _extract_centerlines(clean_line_mask),
        "residual_mask": clean_line_mask,
    }
