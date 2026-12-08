"""High-level image-to-SketchIR processing pipeline."""

from pathlib import Path

import cv2
import numpy as np
from matplotlib.figure import Figure

from .contracts import SketchIR, validate_input
from .detector import detect_raw_geometry
from .preprocess import extract_clean_strokes
from .renderer import render_sketch_ir
from .solver import solve_sketch_ir

_VALIDATION_MESSAGES = {
    "INPUT_IMAGE_EMPTY": "Tệp ảnh không có dữ liệu.",
    "INPUT_IMAGE_INVALID": "Định dạng ảnh không được hỗ trợ.",
    "INPUT_IMAGE_TOO_SMALL": "Ảnh quá nhỏ; cần tối thiểu 100 × 100 pixel.",
    "INPUT_CONTRAST_TOO_LOW": "Ảnh có độ tương phản quá thấp.",
    "MULTIPLE_PARTS_DETECTED": "Ảnh cần chỉ chứa một chi tiết cơ khí.",
}


def _read_image(image_path_or_array: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(image_path_or_array, np.ndarray):
        return image_path_or_array
    image_path = Path(image_path_or_array)
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError(f"Không thể đọc ảnh: {image_path}")
    return image


def run_sketch_pipeline(
    image_path_or_array: str | Path | np.ndarray,
    model_path: str | Path | None = None,
) -> tuple[SketchIR, Figure]:
    """Validate, solve, and render one sketch image."""
    image = _read_image(image_path_or_array)
    is_valid, errors = validate_input(image)
    if not is_valid:
        details = "; ".join(
            _VALIDATION_MESSAGES.get(error, error) for error in errors
        )
        raise ValueError(f"Ảnh đầu vào không hợp lệ: {details}")

    binary_mask, stroke_width = extract_clean_strokes(image)
    if image.ndim == 2:
        detector_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        detector_image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        detector_image = image
    raw_geometry = detect_raw_geometry(
        detector_image,
        binary_mask,
        stroke_width,
        model_path=model_path,
    )
    sketch_ir = solve_sketch_ir(raw_geometry, stroke_width)
    figure = render_sketch_ir(sketch_ir)
    return sketch_ir, figure
