"""Image preprocessing for clean mechanical sketch strokes."""

import cv2
import numpy as np


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError("Image must be grayscale, BGR, or BGRA")


def extract_clean_strokes(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Enhance paper and return a binary stroke mask and estimated width."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Image must be a non-empty NumPy array")

    bgr = _to_bgr(image)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    enhanced = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(lightness)
    enhanced_lab = cv2.merge((enhanced, channel_a, channel_b))
    enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    enhanced_gray = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)

    preliminary_block_size = min(51, min(enhanced_gray.shape))
    if preliminary_block_size % 2 == 0:
        preliminary_block_size -= 1
    preliminary_block_size = max(3, preliminary_block_size)
    preliminary = cv2.adaptiveThreshold(
        enhanced_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        preliminary_block_size,
        5,
    )
    distances = cv2.distanceTransform(preliminary, cv2.DIST_L2, 5)
    positive_distances = distances[distances > 0]
    stroke_width = (
        float(2.0 * np.median(positive_distances))
        if positive_distances.size
        else 1.0
    )

    minimum_dimension = min(enhanced_gray.shape)
    block_size = max(15, int(round(stroke_width * 8)))
    if block_size % 2 == 0:
        block_size += 1
    maximum_block_size = (
        minimum_dimension if minimum_dimension % 2 else minimum_dimension - 1
    )
    block_size = min(block_size, max(3, maximum_block_size))
    binary_mask = cv2.adaptiveThreshold(
        enhanced_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        5,
    )
    return binary_mask, stroke_width
