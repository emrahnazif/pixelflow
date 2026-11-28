import cv2
import numpy as np
from typing import Optional, Tuple

__all__ = [
    # Geometric operations
    'resize',
    'rotate',
    'flip_horizontal',
    'flip_vertical',
    'crop',

    # Enhancement operations
    'clahe',
    'to_grayscale',
    'auto_contrast',
    'gamma_correction',
]


# ============================================================================
# Shared geometry
# ============================================================================

def _rotation_matrix(
    h: int, w: int, angle: float, center: Optional[Tuple[float, float]] = None
) -> Tuple[np.ndarray, int, int]:
    if center is None:
        center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(tuple(center), angle, 1.0)
    cos = np.abs(matrix[0, 0])
    sin = np.abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    matrix[0, 2] += (new_w / 2) - center[0]
    matrix[1, 2] += (new_h / 2) - center[1]
    return matrix, new_w, new_h


def _clip_box(bbox, h: int, w: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    return (
        int(max(0, min(x1, w))),
        int(max(0, min(y1, h))),
        int(max(0, min(x2, w))),
        int(max(0, min(y2, h))),
    )


def _apply_affine(matrix: np.ndarray, points) -> list:
    coords = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.transform(coords, matrix).reshape(-1, 2).tolist()


# ============================================================================
# Geometric Operations
# ============================================================================

def resize(
    image: np.ndarray,
    *,
    width: Optional[int] = None,
    height: Optional[int] = None
) -> np.ndarray:
    """Scale `image` preserving aspect ratio; requires exactly one of keyword-only `width` or `height`.

    Uses `INTER_AREA` when shrinking and `INTER_LINEAR` when growing; returns `image`
    uncopied when it already matches the requested size.
    """
    if (width is None) == (height is None):
        raise ValueError(
            "resize() takes exactly one of width= or height=; "
            f"got width={width!r}, height={height!r}"
        )

    have_height, have_width = image.shape[:2]

    if width is None:
        if height < 1:
            raise ValueError(f"height must be at least 1, got {height}")
        if height == have_height:
            return image
        width = max(1, round(have_width * height / have_height))
    else:
        if width < 1:
            raise ValueError(f"width must be at least 1, got {width}")
        if width == have_width:
            return image
        height = max(1, round(have_height * width / have_width))

    # Shrinking averages the pixels being discarded; growing interpolates between the
    # ones being kept. Using the wrong one is visible: INTER_LINEAR downscaling aliases.
    shrinking = width * height < have_width * have_height
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interpolation)


def rotate(
    image: np.ndarray,
    angle: float,
    center: Optional[Tuple[float, float]] = None,
    fillcolor: Optional[Tuple[int, int, int]] = None
) -> np.ndarray:
    """Rotate `image` counter-clockwise by `angle` degrees, expanding the canvas to fit.

    Replicates edge pixels when `fillcolor` is `None`.
    """
    h, w = image.shape[:2]
    rotation_matrix, new_w, new_h = _rotation_matrix(h, w, angle, center)

    # Determine fill strategy
    if fillcolor is not None:
        border_mode = cv2.BORDER_CONSTANT
        border_value = fillcolor
    else:
        border_mode = cv2.BORDER_REPLICATE
        border_value = None

    # Perform rotation
    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (new_w, new_h),
        borderMode=border_mode,
        borderValue=border_value
    )

    return rotated


def flip_horizontal(image: np.ndarray) -> np.ndarray:
    """Flip `image` left-to-right."""
    return cv2.flip(image, 1)


def flip_vertical(image: np.ndarray) -> np.ndarray:
    """Flip `image` top-to-bottom."""
    return cv2.flip(image, 0)


def crop(image: np.ndarray, bbox: list) -> np.ndarray:
    """Crop `image` to XYXY `bbox`, clipped to image bounds."""
    x1, y1, x2, y2 = _clip_box(bbox, *image.shape[:2])

    # Crop
    return image[y1:y2, x1:x2]


# ============================================================================
# Enhancement Operations
# ============================================================================

def clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Apply CLAHE contrast enhancement (to the L channel in LAB for RGB images)."""
    clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)

    # Check if image is grayscale or color
    if len(image.shape) == 2 or image.shape[2] == 1:
        # Grayscale
        return clahe_obj.apply(image)
    else:
        # Color - apply to L channel in LAB space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = clahe_obj.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def to_grayscale(
    image: np.ndarray,
    keep_channels: bool = False
) -> np.ndarray:
    """Convert RGB `image` to `(H, W)` grayscale, or `(H, W, 3)` when `keep_channels=True`."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    if keep_channels:
        # Stack to 3 channels
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    else:
        return gray


def auto_contrast(
    image: np.ndarray,
    cutoff: float = 1.0
) -> np.ndarray:
    """Stretch per-channel histogram to `[0, 255]`, clipping `cutoff`% at both ends."""
    # Handle grayscale and color
    if len(image.shape) == 2:
        # Grayscale
        channels = [image]
    else:
        # Color - split channels
        channels = cv2.split(image)

    result_channels = []
    for channel in channels:
        # Calculate histogram
        hist = cv2.calcHist([channel], [0], None, [256], [0, 256])

        # Calculate cumulative distribution
        cdf = hist.cumsum()
        cdf_normalized = cdf / cdf[-1]

        # Find cutoff points
        low_percent = cutoff / 100.0
        high_percent = 1.0 - (cutoff / 100.0)

        low_val = np.searchsorted(cdf_normalized, low_percent)
        high_val = np.searchsorted(cdf_normalized, high_percent)

        # Stretch histogram
        if high_val > low_val:
            lut = np.clip((np.arange(256) - low_val) * 255.0 / (high_val - low_val), 0, 255).astype(np.uint8)
        else:
            lut = np.arange(256, dtype=np.uint8)

        result_channels.append(cv2.LUT(channel, lut))

    # Merge channels back
    if len(image.shape) == 2:
        return result_channels[0]
    else:
        return cv2.merge(result_channels)


def gamma_correction(
    image: np.ndarray,
    gamma: float
) -> np.ndarray:
    """Apply gamma correction LUT to uint8 `image` (>1 brightens, <1 darkens)."""
    # Build lookup table
    inv_gamma = 1.0 / gamma
    lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)

    # Apply lookup table
    return cv2.LUT(image, lut)
