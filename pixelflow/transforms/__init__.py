"""Image-only, detection-aware, and inverse geometric/enhancement transforms."""

# Import all functions from submodules
from .image import (
    # Geometric operations
    resize,
    rotate,
    flip_horizontal,
    flip_vertical,
    crop,

    # Enhancement operations
    clahe,
    to_grayscale,
    auto_contrast,
    gamma_correction,
)

from .detections import (
    rotate_detections,
    flip_horizontal_detections,
    flip_vertical_detections,
    crop_detections,
    crop_around_detections,
    add_padding,
)

from .inverse import (
    inverse_transforms
)

__all__ = [
    # Image-only geometric operations
    'resize',
    'rotate',
    'flip_horizontal',
    'flip_vertical',
    'crop',

    # Image-only enhancement operations
    'clahe',
    'to_grayscale',
    'auto_contrast',
    'gamma_correction',

    # Detection-aware operations (always return tuple)
    'rotate_detections',
    'flip_horizontal_detections',
    'flip_vertical_detections',
    'crop_detections',
    'crop_around_detections',

    # Additional detection utilities
    'add_padding',

    # Inverse transformations
    'inverse_transforms',
]
