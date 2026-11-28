"""
PixelFlow Annotators Module

Provides high-level annotation functions for computer vision visualizations.
All functions follow a consistent API pattern: func(image, results, **kwargs) -> image

This module uses a functional approach for simplicity and performance,
allowing easy chaining of annotation operations.
"""

# Import implemented annotator functions
from .anchors import anchors
from .blur import blur
from .box import box
from .classification import classification
from .crossing import crossing, crossings
from .filled_box import filled_box
from .keypoint import keypoint
from .keypoint_skeleton import keypoint_skeleton
from .label import label
from .mask import mask
from .oval import oval
from .pixelate import pixelate
from .polygon import polygon
from .zones import zones

from .utils import _get_adaptive_params


# Define public API
__all__ = [
    # Core annotators
    'anchors',
    'box',
    'classification',
    'filled_box',
    'label',
    'mask',
    'keypoint',
    'keypoint_skeleton',

    # Privacy annotators
    'blur',
    'pixelate',

    # Shape annotators
    'oval',
    'polygon',

    # Zone annotators
    'zones',
    'crossing',
    'crossings',
]