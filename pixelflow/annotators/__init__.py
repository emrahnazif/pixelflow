"""Annotation functions following `func(image, results, **kwargs) -> image` (in-place)."""

# Import implemented annotator functions
from .anchors import anchors
from .blur import blur
from .box import box
from .classification import classification
from .contour_rings import contour_rings
from .crossing import crossing, crossings
from .filled_box import filled_box
from .glow import glow
from .heatmap import heatmap
from .keypoint import keypoint
from .keypoint_skeleton import keypoint_skeleton
from .label import label
from .mask import mask
from .oval import oval
from .pixelate import pixelate
from .polygon import polygon
from .spotlight import spotlight
from .trail import trail
from .zones import zones

from ._text import AVAILABLE_FONTS
from .utils import _get_adaptive_params


# Define public API
__all__ = [
    # Font registry
    'AVAILABLE_FONTS',

    # Core annotators
    'anchors',
    'box',
    'classification',
    'filled_box',
    'glow',
    'heatmap',
    'label',
    'mask',
    'keypoint',
    'keypoint_skeleton',

    # Privacy annotators
    'blur',
    'pixelate',

    # Shape annotators
    'contour_rings',
    'oval',
    'polygon',
    'spotlight',
    'trail',

    # Zone annotators
    'zones',
    'crossing',
    'crossings',
]