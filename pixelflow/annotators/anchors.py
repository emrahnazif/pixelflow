from typing import List, Literal, Optional, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np
from .utils import _get_adaptive_params
from ..colors import _get_color_for_prediction
from ..strategies import (
    get_anchor_position, 
    STRATEGY_CENTER,
    STRATEGY_BOTTOM_CENTER,
    STRATEGY_TOP_LEFT,
    STRATEGY_TOP_RIGHT,
    STRATEGY_BOTTOM_LEFT,
    STRATEGY_BOTTOM_RIGHT,
    STRATEGY_TOP_CENTER,
    STRATEGY_LEFT_CENTER,
    STRATEGY_RIGHT_CENTER
)


def anchors(
    image: np.ndarray,
    detections: 'Detections',
    strategy: Optional[Union[str, List[str]]] = None,
    radius: Optional[int] = None,
    thickness: Optional[int] = None,
    colors: Optional[List[tuple]] = None,
    color_by: Literal['class', 'track', 'instance'] = 'class',
) -> np.ndarray:
    """Draw trigger-strategy anchor points on each detection box in-place and return `image`.

    `strategy` accepts a strategy name, a list of names, or `None` to draw all 9
    anchor points (center, corners, and edge centers). `thickness=None` draws filled circles.
    """
    # Get adaptive parameters if not specified
    if radius is None:
        params = _get_adaptive_params(image)
        radius = max(2, params['thickness'] * 2)  # Scale radius with image size
    
    # Default to filled circles
    if thickness is None:
        thickness = -1
    
    # Convert strategy to list of strategies for uniform processing
    strategies_to_draw = []
    
    if strategy is None:
        # Default: draw all main anchor points
        strategies_to_draw = [
            STRATEGY_CENTER,
            STRATEGY_BOTTOM_CENTER,
            STRATEGY_TOP_LEFT,
            STRATEGY_TOP_RIGHT,
            STRATEGY_BOTTOM_LEFT,
            STRATEGY_BOTTOM_RIGHT,
            STRATEGY_TOP_CENTER,
            STRATEGY_LEFT_CENTER,
            STRATEGY_RIGHT_CENTER
        ]
    elif isinstance(strategy, (list, tuple)):
        # Use list of strategies directly
        strategies_to_draw = strategy
    else:
        # Single strategy
        strategies_to_draw = [strategy]
    
    # Draw anchor points for each detection
    for idx, result in enumerate(detections):
        bbox = result.bbox
        color = _get_color_for_prediction(result, colors, color_by=color_by, index=idx)
        
        # Draw each anchor point
        for anchor_strategy in strategies_to_draw:
            # Get anchor position
            try:
                x, y = get_anchor_position(bbox, anchor_strategy)
                x, y = int(x), int(y)
                
                # Draw circle at anchor point
                cv2.circle(image, (x, y), radius, color, thickness)
                
            except Exception:
                # Skip invalid anchor strategies gracefully
                continue
    
    return image

