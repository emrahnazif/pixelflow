from typing import TYPE_CHECKING, List, Literal, Optional, Tuple

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np
from .utils import _get_adaptive_params
from ..colors import _get_color_for_prediction


def oval(
    image: np.ndarray,
    detections: 'Detections',
    thickness: Optional[int] = None,
    start_angle: int = -45,
    end_angle: int = 235,
    colors: Optional[List[Tuple[int, int, int]]] = None,
    color_by: Literal['class', 'track', 'instance'] = 'class',
) -> np.ndarray:
    """Draw elliptical ground-plane footprints at each box's bottom center in-place and return `image`.

    Angles are in degrees (OpenCV convention: 0=right, 90=down).
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."
    
    # Get adaptive thickness if not specified
    if thickness is None:
        params = _get_adaptive_params(image)
        thickness = params['thickness']
    
    for idx, result in enumerate(detections):
        box = result.bbox
        x1, y1, x2, y2 = map(int, box)
        
        # Get color for this detection
        color = _get_color_for_prediction(result, colors, color_by=color_by, index=idx)
        
        # Calculate ellipse parameters
        center = (int((x1 + x2) / 2), y2)  # Bottom center of bbox
        width = x2 - x1
        height = int(0.25 * width)  # Height is 25% of width for natural look
        
        # Draw the ellipse (partial arc from start_angle to end_angle)
        cv2.ellipse(
            image,
            center=center,
            axes=(int(width / 2), height),  # Semi-major and semi-minor axes
            angle=0.0,
            startAngle=start_angle,
            endAngle=end_angle,
            color=color,
            thickness=thickness,
            lineType=cv2.LINE_AA  # Anti-aliased for smooth curves
        )
    
    return image