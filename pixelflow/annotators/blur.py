from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np
from .utils import _get_adaptive_params


def blur(
    image: np.ndarray,
    detections: 'Detections',
    kernel_size: Optional[int] = None,
    padding_percent: float = 0.05,
) -> np.ndarray:
    """Apply Gaussian blur to each detection box in-place and return `image`.

    `kernel_size` adapts to image size when omitted and is forced odd; `padding_percent`
    is clamped to `[0.0, 0.5]`. Boxes smaller than `kernel_size` are skipped.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."
    
    # Get adaptive kernel size if not specified
    if kernel_size is None:
        params = _get_adaptive_params(image)
        kernel_size = params['blur_kernel']
    else:
        # Validate and ensure kernel_size is odd and positive
        kernel_size = max(1, kernel_size)
        if kernel_size % 2 == 0:
            kernel_size += 1  # Make it odd
    
    # Validate padding percent
    padding_percent = max(0, min(padding_percent, 0.5))  # Cap at 50% padding
    
    image_height, image_width = image.shape[:2]
    
    for result in detections:
        box = result.bbox
        x1, y1, x2, y2 = map(int, box)
        
        # Calculate box dimensions
        box_width = x2 - x1
        box_height = y2 - y1
        
        # Apply padding based on box size
        padding_x = int(box_width * padding_percent)
        padding_y = int(box_height * padding_percent)
        
        # Expand box with padding
        x1 = x1 - padding_x
        x2 = x2 + padding_x
        y1 = y1 - padding_y
        y2 = y2 + padding_y
        
        # Clip the bounding box to image boundaries
        x1 = np.clip(x1, 0, image_width)
        x2 = np.clip(x2, 0, image_width)
        y1 = np.clip(y1, 0, image_height)
        y2 = np.clip(y2, 0, image_height)
        
        # Skip if the box is invalid or too small
        if x2 - x1 < kernel_size or y2 - y1 < kernel_size:
            continue
        
        # Extract the region of interest
        roi = image[y1:y2, x1:x2]
        
        # Apply Gaussian blur to the region
        blurred_roi = cv2.GaussianBlur(roi, (kernel_size, kernel_size), 0)
        
        # Replace the original region with the blurred version
        image[y1:y2, x1:x2] = blurred_roi
    
    return image


