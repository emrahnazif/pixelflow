from typing import List, Literal, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from ..detections import Detections

import warnings
import cv2
import numpy as np
from .utils import _get_adaptive_params, _meets_confidence
from ..colors import _get_color_for_prediction


# COCO keypoint connections for human pose estimation
# Format: (start_keypoint_name, end_keypoint_name)
COCO_SKELETON = [
    # Head connections
    ('nose', 'left_eye'),
    ('nose', 'right_eye'),
    ('left_eye', 'left_ear'),
    ('right_eye', 'right_ear'),
    # Upper body
    ('left_shoulder', 'right_shoulder'),
    ('left_shoulder', 'left_elbow'),
    ('left_elbow', 'left_wrist'),
    ('right_shoulder', 'right_elbow'),
    ('right_elbow', 'right_wrist'),
    # Torso
    ('left_shoulder', 'left_hip'),
    ('right_shoulder', 'right_hip'),
    ('left_hip', 'right_hip'),
    # Lower body
    ('left_hip', 'left_knee'),
    ('left_knee', 'left_ankle'),
    ('right_hip', 'right_knee'),
    ('right_knee', 'right_ankle'),
]


def keypoint_skeleton(
    image: np.ndarray,
    detections: 'Detections',
    connections: Optional[List[Tuple[str, str]]] = None,
    thickness: Optional[int] = None,
    colors: Optional[List[tuple]] = None,
    min_confidence: float = 0.0,
    color_by: Literal['class', 'track', 'instance'] = 'class',
) -> np.ndarray:
    """Draw skeleton lines between named keypoints in-place and return `image`.

    `connections` defaults to `COCO_SKELETON`; a bone draws only when both endpoints
    exist by name and clear `min_confidence`.
    """
    # Get adaptive thickness if not specified
    if thickness is None:
        params = _get_adaptive_params(image)
        thickness = params['thickness']

    # Use COCO skeleton by default
    if connections is None:
        connections = COCO_SKELETON

    # Draw skeleton for each detection
    has_keypoints = False
    has_named_keypoints = False
    for idx, detection in enumerate(detections):
        # Skip if no keypoints
        if detection.keypoints is None or len(detection.keypoints) == 0:
            continue

        has_keypoints = True
        color = _get_color_for_prediction(detection, colors, color_by=color_by, index=idx)

        # Build keypoint lookup dictionary for fast access
        # Connections are named, so unnamed keypoints cannot take part in a skeleton.
        kp_dict = {kp.name: kp for kp in detection.keypoints if kp.name}
        if kp_dict:
            has_named_keypoints = True

        # Draw each connection
        for start_name, end_name in connections:
            # Check if both keypoints exist
            if start_name not in kp_dict or end_name not in kp_dict:
                continue

            start_kp = kp_dict[start_name]
            end_kp = kp_dict[end_name]

            # Only draw a bone when both ends clear the caller's threshold
            if not (_meets_confidence(start_kp, min_confidence)
                    and _meets_confidence(end_kp, min_confidence)):
                continue

            # Get coordinates
            start_point = (int(start_kp.x), int(start_kp.y))
            end_point = (int(end_kp.x), int(end_kp.y))

            # Draw connection line
            cv2.line(image, start_point, end_point, color, thickness, cv2.LINE_AA)

    if has_keypoints and not has_named_keypoints:
        warnings.warn(
            "keypoint_skeleton drew nothing because no keypoints have names. "
            "Pass `labels` with keypoint names to the converter "
            "(for example, pf.from_ultralytics(results, labels=...)).",
            UserWarning,
            stacklevel=2,
        )

    return image
