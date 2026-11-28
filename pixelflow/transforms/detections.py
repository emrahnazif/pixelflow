"""Non-destructive detection-aware transforms; inputs are never modified."""

import cv2
import numpy as np
from typing import Dict, List, Literal, Optional, Tuple, Union
from ..detections.detections import Detections, Detection
from . import image as image_transforms
from ..masks import shift_masks

__all__ = [
    'rotate_detections',
    'flip_horizontal_detections',
    'flip_vertical_detections',
    'crop_detections',
    'crop_around_detections',
    'add_padding',
]


def _bbox_copy(detection: Detection) -> Optional[List[float]]:
    return list(detection.bbox) if detection.bbox is not None else None


def _record(detection: Detection, entry: Dict) -> None:
    if detection.metadata is None:
        detection.metadata = {}
    detection.metadata.setdefault('transforms', []).append(entry)


def _translate_detection(detection: Detection, dx: float, dy: float, canvas_shape=None) -> None:
    if detection.bbox is not None:
        x1, y1, x2, y2 = detection.bbox
        detection.bbox = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
    if detection.keypoints:
        detection.keypoints = [kp.with_xy(kp.x + dx, kp.y + dy) for kp in detection.keypoints]
    if detection.segments:
        detection.segments = [[x + dx, y + dy] for x, y in detection.segments]
    detection.masks = shift_masks(detection.masks, dx, dy, canvas_shape)


def _warp_detection(detection: Detection, matrix: np.ndarray, out_size: Tuple[int, int]) -> None:
    apply = image_transforms._apply_affine

    if detection.bbox is not None:
        x1, y1, x2, y2 = detection.bbox
        corners = apply(matrix, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
        xs = [x for x, _ in corners]
        ys = [y for _, y in corners]
        detection.bbox = [min(xs), min(ys), max(xs), max(ys)]

    if detection.keypoints:
        points = apply(matrix, [(kp.x, kp.y) for kp in detection.keypoints])
        detection.keypoints = [kp.with_xy(x, y) for kp, (x, y) in zip(detection.keypoints, points)]

    if detection.segments:
        detection.segments = apply(matrix, detection.segments)

    if detection.masks is not None:
        height, width = out_size
        new_masks = []
        for mask in detection.masks:
            if isinstance(mask, np.ndarray):
                new_masks.append(cv2.warpAffine(
                    mask.astype(np.uint8), matrix, (width, height),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                ).astype(bool))
            elif isinstance(mask, list):
                new_masks.append(apply(matrix, mask))
            else:
                new_masks.append(mask)
        detection.masks = new_masks


def rotate_detections(
    image: np.ndarray,
    detections: Detections,
    angle: float,
    center: Optional[Tuple[float, float]] = None,
    fillcolor: Optional[Tuple[int, int, int]] = None,
    track_metadata: bool = True
) -> Tuple[np.ndarray, Detections]:
    """Rotate `image` and a deep copy of `detections` by `angle` degrees counter-clockwise.

    Records history for `inverse_transforms` when `track_metadata=True`.
    """
    h, w = image.shape[:2]
    if center is None:
        center = (w / 2.0, h / 2.0)

    rotated_img = image_transforms.rotate(image, angle, center=center, fillcolor=fillcolor)
    rotation_matrix, new_w, new_h = image_transforms._rotation_matrix(h, w, angle, center)

    # Work on a copy so the caller's Detections are never mutated.
    detections = detections.copy()

    for detection in detections:
        bbox_before = _bbox_copy(detection)
        _warp_detection(detection, rotation_matrix, (new_h, new_w))

        if track_metadata:
            _record(detection, {
                'type': 'rotate',
                'angle': angle,
                'center': center,
                'original_size': (h, w),
                # The matrix applied, so the inverse inverts exactly this one.
                'matrix': rotation_matrix.tolist(),
                # A rotated box is the upright envelope of the turned box, so geometry alone
                # cannot give the original back; these let the inverse restore it exactly
                # when the box was not changed in between.
                'bbox_before': bbox_before,
                'bbox_after': _bbox_copy(detection),
            })

    return rotated_img, detections


def flip_horizontal_detections(
    image: np.ndarray,
    detections: Detections,
    track_metadata: bool = True
) -> Tuple[np.ndarray, Detections]:
    """Flip `image` and a deep copy of `detections` left-to-right."""
    h, w = image.shape[:2]

    # Flip image using image.py function
    flipped_img = image_transforms.flip_horizontal(image)

    # Work on a copy so the caller's Detections are never mutated.
    detections = detections.copy()

    for detection in detections:
        # Transform bbox
        if detection.bbox is not None:
            x1, y1, x2, y2 = detection.bbox
            detection.bbox = [w - x2, y1, w - x1, y2]

        # Transform keypoints
        if detection.keypoints is not None:
            new_keypoints = []
            for kp in detection.keypoints:
                new_kp = kp.with_xy(w - kp.x, kp.y)
                new_keypoints.append(new_kp)
            detection.keypoints = new_keypoints

        # Transform segments
        if detection.segments is not None:
            detection.segments = [[w - x, y] for x, y in detection.segments]

        # Transform masks
        if detection.masks is not None:
            new_masks = []
            for mask in detection.masks:
                if isinstance(mask, np.ndarray):
                    flipped_mask = cv2.flip(mask.astype(np.uint8), 1).astype(bool)
                    new_masks.append(flipped_mask)
                else:
                    if isinstance(mask, list):
                        new_mask = [[w - x, y] for x, y in mask]
                        new_masks.append(new_mask)
                    else:
                        new_masks.append(mask)
            detection.masks = new_masks

        # Track metadata
        if track_metadata:
            _record(detection, {
                'type': 'flip_horizontal',
                'original_size': (h, w)
            })

    return flipped_img, detections


def flip_vertical_detections(
    image: np.ndarray,
    detections: Detections,
    track_metadata: bool = True
) -> Tuple[np.ndarray, Detections]:
    """Flip `image` and a deep copy of `detections` top-to-bottom."""
    h, w = image.shape[:2]

    # Flip image using image.py function
    flipped_img = image_transforms.flip_vertical(image)

    # Work on a copy so the caller's Detections are never mutated.
    detections = detections.copy()

    for detection in detections:
        # Transform bbox
        if detection.bbox is not None:
            x1, y1, x2, y2 = detection.bbox
            detection.bbox = [x1, h - y2, x2, h - y1]

        # Transform keypoints
        if detection.keypoints is not None:
            new_keypoints = []
            for kp in detection.keypoints:
                new_kp = kp.with_xy(kp.x, h - kp.y)
                new_keypoints.append(new_kp)
            detection.keypoints = new_keypoints

        # Transform segments
        if detection.segments is not None:
            detection.segments = [[x, h - y] for x, y in detection.segments]

        # Transform masks
        if detection.masks is not None:
            new_masks = []
            for mask in detection.masks:
                if isinstance(mask, np.ndarray):
                    flipped_mask = cv2.flip(mask.astype(np.uint8), 0).astype(bool)
                    new_masks.append(flipped_mask)
                else:
                    if isinstance(mask, list):
                        new_mask = [[x, h - y] for x, y in mask]
                        new_masks.append(new_mask)
                    else:
                        new_masks.append(mask)
            detection.masks = new_masks

        # Track metadata
        if track_metadata:
            _record(detection, {
                'type': 'flip_vertical',
                'original_size': (h, w)
            })

    return flipped_img, detections


def crop_detections(
    image: np.ndarray,
    detections: Detections,
    bbox: List[float],
    track_metadata: bool = True
) -> Tuple[np.ndarray, Detections]:
    """Crop `image` to XYXY `bbox` (clipped to image) and translate overlapping detections into crop space.

    Non-overlapping detections are dropped; boxes and raster masks are clipped while
    keypoints/segments/polygon masks are translated without dropping points.
    """
    # The image crop is clipped to the image, so the detections are measured from the
    # clipped corner too: an unclipped x1 of -50 would shift every box 50 px off.
    x1, y1, x2, y2 = image_transforms._clip_box(bbox, *image.shape[:2])
    cropped_img = image[y1:y2, x1:x2]
    crop_w, crop_h = x2 - x1, y2 - y1

    cropped_detections = Detections()

    for detection in detections:
        # Keep a detection only if its box overlaps the crop by some area; one that merely
        # touches the edge would be clipped to nothing.
        if detection.bbox is not None:
            det_x1, det_y1, det_x2, det_y2 = detection.bbox
            if det_x2 <= x1 or det_x1 >= x2 or det_y2 <= y1 or det_y1 >= y2:
                continue

        new_detection = detection.copy()

        # Raster masks are cut to the crop; everything else is translated, not cut. Every
        # keypoint is kept, even outside the crop, so positions in the list do not change.
        if new_detection.masks is not None:
            new_detection.masks = [
                mask[y1:y2, x1:x2] if isinstance(mask, np.ndarray) else mask
                for mask in new_detection.masks
            ]
        _translate_detection(new_detection, -x1, -y1)

        # The box is cut at the crop's edges, so it describes the part of the object that
        # is in the cropped image.
        if new_detection.bbox is not None:
            bx1, by1, bx2, by2 = new_detection.bbox
            new_detection.bbox = [
                min(max(bx1, 0), crop_w), min(max(by1, 0), crop_h),
                min(max(bx2, 0), crop_w), min(max(by2, 0), crop_h),
            ]

        if track_metadata:
            _record(new_detection, {
                'type': 'crop',
                'bbox': [x1, y1, x2, y2],
                'original_size': image.shape[:2],
                # A box cut at the crop's edge cannot be uncut by geometry; these let the
                # inverse restore it exactly when the box was not changed in between.
                'bbox_before': _bbox_copy(detection),
                'bbox_after': _bbox_copy(new_detection),
            })

        cropped_detections.add_detection(new_detection)

    return cropped_img, cropped_detections


def crop_around_detections(
    image: np.ndarray,
    detections: Detections,
    padding: Union[float, Dict[str, float]] = 0.0
) -> List[np.ndarray]:
    """Return one cropped sub-image per detection (clipped to image bounds), leaving `detections` unchanged.

    `padding` is a fraction of the shorter bbox side, or `{'left', 'right', 'top', 'bottom'}` fractions of width/height.
    """
    crops = []
    h, w = image.shape[:2]

    for detection in detections:
        if detection.bbox is None:
            continue

        x1, y1, x2, y2 = detection.bbox
        bbox_w = x2 - x1
        bbox_h = y2 - y1

        # Calculate padding
        if isinstance(padding, dict):
            pad_left = padding.get('left', 0) * bbox_w
            pad_right = padding.get('right', 0) * bbox_w
            pad_top = padding.get('top', 0) * bbox_h
            pad_bottom = padding.get('bottom', 0) * bbox_h
        else:
            # Uniform padding based on shorter side
            reference = min(bbox_w, bbox_h)
            pad_amount = padding * reference
            pad_left = pad_right = pad_top = pad_bottom = pad_amount

        # Apply padding
        crop_x1 = x1 - pad_left
        crop_y1 = y1 - pad_top
        crop_x2 = x2 + pad_right
        crop_y2 = y2 + pad_bottom

        # Clip to image boundaries (no extension)
        crop_bbox = [
            max(0, crop_x1),
            max(0, crop_y1),
            min(w, crop_x2),
            min(h, crop_y2)
        ]

        # Crop directly using image.py function
        crop = image_transforms.crop(image, crop_bbox)
        crops.append(crop)

    return crops


def add_padding(
    detections: Detections,
    padding: Union[float, Dict[str, float]],
    reference: Literal['shorter', 'longer', 'width', 'height'] = 'shorter',
    track_metadata: bool = True
) -> Detections:
    """Return a copy of `detections` with every bbox expanded by `padding` (fraction of `reference` side).

    `padding` may be a float or `{'left', 'right', 'top', 'bottom'}` dict; detections shrunk to empty are dropped.
    """
    # Work on a copy so the caller's Detections are never mutated.
    detections = detections.copy()

    for detection in detections:
        if detection.bbox is None:
            # No bbox, skip this detection
            continue

        x1, y1, x2, y2 = detection.bbox
        bbox_w = x2 - x1
        bbox_h = y2 - y1

        # Calculate reference dimension
        if reference == 'shorter':
            ref_dim = min(bbox_w, bbox_h)
        elif reference == 'longer':
            ref_dim = max(bbox_w, bbox_h)
        elif reference == 'width':
            ref_dim = bbox_w
        elif reference == 'height':
            ref_dim = bbox_h
        else:
            raise ValueError(f"Invalid reference: {reference}. Must be 'shorter', 'longer', 'width', or 'height'")

        # Calculate padding
        if isinstance(padding, dict):
            pad_left = padding.get('left', 0) * ref_dim
            pad_right = padding.get('right', 0) * ref_dim
            pad_top = padding.get('top', 0) * ref_dim
            pad_bottom = padding.get('bottom', 0) * ref_dim
        else:
            # Uniform padding
            pad_left = pad_right = pad_top = pad_bottom = padding * ref_dim

        # Apply padding
        detection.bbox = [
            x1 - pad_left,
            y1 - pad_top,
            x2 + pad_right,
            y2 + pad_bottom
        ]

        # Track metadata
        if track_metadata:
            _record(detection, {
                'type': 'add_padding',
                'padding': padding,
                'reference': reference,
                # In pixels, measured on the box before padding. The inverse cannot
                # recompute them from the padded box, whose sides are already longer.
                'pixels': [pad_left, pad_top, pad_right, pad_bottom],
            })

    # A box rebuilt to nothing is no longer a detection; dropping it here keeps
    # the collection's guarantee that every member has geometry.
    return detections._drop_boxless()
