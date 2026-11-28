from typing import List, Literal, Union, Optional

import numpy as np

from pixelflow.arrays import box_iou_batch

__all__ = [
    "filter_by_confidence", "filter_by_class_id", "filter_by_class_name", "remap_class_ids",
    "filter_by_size", "filter_by_dimensions", "filter_by_aspect_ratio",
    "filter_by_zones", "filter_by_position", "filter_by_relative_size",
    "filter_by_tracking_duration", "filter_by_first_seen_time", "filter_tracked_objects",
    "remove_duplicates", "filter_overlapping"
]


def filter_by_confidence(self, threshold: float) -> 'Detections':
    """Keep detections with `confidence >= threshold` (drops `confidence is None`)."""
    filtered_detections = self.__class__()
    for detection in self.detections:
        if detection.confidence is not None and detection.confidence >= threshold:
            filtered_detections.add_detection(detection.copy(share_masks=True))
    return filtered_detections


def filter_by_class_id(
    self,
    class_ids: Union[int, str, List[Union[int, str]]],
    exclude: bool = False,
) -> 'Detections':
    """Keep (or exclude) detections whose `class_id` is in `class_ids`.

    Matches `detection.class_id` only; use `filter_by_class_name` to match `class_name`.
    Detections with `class_id is None` are dropped unless `exclude=True`.
    """
    if not isinstance(class_ids, (list, tuple, set)):
        class_ids = [class_ids]
    target_ids = set(class_ids)

    filtered_detections = self.__class__()
    for detection in self.detections:
        matched = detection.class_id is not None and detection.class_id in target_ids
        if (matched and not exclude) or (not matched and exclude):
            filtered_detections.add_detection(detection.copy(share_masks=True))
    return filtered_detections


def filter_by_class_name(
    self,
    class_names: Union[str, List[str]],
    case_sensitive: bool = False,
    exclude: bool = False,
) -> 'Detections':
    """Keep (or exclude) detections whose `class_name` is in `class_names`.

    Case-insensitive by default (`case_sensitive=False`). Detections with
    `class_name is None` are dropped unless `exclude=True`.
    """
    if isinstance(class_names, str):
        names = [class_names]
    else:
        names = list(class_names)

    if case_sensitive:
        target_names = set(names)
    else:
        target_names = {n.casefold() for n in names}

    filtered_detections = self.__class__()
    for detection in self.detections:
        if detection.class_name is None:
            matched = False
        elif case_sensitive:
            matched = detection.class_name in target_names
        else:
            matched = detection.class_name.casefold() in target_names

        if (matched and not exclude) or (not matched and exclude):
            filtered_detections.add_detection(detection.copy(share_masks=True))
    return filtered_detections


def remap_class_ids(
    self,
    from_ids: Union[int, str, List[Union[int, str]]],
    to_id: Union[int, str],
    to_name: Optional[str] = None,
) -> 'Detections':
    """Replace `class_id` for detections matching `from_ids` with `to_id`.

    Sets `class_name` to `to_name` (None by default, clearing the stale old name).
    """
    if not isinstance(from_ids, (list, tuple, set)):
        from_ids = [from_ids]
    source_ids = set(from_ids)

    remapped_detections = self.__class__()
    for detection in self.detections:
        new_detection = detection.copy(share_masks=True)
        if new_detection.class_id is not None and new_detection.class_id in source_ids:
            new_detection.class_id = to_id
            new_detection.class_name = to_name
        remapped_detections.add_detection(new_detection)

    return remapped_detections


def filter_by_size(self, min_area: Optional[float] = None, max_area: Optional[float] = None) -> 'Detections':
    """Keep detections whose bounding-box area (px^2) falls within `[min_area, max_area]` (inclusive)."""
    filtered_detections = self.__class__()
    for detection in self.detections:
        if detection.bbox is None:
            continue

        # Calculate bounding box area
        x1, y1, x2, y2 = detection.bbox
        area = (x2 - x1) * (y2 - y1)

        # Check area constraints
        if min_area is not None and area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue

        filtered_detections.add_detection(detection.copy(share_masks=True))
    return filtered_detections


def filter_by_dimensions(self, min_width: Optional[float] = None, max_width: Optional[float] = None,
                         min_height: Optional[float] = None, max_height: Optional[float] = None) -> 'Detections':
    """Keep detections whose bbox width and height (px) satisfy all given inclusive bounds."""
    filtered_detections = self.__class__()
    for detection in self.detections:
        if detection.bbox is None:
            continue
            
        # Calculate bounding box dimensions
        x1, y1, x2, y2 = detection.bbox
        width = x2 - x1
        height = y2 - y1
        
        # Check width constraints
        if min_width is not None and width < min_width:
            continue
        if max_width is not None and width > max_width:
            continue
            
        # Check height constraints
        if min_height is not None and height < min_height:
            continue
        if max_height is not None and height > max_height:
            continue
            
        filtered_detections.add_detection(detection.copy(share_masks=True))
    return filtered_detections


def filter_by_aspect_ratio(self, min_ratio: Optional[float] = None, max_ratio: Optional[float] = None) -> 'Detections':
    """Keep detections whose `width / height` ratio falls within `[min_ratio, max_ratio]` (inclusive)."""
    filtered_detections = self.__class__()
    for detection in self.detections:
        if detection.bbox is None:
            continue
            
        # Calculate aspect ratio
        x1, y1, x2, y2 = detection.bbox
        width = x2 - x1
        height = y2 - y1
        
        # Avoid division by zero
        if height <= 0:
            continue
            
        aspect_ratio = width / height
        
        # Check aspect ratio constraints
        if min_ratio is not None and aspect_ratio < min_ratio:
            continue
        if max_ratio is not None and aspect_ratio > max_ratio:
            continue
            
        filtered_detections.add_detection(detection.copy(share_masks=True))
    return filtered_detections


def filter_by_zones(self, zone_ids: Union[str, int, List[Union[str, int]]], exclude: bool = False) -> 'Detections':
    """Keep (or exclude) detections belonging to any zone in `zone_ids` (after `update_zones`)."""
    # Handle single zone_id or list of zone_ids
    if not isinstance(zone_ids, (list, tuple)):
        zone_ids = [zone_ids]
        
    filtered_detections = self.__class__()
    for detection in self.detections:
        if not hasattr(detection, 'zones') or detection.zones is None:
            # If no zone info, include only if we're excluding zones
            if exclude:
                filtered_detections.add_detection(detection.copy(share_masks=True))
        else:
            # Check if detection is in any of the specified zones
            in_specified_zones = any(z in zone_ids for z in detection.zones)
            
            if (in_specified_zones and not exclude) or (not in_specified_zones and exclude):
                filtered_detections.add_detection(detection.copy(share_masks=True))
                
    return filtered_detections


def filter_by_position(
    self,
    region: Literal['center', 'edge', 'top', 'bottom', 'left', 'right', 'corners'],
    margin_percent: float = 0.1,
    frame_width: Optional[int] = None,
    frame_height: Optional[int] = None,
) -> 'Detections':
    """Keep detections whose bbox center falls in `region` using `margin_percent` (clamped to `[0.0, 0.5]`).

    Requires `frame_width` and `frame_height`.
    """
    if frame_width is None or frame_height is None:
        raise ValueError("frame_width and frame_height must be provided")
        
    margin_percent = max(0.0, min(0.5, margin_percent))
    margin_x = int(frame_width * margin_percent)
    margin_y = int(frame_height * margin_percent)
    
    filtered_detections = self.__class__()
    for detection in self.detections:
        if detection.bbox is None:
            continue
            
        # Calculate detection center
        x1, y1, x2, y2 = detection.bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        # Check region constraints
        if region == "center":
            # Center region (excluding margins from all sides)
            if (margin_x <= center_x <= frame_width - margin_x and
                margin_y <= center_y <= frame_height - margin_y):
                filtered_detections.add_detection(detection.copy(share_masks=True))
                
        elif region == "edge":
            # Edge region (within margins from any side)
            if (center_x < margin_x or center_x > frame_width - margin_x or
                center_y < margin_y or center_y > frame_height - margin_y):
                filtered_detections.add_detection(detection.copy(share_masks=True))
                
        elif region == "top":
            if center_y < margin_y:
                filtered_detections.add_detection(detection.copy(share_masks=True))
                
        elif region == "bottom":
            if center_y > frame_height - margin_y:
                filtered_detections.add_detection(detection.copy(share_masks=True))
                
        elif region == "left":
            if center_x < margin_x:
                filtered_detections.add_detection(detection.copy(share_masks=True))
                
        elif region == "right":
            if center_x > frame_width - margin_x:
                filtered_detections.add_detection(detection.copy(share_masks=True))
                
        elif region == "corners":
            # Corners are both edge horizontally AND vertically
            if ((center_x < margin_x or center_x > frame_width - margin_x) and
                (center_y < margin_y or center_y > frame_height - margin_y)):
                filtered_detections.add_detection(detection.copy(share_masks=True))
        else:
            raise ValueError(f"Invalid region '{region}'. Valid options are: center, edge, top, bottom, left, right, corners")
            
    return filtered_detections


def filter_by_relative_size(self, min_percent: Optional[float] = None, max_percent: Optional[float] = None,
                            frame_width: Optional[int] = None, frame_height: Optional[int] = None) -> 'Detections':
    """Keep detections whose `bbox_area / (frame_width * frame_height)` falls in `[min_percent, max_percent]`."""
    if frame_width is None or frame_height is None:
        raise ValueError("frame_width and frame_height must be provided")
        
    frame_area = frame_width * frame_height
    
    filtered_detections = self.__class__()
    for detection in self.detections:
        if detection.bbox is None:
            continue
            
        # Calculate bounding box area
        x1, y1, x2, y2 = detection.bbox
        detection_area = (x2 - x1) * (y2 - y1)
        relative_size = detection_area / frame_area
        
        # Check relative size constraints
        if min_percent is not None and relative_size < min_percent:
            continue
        if max_percent is not None and relative_size > max_percent:
            continue
            
        filtered_detections.add_detection(detection.copy(share_masks=True))
    return filtered_detections


def filter_by_tracking_duration(self, min_seconds: Optional[float] = None, max_seconds: Optional[float] = None) -> 'Detections':
    """Keep detections whose `total_time` (seconds) falls within `[min_seconds, max_seconds]`."""
    filtered_detections = self.__class__()
    for detection in self.detections:
        duration = detection.total_time
        
        # Check duration constraints
        if min_seconds is not None and duration < min_seconds:
            continue
        if max_seconds is not None and duration > max_seconds:
            continue
            
        filtered_detections.add_detection(detection.copy(share_masks=True))
    return filtered_detections


def filter_by_first_seen_time(self, start_time: Optional[float] = None, end_time: Optional[float] = None) -> 'Detections':
    """Keep detections whose `first_seen_time` falls within `[start_time, end_time]` (drops `None`)."""
    filtered_detections = self.__class__()
    for detection in self.detections:
        if detection.first_seen_time is None:
            continue
            
        first_seen = detection.first_seen_time
        
        # Check time constraints
        if start_time is not None and first_seen < start_time:
            continue
        if end_time is not None and first_seen > end_time:
            continue
            
        filtered_detections.add_detection(detection.copy(share_masks=True))
    return filtered_detections


def filter_tracked_objects(self, require_tracker_id: bool = True) -> 'Detections':
    """Keep detections with a non-None `tracker_id` (or without one when `require_tracker_id=False`)."""
    filtered_detections = self.__class__()
    for detection in self.detections:
        has_tracker = detection.tracker_id is not None
        
        if (require_tracker_id and has_tracker) or (not require_tracker_id and not has_tracker):
            filtered_detections.add_detection(detection.copy(share_masks=True))
            
    return filtered_detections


def remove_duplicates(
    self,
    iou_threshold: float = 0.8,
    keep: Literal['first', 'last', 'highest_confidence'] = 'first',
    class_agnostic: bool = True,
) -> 'Detections':
    """Remove duplicate or overlapping detections with IoU >= `iou_threshold`.

    `keep` picks which detection survives each overlapping group:
    `'first'`, `'last'`, or `'highest_confidence'` (treating `None` as 0.0).
    Set `class_agnostic=False` to suppress overlaps only within the same `class_id`.
    """
    if keep not in ('first', 'last', 'highest_confidence'):
        raise ValueError("keep must be 'first', 'last', or 'highest_confidence'")

    filtered_detections = self.__class__()
    valid_indices = [i for i, d in enumerate(self.detections) if d.bbox is not None]
    if not valid_indices:
        return filtered_detections

    boxes = np.array([self.detections[i].bbox for i in valid_indices], dtype=np.float64)
    iou_matrix = box_iou_batch(boxes, boxes)
    class_ids = [self.detections[i].class_id for i in valid_indices]

    n = len(valid_indices)
    processed = np.zeros(n, dtype=bool)

    for pos_i in range(n):
        if processed[pos_i]:
            continue

        candidates = (iou_matrix[pos_i, pos_i + 1:] >= iou_threshold) & ~processed[pos_i + 1:]
        if not class_agnostic:
            cid_i = class_ids[pos_i]
            same_class = np.fromiter(
                (class_ids[p] == cid_i for p in range(pos_i + 1, n)),
                dtype=bool,
                count=n - pos_i - 1,
            )
            candidates &= same_class

        matches = np.flatnonzero(candidates)
        group_positions = [pos_i] + [pos_i + 1 + int(m) for m in matches]

        if keep == 'first':
            keep_pos = group_positions[0]
        elif keep == 'last':
            keep_pos = group_positions[-1]
        else:  # highest_confidence
            keep_pos = max(
                group_positions,
                key=lambda p: (
                    self.detections[valid_indices[p]].confidence
                    if self.detections[valid_indices[p]].confidence is not None
                    else 0.0
                ),
            )

        filtered_detections.add_detection(self.detections[valid_indices[keep_pos]].copy(share_masks=True))
        processed[group_positions] = True

    return filtered_detections


def filter_overlapping(self, min_overlap: float = 0.5, target_class_ids: Optional[List[Union[int, str]]] = None) -> 'Detections':
    """Keep detections whose IoU with another detection is at least `min_overlap`.

    When `target_class_ids` is set, only overlaps against detections with a
    `class_id` in `target_class_ids` count.
    """
    filtered_detections = self.__class__()
    valid_indices = [i for i, d in enumerate(self.detections) if d.bbox is not None]
    if len(valid_indices) < 2:
        return filtered_detections

    boxes = np.array([self.detections[i].bbox for i in valid_indices], dtype=np.float64)
    iou_matrix = box_iou_batch(boxes, boxes)
    np.fill_diagonal(iou_matrix, -1.0)

    if target_class_ids is not None:
        target_set = set(target_class_ids)
        target_mask = np.array(
            [self.detections[i].class_id in target_set for i in valid_indices],
            dtype=bool,
        )
        if not target_mask.any():
            return filtered_detections
        has_overlap = (iou_matrix[:, target_mask] >= min_overlap).any(axis=1)
    else:
        has_overlap = (iou_matrix >= min_overlap).any(axis=1)

    for pos, keep_flag in enumerate(has_overlap):
        if keep_flag:
            filtered_detections.add_detection(self.detections[valid_indices[pos]].copy(share_masks=True))

    return filtered_detections