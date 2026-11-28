"""
Detection Filtering Functions for Advanced Detection Processing.

Provides comprehensive filtering capabilities for detection collections including
confidence thresholding, class-based filtering, geometric constraints, zone-based
filtering, and tracking-related filters. Designed for zero-overhead method
injection into Detections class for seamless chaining operations.
"""

from typing import List, Union, Optional, Any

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
    """
    Filter detections by minimum confidence score threshold.
    
    Applies confidence-based filtering to remove low-confidence detections that may
    represent false positives or uncertain predictions. Essential preprocessing step
    for improving detection quality and reducing noise in downstream analysis.
    
    Args:
        threshold (float): Minimum confidence score (inclusive). Range: [0.0, 1.0].
                          Detections with confidence >= threshold are retained.
                          Higher values are more restrictive.
        
    Returns:
        Detections: New Detections object containing only high-confidence detections.
                   Preserves all detection attributes including tracking data.
    
    Raises:
        TypeError: If threshold is not a numeric type.
        ValueError: If threshold is outside the valid range [0.0, 1.0].
        
    Example:
        >>> import cv2
        >>> import pixelflow as pf
        >>> from ultralytics import YOLO
        >>> 
        >>> # Load model and run inference
        >>> model = YOLO("yolov8n.pt")
        >>> image = cv2.imread("traffic_scene.jpg")
        >>> outputs = model.predict(image)
        >>> detections = pf.from_ultralytics(outputs)
        >>> 
        >>> # Basic filtering: keep high-confidence detections
        >>> high_conf = detections.filter_by_confidence(0.8)
        >>> print(f"High confidence: {len(high_conf)}/{len(detections)} detections")
        >>> 
        >>> # Conservative filtering for critical applications
        >>> critical = detections.filter_by_confidence(0.95)
        >>> print(f"Very high confidence: {len(critical)} detections")
        >>> 
        >>> # Method chaining with other filters
        >>> filtered = detections.filter_by_confidence(0.7).filter_by_class_id([0, 2])
        >>> print(f"High-conf people and cars: {len(filtered)} detections")
        >>> 
        >>> # Moderate filtering for analysis
        >>> moderate = detections.filter_by_confidence(0.5)
        >>> print(f"Moderate confidence: {len(moderate)} detections")
    
    Notes:
        - Detections with None confidence values are automatically excluded
        - Returns empty Detections object if no detections meet threshold
        - Preserves all detection attributes (bbox, masks, keypoints, tracking data)
        - Supports method chaining with other filter operations
        - Threshold validation is not enforced; values outside [0.0, 1.0] may cause unexpected behavior
        
    Performance Notes:
        - O(n) time complexity where n is the number of detections
        - Memory efficient with lazy evaluation and direct filtering
        - Minimal overhead for large detection collections
    """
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
    """
    Filter detections by bounding box area constraints.
    
    Args:
        min_area (Optional[float]): Minimum bounding box area in pixels (inclusive).
                                   If None, no minimum constraint is applied.
        max_area (Optional[float]): Maximum bounding box area in pixels (inclusive).
                                   If None, no maximum constraint is applied.
        
    Returns:
        Detections: New Detections object containing only detections within size range.
    
    Example:
        >>> # Remove very small noise detections
        >>> filtered = detections.filter_by_size(min_area=100)
        >>> 
        >>> # Remove very large detections (likely false positives)
        >>> filtered = detections.filter_by_size(max_area=50000)
        >>> 
        >>> # Keep medium-sized objects only
        >>> medium = detections.filter_by_size(min_area=1000, max_area=10000)
    
    Notes:
        - Detections without bounding boxes are excluded
        - Area calculated as (width * height) from XYXY coordinates
        - Useful for removing noise (small) and false positives (large)
    """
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
    """
    Filter detections by individual width and height constraints.
    
    Provides fine-grained control over detection dimensions, useful for filtering
    objects based on expected physical dimensions or removing artifacts.
    
    Args:
        min_width (Optional[float]): Minimum bounding box width in pixels (inclusive).
        max_width (Optional[float]): Maximum bounding box width in pixels (inclusive).
        min_height (Optional[float]): Minimum bounding box height in pixels (inclusive).
        max_height (Optional[float]): Maximum bounding box height in pixels (inclusive).
        
    Returns:
        Detections: New Detections object containing only detections within dimension constraints.
    
    Example:
        >>> # Filter for tall, narrow objects (people)
        >>> people = detections.filter_by_dimensions(min_height=100, max_width=80)
        >>> 
        >>> # Remove extremely wide detections (likely errors)
        >>> cleaned = detections.filter_by_dimensions(max_width=500)
        >>> 
        >>> # Keep medium-sized rectangular objects
        >>> medium = detections.filter_by_dimensions(
        ...     min_width=50, max_width=200, min_height=100, max_height=300
        ... )
    
    Notes:
        - More specific than filter_by_size for shape-based filtering
        - Useful for filtering based on expected object proportions
        - All constraints are inclusive (detection must satisfy ALL provided limits)
    """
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
    """
    Filter detections by bounding box aspect ratio (width/height).
    
    Useful for filtering objects based on their shape characteristics, such as
    identifying square objects, wide banners, or tall structures.
    
    Args:
        min_ratio (Optional[float]): Minimum aspect ratio (width/height) (inclusive).
                                    Values > 1.0 favor wide objects.
        max_ratio (Optional[float]): Maximum aspect ratio (width/height) (inclusive).
                                    Values < 1.0 favor tall objects.
        
    Returns:
        Detections: New Detections object containing only detections within aspect ratio range.
    
    Example:
        >>> # Keep square-ish objects only
        >>> squares = detections.filter_by_aspect_ratio(min_ratio=0.8, max_ratio=1.2)
        >>> 
        >>> # Keep only wide objects (banners, signs)
        >>> wide_objects = detections.filter_by_aspect_ratio(min_ratio=2.0)
        >>> 
        >>> # Keep only tall objects (people, poles)
        >>> tall_objects = detections.filter_by_aspect_ratio(max_ratio=0.5)
        >>> 
        >>> # Filter for typical car aspect ratios
        >>> cars = detections.filter_by_aspect_ratio(min_ratio=1.5, max_ratio=2.5)
    
    Notes:
        - Aspect ratio = width / height (wider objects have higher ratios)
        - Detections with zero height are excluded to avoid division by zero
        - Useful for shape-based object classification and noise removal
    """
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
    """
    Filter detections based on zone intersection status.
    
    Enables spatial filtering by including or excluding detections that intersect
    with specified zones. Requires prior zone assignment via update_zones().
    
    Args:
        zone_ids (Union[str, int, List[Union[str, int]]]): Single zone ID or list of zone IDs
                                                          to filter by. Supports both string
                                                          names and numeric IDs.
        exclude (bool): If True, exclude detections in specified zones.
                       If False, include only detections in specified zones.
                       Default is False.
        
    Returns:
        Detections: New Detections object with zone-based filtering applied.
    
    Example:
        >>> # Setup zones and update detections
        >>> zone_manager = pf.zones.ZoneManager()
        >>> detections = detections.update_zones(zone_manager)
        >>> 
        >>> # Keep only detections in parking areas
        >>> parking = detections.filter_by_zones(["parking_1", "parking_2"])
        >>> 
        >>> # Exclude detections from restricted areas
        >>> allowed = detections.filter_by_zones(["restricted", "private"], exclude=True)
        >>> 
        >>> # Filter by numeric zone IDs
        >>> zone_1_only = detections.filter_by_zones(1)
    
    Notes:
        - Requires zone information to be populated via update_zones() first
        - Detections without zone information are included only when exclude=True
        - Supports both inclusive and exclusive zone filtering
        - Zone IDs can be strings or integers depending on zone configuration
    """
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


def filter_by_position(self, region: str, margin_percent: float = 0.1, 
                       frame_width: Optional[int] = None, frame_height: Optional[int] = None) -> 'Detections':
    """
    Filter detections by their position within the frame.
    
    Enables spatial filtering based on detection center position relative to frame
    regions. Useful for focusing on specific areas of interest or excluding edge artifacts.
    
    Args:
        region (str): Target region to filter by. Options: "center", "edge", "top", 
                     "bottom", "left", "right", "corners".
        margin_percent (float): Margin as percentage of frame size. Range: [0.0, 0.5].
                               Default is 0.1 (10% margin).
        frame_width (Optional[int]): Frame width in pixels. Required for filtering.
        frame_height (Optional[int]): Frame height in pixels. Required for filtering.
        
    Returns:
        Detections: New Detections object containing only detections in specified region.
    
    Raises:
        ValueError: If frame dimensions are not provided or region is invalid.
    
    Example:
        >>> # Keep only detections in center 80% of frame
        >>> center_detections = detections.filter_by_position(
        ...     "center", margin_percent=0.1, frame_width=1920, frame_height=1080
        ... )
        >>> 
        >>> # Find objects near frame edges (security monitoring)
        >>> edge_objects = detections.filter_by_position(
        ...     "edge", margin_percent=0.05, frame_width=1920, frame_height=1080
        ... )
        >>> 
        >>> # Focus on objects in top region (sky, signs)
        >>> top_objects = detections.filter_by_position(
        ...     "top", margin_percent=0.3, frame_width=1920, frame_height=1080
        ... )
    
    Notes:
        - Uses detection center point for position determination
        - Margin percentage is automatically clamped to [0.0, 0.5] range
        - "corners" region requires objects to be near BOTH horizontal AND vertical edges
        - Useful for region-of-interest analysis and edge artifact removal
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
    """
    Filter detections by size relative to total frame area.
    
    Provides scale-invariant filtering based on detection size as percentage of
    total frame area. More robust than absolute size filtering across different
    resolution inputs.
    
    Args:
        min_percent (Optional[float]): Minimum size as percentage of frame area.
                                      Range: [0.0, 1.0]. If None, no minimum constraint.
        max_percent (Optional[float]): Maximum size as percentage of frame area.
                                      Range: [0.0, 1.0]. If None, no maximum constraint.
        frame_width (Optional[int]): Frame width in pixels. Required for calculation.
        frame_height (Optional[int]): Frame height in pixels. Required for calculation.
        
    Returns:
        Detections: New Detections object containing only detections within relative size range.
    
    Raises:
        ValueError: If frame dimensions are not provided.
    
    Example:
        >>> # Remove tiny noise detections (< 0.01% of frame)
        >>> cleaned = detections.filter_by_relative_size(
        ...     min_percent=0.0001, frame_width=1920, frame_height=1080
        ... )
        >>> 
        >>> # Keep medium-sized objects (0.1% to 20% of frame)
        >>> medium_objects = detections.filter_by_relative_size(
        ...     min_percent=0.001, max_percent=0.2, frame_width=1920, frame_height=1080
        ... )
        >>> 
        >>> # Remove objects that dominate the frame (> 50%)
        >>> reasonable_size = detections.filter_by_relative_size(
        ...     max_percent=0.5, frame_width=1920, frame_height=1080
        ... )
    
    Notes:
        - Scale-invariant filtering works across different image resolutions
        - Percentage calculated as (detection_area / frame_area)
        - Useful for removing both noise artifacts and unrealistic large detections
    """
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
    """
    Filter detections by their tracking duration.
    
    Args:
        min_seconds (Optional[float]): Minimum tracking duration in seconds (inclusive).
                                      If None, no minimum constraint is applied.
        max_seconds (Optional[float]): Maximum tracking duration in seconds (inclusive).
                                      If None, no maximum constraint is applied.
        
    Returns:
        Detections: New Detections object containing only detections within duration range.
    
    Example:
        >>> # Keep only persistent objects (tracked for at least 5 seconds)
        >>> persistent = detections.filter_by_tracking_duration(min_seconds=5.0)
        >>> 
        >>> # Find short-term detections (tracked 2-10 seconds)
        >>> short_term = detections.filter_by_tracking_duration(
        ...     min_seconds=2.0, max_seconds=10.0
        ... )
        >>> 
        >>> # Remove very brief detections (< 1 second, likely noise)
        >>> stable = detections.filter_by_tracking_duration(min_seconds=1.0)
    
    Notes:
        - Requires total_time field to be populated in Detection objects
        - Useful for filtering out transient false positives
        - Duration measured from first detection to current frame
    """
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
    """
    Filter detections by when they were first observed.
    
    Args:
        start_time (Optional[float]): Earliest first seen time (inclusive), in seconds as
                                     ``TimeTracker`` writes it: from the start of the video
                                     with ``fps``, a Unix timestamp without it.
        end_time (Optional[float]): Latest first seen time (inclusive).
        
    Returns:
        Detections: New Detections object containing only detections first seen within time range.
    
    Example:
        >>> # With TimeTracker(fps=video.fps): objects that appeared in the first 10 seconds
        >>> early_objects = detections.filter_by_first_seen_time(end_time=10)
        >>>
        >>> # Objects that appeared after the first minute
        >>> recent_objects = detections.filter_by_first_seen_time(start_time=60)
    
    Notes:
        - Requires first_seen_time field to be populated in Detection objects
        - Detections with None first_seen_time are excluded
        - Useful for temporal analysis and event-based filtering
    """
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
    """
    Filter detections based on tracking status.
    
    Args:
        require_tracker_id (bool): If True, keep only objects with tracker IDs.
                                  If False, keep only objects without tracker IDs.
                                  Default is True.
        
    Returns:
        Detections: New Detections object filtered by tracking status.
    
    Example:
        >>> # Keep only successfully tracked objects
        >>> tracked_only = detections.filter_tracked_objects(require_tracker_id=True)
        >>> 
        >>> # Get newly detected objects (not yet tracked)
        >>> new_detections = detections.filter_tracked_objects(require_tracker_id=False)
        >>> 
        >>> # Analyze tracking success rate
        >>> total = len(detections)
        >>> tracked = len(detections.filter_tracked_objects(True))
        >>> print(f"Tracking rate: {tracked/total:.1%}")
    
    Notes:
        - Useful for analyzing tracking performance
        - Tracked objects have non-None tracker_id values
        - Helps separate established tracks from new detections
    """
    filtered_detections = self.__class__()
    for detection in self.detections:
        has_tracker = detection.tracker_id is not None
        
        if (require_tracker_id and has_tracker) or (not require_tracker_id and not has_tracker):
            filtered_detections.add_detection(detection.copy(share_masks=True))
            
    return filtered_detections


def remove_duplicates(
    self,
    iou_threshold: float = 0.8,
    keep: str = 'first',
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