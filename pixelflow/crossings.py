from __future__ import annotations

from collections import Counter, defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from .strategies import POINT_STRATEGIES, get_anchor_position


def _validate_point_anchor(anchor: str) -> str:
    if not isinstance(anchor, str) or anchor not in POINT_STRATEGIES:
        raise ValueError(
            f"A crossing tests one point of each box; triggering_anchor must be one of "
            f"{', '.join(sorted(POINT_STRATEGIES))}, got {anchor!r}"
        )
    return anchor


class Crossing:
    """Directional line-crossing counter for tracked detections.

    Requires `tracker_id` on detections. Moving from the negative to positive side
    of `(start -> end)` counts as `'in'`, and the opposite as `'out'`.
    """

    # Trackers confirm their first tracks within a few frames (ByteTrack 2, SORT 3).
    _TRACKER_ID_GRACE_FRAMES = 10

    def __init__(
        self,
        start: Tuple[float, float],
        end: Tuple[float, float],
        line_id: Union[int, str] = 0,
        name: str = "",
        color: Optional[Tuple[int, int, int]] = None,
        triggering_anchor: str = "center",
        minimum_crossing_threshold: int = 1,
        boundary_margin: float = 50.0,
        debounce_time: int = 30,
        minimum_distance: float = 10.0,
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.start = start
        self.end = end
        self.line_id = line_id
        self.name = name or f"Crossing {line_id}"
        self.color = color or self._generate_color(line_id)
        self.boundary_margin = max(0.0, boundary_margin)
        self.debounce_time = max(0, debounce_time)
        self.minimum_distance = max(0.0, minimum_distance)
        self.metadata = metadata or {}
        
        # Temporal consistency tracking
        self.last_crossing_time: Dict[int, int] = {}  # tracker_id -> frame_count
        self.tracker_positions: Dict[int, List[Tuple[float, float]]] = defaultdict(list)  # For distance tracking
        self.frame_count = 0
        # A tracker gives no ids on its first frames, so only warn about missing ids once
        # no detection has had one for a while. False once ids were seen or the warning given.
        self._check_tracker_ids = True
        
        triggering_anchor = _validate_point_anchor(triggering_anchor)
        
        self.minimum_crossing_threshold = max(1, minimum_crossing_threshold)
        
        # Crossing history for stability
        self.crossing_history_length = max(2, minimum_crossing_threshold + 1)
        
        # Store configuration for simplified system
        self.triggering_anchor = triggering_anchor
        
        # Single anchor history (existing behavior)
        self.crossing_state_history: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=self.crossing_history_length)
        )
        
        # Counting
        self._in_count_per_class: Counter = Counter()
        self._out_count_per_class: Counter = Counter()
        self.class_id_to_name: Dict[int, str] = {}
        
        # Calculate line vector and perpendicular for side detection
        self._calculate_line_geometry()
    
    def _generate_color(self, line_id) -> Tuple[int, int, int]:
        from .colors import _color_for_id
        return _color_for_id(line_id)

    def _calculate_line_geometry(self):
        self.dx = self.end[0] - self.start[0]
        self.dy = self.end[1] - self.start[1]

        # Line equation: ax + by + c = 0
        # For line from (x1,y1) to (x2,y2): (y2-y1)x - (x2-x1)y + (x2-x1)y1 - (y2-y1)x1 = 0
        self.a = self.dy
        self.b = -self.dx
        self.c = self.dx * self.start[1] - self.dy * self.start[0]

    @property
    def in_count(self) -> int:
        return sum(self._in_count_per_class.values())

    @property
    def out_count(self) -> int:
        return sum(self._out_count_per_class.values())

    @property
    def in_count_per_class(self) -> Dict[int, int]:
        return dict(self._in_count_per_class)

    @property
    def out_count_per_class(self) -> Dict[int, int]:
        return dict(self._out_count_per_class)

    def _point_side_of_line(self, point: Tuple[float, float]) -> int:
        x, y = point
        value = self.a * x + self.b * y + self.c
        if value > 0:
            return 1
        elif value < 0:
            return -1
        else:
            return 0

    def _is_point_near_line_segment(self, point: Tuple[float, float], margin: Optional[float] = None) -> bool:
        if margin is None:
            margin = self.boundary_margin
        x, y = point
        x1, y1 = self.start
        x2, y2 = self.end

        # Calculate the parameter t for the closest point on the line
        # Using parametric form: P(t) = start + t * (end - start)
        line_length_sq = self.dx * self.dx + self.dy * self.dy

        if line_length_sq == 0:
            # Start and end are the same point
            dist_sq = (x - x1) ** 2 + (y - y1) ** 2
            return dist_sq <= margin * margin

        # Calculate t parameter for projection of point onto line
        t = ((x - x1) * self.dx + (y - y1) * self.dy) / line_length_sq

        # Check if projection falls within segment bounds (with margin)
        margin_ratio = margin / (line_length_sq ** 0.5)
        return -margin_ratio <= t <= 1.0 + margin_ratio

    def trigger(self, detections, strategy: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate tracked `detections` for line crossings and return `(crossed_in, crossed_out)` boolean arrays.

        Pass a point `strategy` name to override `self.triggering_anchor` for this frame.
        """
        # Validate override strategy if provided
        if strategy is not None:
            strategy = _validate_point_anchor(strategy)
        
        # Increment frame counter for temporal tracking
        self.frame_count += 1
        n_detections = len(detections.detections)
        crossed_in = np.full(n_detections, False)
        crossed_out = np.full(n_detections, False)
        
        if n_detections == 0:
            return crossed_in, crossed_out
        
        # Process each detection
        predictions = detections.detections
        
        # Check if any detections have tracker IDs (for debugging)
        if self._check_tracker_ids:
            if any(pred.tracker_id is not None for pred in predictions):
                self._check_tracker_ids = False
            elif self.frame_count > self._TRACKER_ID_GRACE_FRAMES:
                import warnings
                warnings.warn(
                    f"Crossing '{self.name}' (ID: {self.line_id}): no detection has had a tracker_id "
                    f"in {self.frame_count} frames. Crossings require tracker_id for temporal consistency. "
                    "Make sure to use results = tracker.update(results) before crossings.update(results).",
                    UserWarning,
                    stacklevel=3
                )
                self._check_tracker_ids = False

        for i, prediction in enumerate(predictions):
            # Skip if no tracker_id
            if prediction.tracker_id is None:
                continue
            
            # Skip if no bbox
            if prediction.bbox is None:
                continue
            
            # Get tracker ID early for use in boundary checking
            tracker_id = prediction.tracker_id
            
            # Use override strategy or crossing's own strategy
            detection_strategy = strategy if strategy is not None else self.triggering_anchor
            # Single anchor (existing behavior)
            point = get_anchor_position(prediction.bbox, detection_strategy)
            
            # First check if the point is near the line segment
            # This prevents counting objects that pass beside the line
            if not self._is_point_near_line_segment(point):
                # Clear history for trackers that move away from the line
                if tracker_id in self.crossing_state_history:
                    self.crossing_state_history[tracker_id].clear()
                if tracker_id in self.tracker_positions:
                    self.tracker_positions[tracker_id].clear()
                continue

            # Record position while tracking near the line so minimum_distance has
            # trajectory history before the crossing frame (including first crossings).
            if self.minimum_distance > 0:
                positions = self.tracker_positions[tracker_id]
                positions.append(point)
                if len(positions) > 10:
                    positions.pop(0)
            
            side = self._point_side_of_line(point)
            
            if side == 0:  # Point is exactly on the line, skip
                continue
            
            # Determine position: True for left side, False for right side
            tracker_state = side > 0
        

            # Update crossing history
            class_id = prediction.class_id if prediction.class_id is not None else -1
            
            # Store class name mapping
            if hasattr(prediction, 'class_name') and prediction.class_name:
                self.class_id_to_name[class_id] = prediction.class_name
            elif class_id not in self.class_id_to_name:
                self.class_id_to_name[class_id] = str(class_id)
            
            crossing_history = self.crossing_state_history[tracker_id]
            
            crossing_history.append(tracker_state)
            
            # Check if we have enough history
            if len(crossing_history) < self.crossing_history_length:
                continue
            
            # Check if object crossed the line
            oldest_state = crossing_history[0]
            newest_state = crossing_history[-1]
            
            # Only trigger if oldest state appears exactly once
            if crossing_history.count(oldest_state) > 1:
                continue
            
            # Must have different states to be a crossing
            if oldest_state == newest_state:
                continue
            
            current_point = point
            
            # Validate temporal consistency before counting
            if not self._validate_crossing_timing(tracker_id):
                continue
                
            # Validate minimum distance if enabled
            if not self._validate_minimum_distance(tracker_id, current_point):
                continue
            
            # Crossing detected - use newest state to determine direction
            if newest_state:  # Moved from right to left (in)
                self._in_count_per_class[class_id] += 1
                crossed_in[i] = True
                self.last_crossing_time[tracker_id] = self.frame_count
            else:  # Moved from left to right (out)
                self._out_count_per_class[class_id] += 1
                crossed_out[i] = True
                self.last_crossing_time[tracker_id] = self.frame_count
        
        return crossed_in, crossed_out
    
    def _validate_crossing_timing(self, tracker_id: int) -> bool:
        if self.debounce_time <= 0:
            return True  # No debouncing

        if tracker_id not in self.last_crossing_time:
            return True  # First crossing for this tracker

        frames_since_last = self.frame_count - self.last_crossing_time[tracker_id]
        return frames_since_last >= self.debounce_time

    def _validate_minimum_distance(self, tracker_id: int, current_point: Tuple[float, float]) -> bool:
        if self.minimum_distance <= 0:
            return True  # No distance requirement

        positions = self.tracker_positions[tracker_id]
        if not positions or positions[-1] != current_point:
            positions.append(current_point)
            # Keep only last few positions to avoid memory issues
            if len(positions) > 10:
                positions.pop(0)

        if len(positions) < 2:
            return True  # Need at least 2 positions to calculate distance

        # Calculate total distance traveled
        total_distance = 0.0
        for i in range(1, len(positions)):
            prev_x, prev_y = positions[i-1]
            curr_x, curr_y = positions[i]
            distance = ((curr_x - prev_x) ** 2 + (curr_y - prev_y) ** 2) ** 0.5
            total_distance += distance

        return total_distance >= self.minimum_distance

    def reset_counts(self) -> None:
        """Clear all crossing counts, per-class stats, and per-tracker history."""
        self._in_count_per_class.clear()
        self._out_count_per_class.clear()

        self.crossing_state_history.clear()

        self.class_id_to_name.clear()

        # Reset temporal consistency tracking
        self.last_crossing_time.clear()
        self.tracker_positions.clear()
        self.frame_count = 0


class Crossings:
    """Manager for multiple `Crossing` lines that updates `Detections` with crossing events."""

    def __init__(self) -> None:
        self.crossings: List[Crossing] = []
        self._crossing_dict: Dict[Union[int, str], Crossing] = {}

    def add_crossing(
        self,
        start: Tuple[float, float],
        end: Tuple[float, float],
        line_id: Optional[Union[int, str]] = None,
        name: str = "",
        color: Optional[Tuple[int, int, int]] = None,
        triggering_anchor: str = "center",
        minimum_crossing_threshold: int = 1,
        boundary_margin: float = 50.0,
        debounce_time: int = 30,
        minimum_distance: float = 10.0,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Crossing:
        """Create and register a `Crossing`; auto-assigns an integer `line_id` when omitted.

        Raises `ValueError` if `line_id` already exists or `triggering_anchor` is invalid.
        """
        # Auto-generate line_id if not provided
        if line_id is None:
            line_id = len(self.crossings)
            while line_id in self._crossing_dict:
                line_id += 1
        
        # Check for duplicate line_id
        if line_id in self._crossing_dict:
            raise ValueError(f"Crossing with ID {line_id} already exists")
        
        # Create crossing
        crossing = Crossing(
            start=start,
            end=end,
            line_id=line_id,
            name=name,
            color=color,
            triggering_anchor=triggering_anchor,
            minimum_crossing_threshold=minimum_crossing_threshold,
            boundary_margin=boundary_margin,
            debounce_time=debounce_time,
            minimum_distance=minimum_distance,
            metadata=metadata
        )
        
        # Add to manager
        self.crossings.append(crossing)
        self._crossing_dict[line_id] = crossing
        
        return crossing
    
    def remove_crossing(self, line_id: Union[int, str]) -> None:
        """Remove a crossing by ID (no-op if not present)."""
        if line_id in self._crossing_dict:
            crossing = self._crossing_dict.pop(line_id)
            self.crossings.remove(crossing)

    def get_crossing(self, line_id: Union[int, str]) -> Optional[Crossing]:
        """Return the `Crossing` with `line_id`, or `None` if not found."""
        return self._crossing_dict.get(line_id)

    def update(self, results, strategy: Optional[str] = None):
        """Evaluate tracked `results` against all lines, replacing each detection's `line_crossings` in-place.

        Pass a point `strategy` name to override every line's `triggering_anchor` for this call.
        """
        # Validate override strategy if provided
        if strategy is not None:
            strategy = _validate_point_anchor(strategy)

        # Reset per-frame crossing events before evaluating lines so repeated calls
        # do not accumulate duplicate events on the same Detection objects.
        for detection in results.detections:
            detection.line_crossings = []

        for crossing in self.crossings:
            crossed_in, crossed_out = crossing.trigger(results, strategy)
            
            # Update detections with crossing info
            for i, detection in enumerate(results.detections):
                if crossed_in[i]:
                    detection.line_crossings.append({
                        'line_id': crossing.line_id,
                        'line_name': crossing.name,
                        'direction': 'in'
                    })
                elif crossed_out[i]:
                    detection.line_crossings.append({
                        'line_id': crossing.line_id,
                        'line_name': crossing.name,
                        'direction': 'out'
                    })
        
        return results
    
    def get_crossing_counts(self) -> Dict[Union[int, str], Dict[str, Any]]:
        """Return per-line dicts with `name`, `in_count`, `out_count`, and per-class breakdowns."""
        counts = {}
        for crossing in self.crossings:
            counts[crossing.line_id] = {
                'name': crossing.name,
                'in_count': crossing.in_count,
                'out_count': crossing.out_count,
                'in_count_per_class': crossing.in_count_per_class,
                'out_count_per_class': crossing.out_count_per_class
            }
        return counts

    def reset_all_counts(self) -> None:
        """Reset statistics and tracking history on every managed crossing."""
        for crossing in self.crossings:
            crossing.reset_counts()

    def clear_crossings(self) -> None:
        """Remove all crossings from the manager."""
        self.crossings.clear()
        self._crossing_dict.clear()