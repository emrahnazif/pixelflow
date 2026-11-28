"""Time tracking utilities for tracked detections, zone dwell time, and line crossings."""

import time
import warnings
from typing import Any, Dict, List, Optional
import numpy as np


class TimeTracker:
    """Track time in view, continuous zone dwell time, and time since line crossings.

    Pass `fps` for frame-based video timing; leave `fps=None` for wall-clock timing
    on live streams.
    """

    # Trackers confirm their first tracks within a few frames (ByteTrack 2, SORT 3).
    _TRACKER_ID_GRACE_FRAMES = 10

    def __init__(self, fps: Optional[float] = None):
        if fps is not None and fps <= 0:
            raise ValueError(f"FPS must be positive, got {fps}")

        self.fps = fps
        self.frame_count = 0
        self._check_tracker_ids = True
        self._updates_without_ids = 0
        self.first_seen: Dict[int, float] = {}
        self.last_seen: Dict[int, float] = {}
        self.zone_times: Dict[tuple, float] = {}       # (tracker_id, zone_id) -> entry_time
        self.line_cross_times: Dict[tuple, float] = {} # (tracker_id, line_id, direction) -> cross_time

        if fps is None:
            self.use_clock = True
            self.get_current_time = time.time
        else:
            self.use_clock = False
            # Seconds from the start of the video: frame 1 is 0.0.
            self.get_current_time = lambda: (self.frame_count - 1) / self.fps

    def update(self, detections):
        """Stamp `first_seen_time` and `total_time` on each tracked detection in place.

        Also updates zone dwell times (resetting when an object leaves a zone) and
        records line crossing timestamps.
        """
        if not self.use_clock:
            self.frame_count += 1

        if self._check_tracker_ids and len(detections) > 0:
            if any(d.tracker_id is not None for d in detections):
                self._check_tracker_ids = False
            else:
                self._updates_without_ids += 1
                if self._updates_without_ids > self._TRACKER_ID_GRACE_FRAMES:
                    warnings.warn(
                        f"TimeTracker: no detection has had a tracker_id in "
                        f"{self._updates_without_ids} frames. TimeTracker requires "
                        "tracker_id to measure duration across frames. Make sure to use "
                        "results = tracker.update(results) before timer.update(results).",
                        UserWarning,
                        stacklevel=2,
                    )
                    self._check_tracker_ids = False

        current_time = self.get_current_time()

        for detection in detections:
            if detection.tracker_id is None:
                detection.total_time = 0.0
                continue

            tid = detection.tracker_id

            if tid not in self.first_seen:
                self.first_seen[tid] = current_time
            self.last_seen[tid] = current_time

            detection.first_seen_time = self.first_seen[tid]
            detection.total_time = self._calculate_duration(self.first_seen[tid], current_time)

            # Continuous zone dwell time: drop zones the object left, start new ones.
            current_zones = set(detection.zones) if getattr(detection, "zones", None) else set()
            exited = [k for k in self.zone_times if k[0] == tid and k[1] not in current_zones]
            for key in exited:
                del self.zone_times[key]
            for zone_id in current_zones:
                self.zone_times.setdefault((tid, zone_id), current_time)

            # Record most recent crossing time for each (tracker_id, line_id, direction).
            if getattr(detection, "line_crossings", None):
                for crossing in detection.line_crossings:
                    crossing_key = (tid, crossing["line_id"], crossing["direction"])
                    self.line_cross_times[crossing_key] = current_time

        return detections

    def get_detailed_stats(self, detections) -> Dict[str, Any]:
        """Return current-frame `'total'` times, `'zones'` dwell times, and `'since_line_crossing'`."""
        current_time = self.get_current_time()

        total_times = []
        zone_times_dict: Dict[Any, List[float]] = {}
        line_times_dict: Dict[tuple, List[float]] = {}

        for detection in detections:
            if detection.tracker_id is None:
                total_times.append(0.0)
                continue

            tid = detection.tracker_id
            total_times.append(detection.total_time)

            if getattr(detection, "zones", None):
                for zone_id in detection.zones:
                    zone_key = (tid, zone_id)
                    if zone_key in self.zone_times:
                        zone_times_dict.setdefault(zone_id, []).append(
                            self._calculate_duration(self.zone_times[zone_key], current_time)
                        )

            for (t, line_id, direction), cross_time in self.line_cross_times.items():
                if t == tid:
                    result_key = (line_id, direction)
                    line_times_dict.setdefault(result_key, []).append(
                        self._calculate_duration(cross_time, current_time)
                    )

        return {
            "total": np.array(total_times),
            "zones": zone_times_dict,
            "since_line_crossing": line_times_dict,
        }

    def _calculate_duration(self, start_time: float, end_time: float) -> float:
        return round(end_time - start_time, 6)

    def reset(self, tracker_ids: Optional[List[int]] = None):
        """Clear timing state for `tracker_ids`, or all trackers when `None`."""
        if tracker_ids is None:
            self.first_seen.clear()
            self.last_seen.clear()
            self.zone_times.clear()
            self.line_cross_times.clear()
        else:
            for tid in tracker_ids:
                self.first_seen.pop(tid, None)
                self.last_seen.pop(tid, None)
                for key in [k for k in self.zone_times if k[0] == tid]:
                    del self.zone_times[key]
                for key in [k for k in self.line_cross_times if k[0] == tid]:
                    del self.line_cross_times[key]

    def get_tracker_stats(self, tracker_id: int) -> Dict[str, Any]:
        """Return total time (up to last sighting), zone dwell times, and crossing times for one ID."""
        stats: Dict[str, Any] = {
            "tracker_id": tracker_id,
            "first_seen": self.first_seen.get(tracker_id),
            "total_time": 0.0,
            "zones": {},
            "line_crossings": {},
        }

        if tracker_id in self.first_seen:
            end_time = self.last_seen.get(tracker_id, self.get_current_time())
            stats["total_time"] = self._calculate_duration(self.first_seen[tracker_id], end_time)

            for (tid, zone_id), start_time in self.zone_times.items():
                if tid == tracker_id:
                    stats["zones"][zone_id] = self._calculate_duration(start_time, end_time)

        current_time = self.get_current_time()
        for (tid, line_id, direction), cross_time in self.line_cross_times.items():
            if tid == tracker_id:
                stats["line_crossings"][f"{line_id}_{direction}"] = self._calculate_duration(
                    cross_time, current_time
                )

        return stats

    def cleanup_inactive_trackers(self, active_tracker_ids: List[int]):
        """Drop stored timing state for any tracker ID not in `active_tracker_ids`."""
        active_set = set(active_tracker_ids)
        for tid in [t for t in self.first_seen if t not in active_set]:
            del self.first_seen[tid]
        for tid in [t for t in self.last_seen if t not in active_set]:
            del self.last_seen[tid]
        for key in [k for k in self.zone_times if k[0] not in active_set]:
            del self.zone_times[key]
        for key in [k for k in self.line_cross_times if k[0] not in active_set]:
            del self.line_cross_times[key]
