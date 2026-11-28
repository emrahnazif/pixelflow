# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/core/base.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: PixelFlow Detections in and out; CLI registry and tuning search space removed;
#   tracker IDs start at 1.
# ------------------------------------------------------------------------

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from pixelflow.detections import Detection, Detections
from pixelflow.tracker.utils.base_tracklet import BaseTracklet
from pixelflow.tracker.utils.predict_timing import PredictTiming


class TrackletProtocol(Protocol):
    """Contract every tracklet in ``BaseTracker.tracks`` must satisfy."""

    tracker_id: int

    def get_state_bbox(self) -> np.ndarray: ...


class BaseTracker(ABC):
    """Abstract base class for multi-object trackers (`tracker_id` starts at 1; unconfirmed tracks yield `None`)."""

    tracks: list[Any]
    maximum_frames_without_update: int
    maximum_time_without_update: float | None
    _next_track_id: int

    @staticmethod
    def _compute_maximum_frames_without_update(
        lost_track_buffer: int,
        frame_rate: float | None,
    ) -> int:
        if lost_track_buffer < 0:
            raise ValueError("lost_track_buffer must be greater than or equal to 0")
        frame_rate = BaseTracker._frame_rate_or_default(frame_rate)
        if not math.isfinite(frame_rate) or frame_rate <= 0:
            raise ValueError("frame_rate must be a finite positive value")
        if lost_track_buffer == 0:
            return 0
        scaled = frame_rate / 30.0 * lost_track_buffer
        if not math.isfinite(scaled):
            raise ValueError("Scaled lost_track_buffer overflows: frame_rate / 30.0 * lost_track_buffer must be finite")
        return max(1, math.ceil(scaled))

    _frame_rate: float = 1.0
    _last_timestamp: float | None = None

    @staticmethod
    def _frame_rate_or_default(frame_rate: float | None) -> float:
        return 30.0 if frame_rate is None else frame_rate

    def _init_timestamp_state(self, frame_rate: float | None) -> None:
        self._frame_rate = self._frame_rate_or_default(frame_rate)
        self._last_timestamp = None

    @staticmethod
    def _to_arrays(detections: Detections) -> tuple[np.ndarray, np.ndarray]:
        if not isinstance(detections, Detections):
            raise TypeError(f"update() takes a pixelflow Detections, got {type(detections).__name__}")
        if any(d.bbox is None for d in detections):
            raise ValueError("every detection needs a bbox to be tracked")
        boxes = np.array([d.bbox for d in detections], dtype=np.float64).reshape(-1, 4)
        confidences = np.array(
            [1.0 if d.confidence is None else d.confidence for d in detections], dtype=np.float64
        )
        return boxes, confidences

    @staticmethod
    def _result(
        detections: Detections,
        det_indices: Sequence[int] = (),
        tracker_ids: Sequence[int] = (),
    ) -> Detections:
        ids = dict(zip((int(i) for i in det_indices), (int(t) for t in tracker_ids)))
        result = Detections()
        for i, detection in enumerate(detections):
            copy = detection.copy(share_masks=True)
            track_id = ids.get(i, -1)
            copy.tracker_id = None if track_id == -1 else track_id
            result.add_detection(copy)
        return result

    def _warn_if_frame_unused(self, frame: np.ndarray | None) -> None:
        if frame is not None:
            warnings.warn(
                f"{type(self).__name__}.update() received a frame argument but does not use it.",
                UserWarning,
                stacklevel=3,
            )

    def _predict_timing(self, timestamp: float | None) -> PredictTiming:
        if timestamp is None:
            self._last_timestamp = None
            return PredictTiming(frame_step=1.0, elapsed_seconds=None)

        if not np.isfinite(timestamp):
            warnings.warn(
                f"{type(self).__name__}: timestamp {timestamp!r} is not finite; skipping update.",
                UserWarning,
                stacklevel=3,
            )
            return PredictTiming(frame_step=0.0, elapsed_seconds=None, skip_update=True)

        last = self._last_timestamp

        if last is None:
            # Bootstrap: no prior timestamp, so we cannot compute t - t_prev.
            # Use one nominal frame period (1 / frame_rate) so the first Kalman
            # step is frame_step=1.0 — matching fixed-rate behaviour rather than
            # using the absolute timestamp value (e.g. 37.2 s would break tuning).
            self._last_timestamp = timestamp
            elapsed = 1.0 / self._frame_rate
            return PredictTiming(
                frame_step=elapsed * self._frame_rate,
                elapsed_seconds=elapsed,
                frame_rate=self._frame_rate,
            )

        if timestamp < last:
            warnings.warn(
                f"{type(self).__name__}: timestamp {timestamp} is earlier than the "
                f"previous timestamp {last}. Skipping update; pass capture times in "
                "non-decreasing order.",
                UserWarning,
                stacklevel=3,
            )
            return PredictTiming(frame_step=0.0, elapsed_seconds=None, skip_update=True)

        if timestamp == last:
            warnings.warn(
                f"{type(self).__name__}: duplicate timestamp {timestamp}; skipping predict for this step.",
                UserWarning,
                stacklevel=3,
            )
            return PredictTiming(frame_step=0.0, elapsed_seconds=0.0)

        elapsed = timestamp - last
        self._last_timestamp = timestamp
        return PredictTiming(
            frame_step=elapsed * self._frame_rate,
            elapsed_seconds=elapsed,
            frame_rate=self._frame_rate,
        )

    def _predict_tracklets(
        self,
        tracklets: Sequence[BaseTracklet],
        timing: PredictTiming,
        *,
        return_predictions: bool = False,
    ) -> dict[BaseTracklet, np.ndarray]:
        if timing.skip_predict:
            return {}
        if return_predictions:
            return {tracklet: tracklet.predict(timing) for tracklet in tracklets}
        for tracklet in tracklets:
            tracklet.predict(timing)
        return {}

    def _lost_track_time_budget(
        self,
        timing: PredictTiming,
        seconds_budget: float | None,
    ) -> float | None:
        return seconds_budget if timing.uses_elapsed_time else None

    def _prune_lost_tracks(self, timing: PredictTiming) -> None:
        budget = self._lost_track_time_budget(timing, self.maximum_time_without_update)
        if budget is None:
            return
        self.tracks = [
            t
            for t in self.tracks
            if BaseTracklet.within_lost_track_budget(
                t,
                maximum_frames_without_update=self.maximum_frames_without_update,
                maximum_time_without_update=budget,
            )
        ]

    @abstractmethod
    def update(
        self,
        detections: Detections,
        frame: np.ndarray | None = None,
        timestamp: float | None = None,
    ) -> Detections:
        """Associate `detections` with active tracks and return a copy with `tracker_id` populated.

        Pass `timestamp` (non-decreasing seconds) for variable-FPS prediction and pruning;
        unmatched or unconfirmed detections get `tracker_id=None`.
        """

    @abstractmethod
    def reset(self) -> None:
        """Clear all active tracks, timestamp state, and reset ID allocation to 1."""

    def _reset_id_allocator(self) -> None:
        self._next_track_id = 1

    def _allocate_tracker_id(self) -> int:
        next_track_id = self._next_track_id
        self._next_track_id = next_track_id + 1
        return next_track_id

    @property
    def tracked_objects(self) -> Detections:
        """Confirmed alive tracks (including currently occluded ones) with Kalman-predicted `bbox` and `tracker_id`."""
        result = Detections()
        for tracklet in self.tracks:
            if tracklet.tracker_id != -1:
                bbox = [float(v) for v in tracklet.get_state_bbox()]
                result.add_detection(Detection(bbox=bbox, tracker_id=tracklet.tracker_id))
        return result
