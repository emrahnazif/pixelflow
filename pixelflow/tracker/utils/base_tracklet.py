# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/utils/base_tracklet.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: import paths only.
# ------------------------------------------------------------------------

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from pixelflow.tracker.utils.predict_timing import FIXED_RATE_TIMING, PredictTiming
from pixelflow.tracker.utils.state_representations import BaseStateEstimator


class BaseTracklet(ABC):
    """Abstract base class for tracker-specific tracklets."""

    def __init__(self, bbox: np.ndarray, state_estimator_class: type[BaseStateEstimator]) -> None:
        self.age = 0
        self.state_estimator: BaseStateEstimator = state_estimator_class(bbox)

        self.tracker_id = -1
        self.time_since_update = 0
        self.time_since_update_seconds: float = 0.0
        self.number_of_successful_consecutive_updates = 0

    @abstractmethod
    def update(self, bbox: np.ndarray) -> None:
        """Update tracklet state with a matched `[x1, y1, x2, y2]` detection (`None` not accepted)."""
        pass

    def _advance_miss_clocks(self, timing: PredictTiming) -> None:
        self.time_since_update += 1
        if timing.elapsed_seconds is not None:
            self.time_since_update_seconds += timing.elapsed_seconds
        else:
            self.time_since_update_seconds = 0.0
        self.age += 1

    @staticmethod
    def within_lost_track_budget(
        tracklet: BaseTracklet,
        *,
        maximum_frames_without_update: int,
        maximum_time_without_update: float | None = None,
    ) -> bool:
        """Return whether `tracklet` is within its lost-track budget (seconds if set, else frames)."""
        if maximum_time_without_update is not None:
            return tracklet.time_since_update_seconds <= maximum_time_without_update
        return tracklet.time_since_update <= maximum_frames_without_update

    @abstractmethod
    def predict(self, timing: PredictTiming = FIXED_RATE_TIMING) -> np.ndarray:
        """Propagate Kalman state, increment miss/age counters, and return predicted `[x1, y1, x2, y2]`."""
        pass

    @abstractmethod
    def get_state_bbox(self) -> np.ndarray:
        """Return the current `[x1, y1, x2, y2]` estimate from the filter state."""
        pass
