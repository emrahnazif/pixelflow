# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/core/botsort/tracklet.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: ReID feature bank removed.
# ------------------------------------------------------------------------

from __future__ import annotations

import numpy as np

from pixelflow.tracker.utils.cmc import CMC
from pixelflow.tracker.utils.predict_timing import FIXED_RATE_TIMING, PredictTiming
from pixelflow.tracker.utils.scale_aware_tracklet import ScaleAwareNoiseTracklet
from pixelflow.tracker.utils.state_representations import BaseStateEstimator, XCYCWHStateEstimator

class BoTSORTTracklet(ScaleAwareNoiseTracklet):
    """Tracklet for `BoTSORT` / `CBIoU` with scale-aware noise, clamped box size, and CMC warping."""

    def __init__(
        self,
        initial_bbox: np.ndarray,
        state_estimator_class: type[BaseStateEstimator] = XCYCWHStateEstimator,
    ) -> None:
        super().__init__(initial_bbox, state_estimator_class)
        self._configure_initial_noise(initial_bbox)
        # Count initial bbox as first successful update so that
        # number_of_successful_updates starts at 1.
        self.number_of_successful_updates = 1

    def update(self, bbox: np.ndarray) -> None:
        """Update Kalman state with a matched XYXY `bbox`."""
        self._refresh_measurement_noise_from_state()
        self.state_estimator.update(bbox)
        self._clamp_state_bbox()
        self.time_since_update = 0
        self.time_since_update_seconds = 0.0
        self.number_of_successful_updates += 1

    def predict(self, timing: PredictTiming = FIXED_RATE_TIMING) -> np.ndarray:
        """Predict next XYXY bbox and advance miss clocks."""
        self._refresh_process_noise_from_state()
        self.state_estimator.predict(timing.frame_step, timing.frame_rate)
        self._clamp_state_bbox()
        self._advance_miss_clocks(timing)
        return self.state_estimator.state_to_bbox()

    def get_state_bbox(self) -> np.ndarray:
        return self.state_estimator.state_to_bbox()

    def apply_cmc(self, affine_mtx: np.ndarray | None) -> None:
        """Apply a `(2, 3)` affine camera-motion transform in-place (no-op when `None`)."""
        CMC.apply_batch(affine_mtx, [self])
