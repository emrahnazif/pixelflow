# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/core/bytetrack/tracklet.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: import paths only.
# ------------------------------------------------------------------------

import numpy as np

from pixelflow.tracker.utils.base_tracklet import BaseTracklet
from pixelflow.tracker.utils.predict_timing import FIXED_RATE_TIMING, PredictTiming
from pixelflow.tracker.utils.state_representations import (
    BaseStateEstimator,
    XYXYStateEstimator,
)


class ByteTrackTracklet(BaseTracklet):
    def __init__(
        self,
        initial_bbox: np.ndarray,
        state_estimator_class: type[BaseStateEstimator] = XYXYStateEstimator,
    ) -> None:
        super().__init__(initial_bbox, state_estimator_class)
        self._configure_noise()
        # Count initial bbox as first successful update (matches original
        # ByteTrackKalmanBoxTracker behavior where hits started at 1)
        self.number_of_successful_consecutive_updates = 1

    def update(self, bbox: np.ndarray) -> None:
        """Update Kalman state with a matched XYXY `bbox`."""
        self.state_estimator.update(bbox)
        self.time_since_update = 0
        self.time_since_update_seconds = 0.0
        self.number_of_successful_consecutive_updates += 1

    def predict(self, timing: PredictTiming = FIXED_RATE_TIMING) -> np.ndarray:
        """Predict next XYXY bbox, resetting consecutive-update count on missed frames."""
        self.state_estimator.predict(timing.frame_step, timing.frame_rate)

        if self.time_since_update > 0:
            self.number_of_successful_consecutive_updates = 0
        self._advance_miss_clocks(timing)
        return self.state_estimator.state_to_bbox()

    def get_state_bbox(self) -> np.ndarray:
        return self.state_estimator.state_to_bbox()

    def _configure_noise(self) -> None:
        kf = self.state_estimator.kf
        self.state_estimator.set_kf_covariances(
            measurement_noise=kf.measurement_noise * 0.1,
            process_noise=kf.process_noise * 0.01,
        )
