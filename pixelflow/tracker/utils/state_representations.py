# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/utils/state_representations.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: import paths only.
# ------------------------------------------------------------------------

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum

import numpy as np

from pixelflow.tracker.utils.converters import (
    xcycsr_to_xyxy,
    xywh_to_xyxy,
    xyxy_to_xcycsr,
    xyxy_to_xywh,
)
from pixelflow.tracker.utils.kalman_filter import KalmanFilter
from pixelflow.tracker.utils.motion_models import KalmanMotionModel, init_constant_velocity_filter


class StateRepresentation(Enum):
    """Kalman filter state encodings: `XCYCSR` (7D), `XYXY` (8D), `XCYCWH` (8D)."""

    XCYCSR = "xcycsr"
    XYXY = "xyxy"
    XCYCWH = "xcycwh"


class BaseStateEstimator(ABC):
    """Abstract Kalman wrapper encoding `[x1, y1, x2, y2]` boxes into a tracker state vector.

    Noise matrices (`R`, `Q`, `P`) default to identity; call `set_kf_covariances` before tracking.
    """

    _POS_IDX: np.ndarray
    _VEL_IDX: np.ndarray

    def __init__(self, bbox: np.ndarray) -> None:
        self.kf: KalmanFilter = self._create_filter(bbox)
        self.motion: KalmanMotionModel = KalmanMotionModel.from_filter(
            self.kf,
            self._POS_IDX,
            self._VEL_IDX,
        )

    def _init_cv_filter(self, dim_x: int, measurement: np.ndarray) -> KalmanFilter:
        return init_constant_velocity_filter(
            dim_x=dim_x,
            dim_z=4,
            pos_idx=self._POS_IDX,
            vel_idx=self._VEL_IDX,
            measurement=measurement,
        )

    @abstractmethod
    def _create_filter(self, bbox: np.ndarray) -> KalmanFilter:
        pass

    @abstractmethod
    def bbox_to_measurement(self, bbox: np.ndarray) -> np.ndarray:
        """Convert `[x1, y1, x2, y2]` to the filter's measurement vector."""

    @abstractmethod
    def state_to_bbox(self) -> np.ndarray:
        """Decode the current filter state to `[x1, y1, x2, y2]` (may alias `kf.state` in `XYXYStateEstimator`)."""

    @abstractmethod
    def clamp_velocity(self, frame_step: float = 1.0) -> None:
        """Clamp velocity in place before `predict(frame_step)` to prevent degenerate projections."""

    def predict(self, frame_step: float = 1.0, frame_rate: float | None = None) -> None:
        """Clamp velocity, scale `F`/`Q` for `frame_step`, and run one Kalman predict step."""
        self.clamp_velocity(frame_step)
        self.motion.apply(self.kf, frame_step, frame_rate)
        self.kf.predict()

    def update(self, bbox: np.ndarray | None) -> None:
        """Update filter with `[x1, y1, x2, y2]` observation, or `None` for no observation."""
        if bbox is not None:
            self.kf.update(self.bbox_to_measurement(bbox))
        else:
            self.kf.update(None)

    def get_state(self) -> dict:
        """Return an opaque filter-state snapshot for `set_state`."""
        return self.kf.get_state()

    def set_state(self, state: dict) -> None:
        """Restore filter state from `get_state` and reset the motion cache."""
        self.kf.set_state(state)
        self.motion.reset_cache()

    def set_kf_covariances(
        self,
        measurement_noise: np.ndarray | None = None,
        process_noise: np.ndarray | None = None,
        state_covariance: np.ndarray | None = None,
    ) -> None:
        """Set `R`, `Q`, and/or `P` on the underlying filter and recalibrate the motion model if `process_noise` is given."""
        if measurement_noise is not None:
            expected_shape = (self.kf.dim_z, self.kf.dim_z)
            if measurement_noise.shape != expected_shape:
                raise ValueError(f"measurement_noise must have shape {expected_shape}; got {measurement_noise.shape}.")
            self.kf.measurement_noise = measurement_noise
        if process_noise is not None:
            expected_shape = (self.kf.dim_x, self.kf.dim_x)
            if process_noise.shape != expected_shape:
                raise ValueError(f"process_noise must have shape {expected_shape}; got {process_noise.shape}.")
            self.kf.process_noise = process_noise
            self.motion.calibrate_from_process_noise(process_noise)
        if state_covariance is not None:
            expected_shape = (self.kf.dim_x, self.kf.dim_x)
            if state_covariance.shape != expected_shape:
                raise ValueError(f"state_covariance must have shape {expected_shape}; got {state_covariance.shape}.")
            self.kf.state_covariance = state_covariance


class XCYCSRStateEstimator(BaseStateEstimator):
    """7D center-scale-ratio Kalman estimator: `[xc, yc, s, r, vx, vy, vs]`."""

    # State layout: [xc, yc, s, r, vx, vy, vs]
    _POS_IDX = np.array([0, 1, 2], dtype=np.int64)
    _VEL_IDX = np.array([4, 5, 6], dtype=np.int64)

    def _create_filter(self, bbox: np.ndarray) -> KalmanFilter:
        return self._init_cv_filter(7, xyxy_to_xcycsr(bbox))

    def bbox_to_measurement(self, bbox: np.ndarray) -> np.ndarray:
        return xyxy_to_xcycsr(bbox)

    def state_to_bbox(self) -> np.ndarray:
        return xcycsr_to_xyxy(self.kf.state[:4].reshape((4,)))

    def clamp_velocity(self, frame_step: float = 1.0) -> None:
        """Zero scale velocity `vs` if `s + frame_step * vs <= 0`."""
        # Clamp is intentionally hard: if the projected scale would go non-positive, we
        # freeze vs to 0 instead of soft-clamping to keep behavior simple and defensive.
        # Growth is unchecked here by design; any resulting non-finite boxes are caught by
        # BaseIoU.compute()'s np.isfinite guard (iou.py:62-65).
        if (self.kf.state[2] + frame_step * self.kf.state[6]) <= 0:
            self.kf.state[6] = 0.0


class XCYCWHStateEstimator(BaseStateEstimator):
    """8D center-width-height Kalman estimator: `[xc, yc, w, h, vx, vy, vw, vh]`."""

    # State layout: [xc, yc, w, h, vx, vy, vw, vh]
    _POS_IDX = np.array([0, 1, 2, 3], dtype=np.int64)
    _VEL_IDX = np.array([4, 5, 6, 7], dtype=np.int64)

    def _create_filter(self, bbox: np.ndarray) -> KalmanFilter:
        return self._init_cv_filter(8, xyxy_to_xywh(bbox))

    def bbox_to_measurement(self, bbox: np.ndarray) -> np.ndarray:
        return xyxy_to_xywh(bbox)

    def state_to_bbox(self) -> np.ndarray:
        return xywh_to_xyxy(self.kf.state[:4].reshape((4,)))

    def clamp_velocity(self, frame_step: float = 1.0) -> None:
        """No-op; `XCYCWH` velocities are unconstrained."""


class XYXYStateEstimator(BaseStateEstimator):
    """8D corner-based Kalman estimator: `[x1, y1, x2, y2, vx1, vy1, vx2, vy2]`."""

    # State layout: [x1, y1, x2, y2, vx1, vy1, vx2, vy2]
    _POS_IDX = np.array([0, 1, 2, 3], dtype=np.int64)
    _VEL_IDX = np.array([4, 5, 6, 7], dtype=np.int64)

    def _create_filter(self, bbox: np.ndarray) -> KalmanFilter:
        return self._init_cv_filter(8, bbox)

    def bbox_to_measurement(self, bbox: np.ndarray) -> np.ndarray:
        return bbox

    def state_to_bbox(self) -> np.ndarray:
        return self.kf.state[:4].reshape((4,))

    def clamp_velocity(self, frame_step: float = 1.0) -> None:
        """No-op; `XYXY` velocities are unconstrained."""
        return None


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

_REPR_MAP: dict[StateRepresentation, type[BaseStateEstimator]] = {
    StateRepresentation.XCYCSR: XCYCSRStateEstimator,
    StateRepresentation.XYXY: XYXYStateEstimator,
    StateRepresentation.XCYCWH: XCYCWHStateEstimator,
}


def create_state_estimator(
    state_repr: StateRepresentation,
    bbox: np.ndarray,
) -> BaseStateEstimator:
    """Instantiate the `BaseStateEstimator` subclass matching `state_repr` for `[x1, y1, x2, y2]` `bbox`."""
    cls = _REPR_MAP.get(state_repr, None)
    if cls is None:
        raise ValueError(f"Unknown state representation: {state_repr!r}. Available: {list(_REPR_MAP.keys())}")
    return cls(bbox)
