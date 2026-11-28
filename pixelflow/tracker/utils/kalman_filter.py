# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/utils/kalman_filter.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: import paths only.
# ------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class KalmanFilter:
    """Linear Kalman filter performing predict/update algebra; motion/noise matrices are configured externally."""

    def __init__(self, dim_x: int, dim_z: int) -> None:
        if dim_x < 1:
            raise ValueError("dim_x must be 1 or greater")
        if dim_z < 1:
            raise ValueError("dim_z must be 1 or greater")

        self.dim_x = dim_x
        self.dim_z = dim_z

        # State and covariance
        self.state: NDArray[np.float64] = np.zeros((dim_x, 1), dtype=np.float64)
        self.state_covariance: NDArray[np.float64] = np.eye(dim_x, dtype=np.float64)

        # Process model
        self.transition_mtx: NDArray[np.float64] = np.eye(dim_x, dtype=np.float64)
        self.process_noise: NDArray[np.float64] = np.eye(dim_x, dtype=np.float64)

        # Measurement model
        self.observation_mtx: NDArray[np.float64] = np.zeros((dim_z, dim_x), dtype=np.float64)
        self.measurement_noise: NDArray[np.float64] = np.eye(dim_z, dtype=np.float64)

        # Prior and posterior (for inspection/debugging)
        self.state_prior: NDArray[np.float64] = self.state.copy()
        self.state_covariance_prior: NDArray[np.float64] = self.state_covariance.copy()
        self.state_post: NDArray[np.float64] = self.state.copy()
        self.state_covariance_post: NDArray[np.float64] = self.state_covariance.copy()

        # Kalman gain, innovation, innovation covariance (computed during update)
        self.kalman_gain: NDArray[np.float64] = np.zeros((dim_x, dim_z), dtype=np.float64)
        self.innovation: NDArray[np.float64] = np.zeros((dim_z, 1), dtype=np.float64)
        self.innovation_cov: NDArray[np.float64] = np.zeros((dim_z, dim_z), dtype=np.float64)

        self._identity: NDArray[np.float64] = np.eye(dim_x, dtype=np.float64)

    def predict(self) -> None:
        """Propagate state and covariance one step using `transition_mtx` and `process_noise`."""
        self.state = self.transition_mtx @ self.state
        self.state_covariance = self.transition_mtx @ self.state_covariance @ self.transition_mtx.T + self.process_noise

        # Reference the prior (debug/inspection only). predict/update always
        # reassign self.state[_covariance] to freshly allocated arrays and never
        # mutate them in place on the hot path, so a plain reference is a faithful
        # snapshot without paying a per-step copy.
        self.state_prior = self.state
        self.state_covariance_prior = self.state_covariance

    def update(self, z: NDArray[np.float64] | None) -> None:
        """Update state estimate with measurement `z` (`(dim_z, 1)`), or skip if `z` is `None`."""
        if z is None:
            # No observation - posterior equals prior (reference; see predict()).
            self.state_post = self.state
            self.state_covariance_post = self.state_covariance
            self.innovation = np.zeros((self.dim_z, 1), dtype=np.float64)
            return

        # Ensure z is column vector
        z = np.asarray(z, dtype=np.float64).reshape((self.dim_z, 1))

        # Residual: innovation = z - observation_mtx @ state
        self.innovation = z - self.observation_mtx @ self.state

        # System uncertainty: innovation_cov = H @ P @ H.T + measurement_noise
        PHT = self.state_covariance @ self.observation_mtx.T
        self.innovation_cov = self.observation_mtx @ PHT + self.measurement_noise

        # Kalman gain: kalman_gain = state_covariance @ observation_mtx.T @ innovation_cov^-1
        self.kalman_gain = PHT @ np.linalg.inv(self.innovation_cov)

        # State update: state = state + kalman_gain @ innovation
        self.state = self.state + self.kalman_gain @ self.innovation

        # Covariance update (Joseph form for numerical stability):
        # P = (I - K @ H) @ P @ (I - K @ H).T + K @ measurement_noise @ K.T
        I_KH = self._identity - self.kalman_gain @ self.observation_mtx
        self.state_covariance = (
            I_KH @ self.state_covariance @ I_KH.T + self.kalman_gain @ self.measurement_noise @ self.kalman_gain.T
        )

        # Reference the posterior (debug/inspection only; see predict()).
        self.state_post = self.state
        self.state_covariance_post = self.state_covariance

    def get_state(self) -> dict:
        """Return deep-copied filter state and matrices (note: `process_noise` is the last step's `Q`)."""
        return {
            "state": self.state.copy(),
            "state_covariance": self.state_covariance.copy(),
            "transition_mtx": self.transition_mtx.copy(),
            "observation_mtx": self.observation_mtx.copy(),
            "process_noise": self.process_noise.copy(),
            "measurement_noise": self.measurement_noise.copy(),
        }

    def set_state(self, state: dict) -> None:
        """Restore filter state and matrices from a dictionary returned by `get_state()`."""
        self.state = state["state"].copy()
        self.state_covariance = state["state_covariance"].copy()
        self.transition_mtx = state["transition_mtx"].copy()
        self.observation_mtx = state["observation_mtx"].copy()
        self.process_noise = state["process_noise"].copy()
        self.measurement_noise = state["measurement_noise"].copy()
