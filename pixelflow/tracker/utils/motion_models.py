# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/utils/motion_models.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: import paths only.
# ------------------------------------------------------------------------

"""Constant-velocity transition (`F`) and DWNA gap-scaled process noise (`Q`) builders."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from pixelflow.tracker.utils.kalman_filter import KalmanFilter


def constant_velocity_transition_matrix(
    dim_x: int,
    pos_idx: NDArray[np.int64],
    vel_idx: NDArray[np.int64],
    frame_step: float,
) -> NDArray[np.float64]:
    """Build `(dim_x, dim_x)` identity transition matrix with `F[pos, vel] = frame_step`."""
    mtx = np.eye(dim_x, dtype=np.float64)
    for p, v in zip(pos_idx, vel_idx, strict=True):
        mtx[int(p), int(v)] = frame_step
    return mtx


# Half-width, in wall-clock seconds, of the near-nominal frame_step band.
# build_Q multiplies this by frame_rate to get the frame-unit half-width, so
# the band absorbs a fixed physical-clock-error budget at any FPS. 4ms covers
# the two error sources: ms-clock rounding (bounded ~1ms) + capture jitter
# (~2ms), with ~33% headroom on the ~3ms worst-case sum.
_NOMINAL_FRAME_STEP_TOLERANCE_SECONDS = 0.004

# Fallback half-width, in frame units, used when no frame_rate is given (e.g.
# OC-SORT's ORU sub-step replay, which is frame-unit not wall-clock). Fixed in
# frame units while the physical error it absorbs grows with FPS, so this path
# has a practical ~50fps ceiling; the time-based tolerance above has none.
_NOMINAL_FRAME_STEP_TOLERANCE = 0.1


@dataclass
class ScalableProcessNoise:
    """Stores a one-frame reference `Q` and scales it via DWNA for non-nominal frame steps."""

    dim_x: int
    pos_idx: NDArray[np.int64]
    vel_idx: NDArray[np.int64]
    baseline_Q: NDArray[np.float64]
    sigma_a2: NDArray[np.float64]
    extra_q_diagonal: NDArray[np.float64]
    _nonkinematic_idx: list[int] = field(default_factory=list, init=False)
    _needs_calibration: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        kinematic = {int(i) for i in self.pos_idx} | {int(i) for i in self.vel_idx}
        self._nonkinematic_idx = [i for i in range(self.dim_x) if i not in kinematic]

    def calibrate(self, Q: np.ndarray) -> None:
        """Store a new one-frame reference `Q` and defer DWNA parameter extraction until needed."""
        self.baseline_Q = Q.copy()
        self._needs_calibration = True

    def _ensure_calibrated(self) -> None:
        if not self._needs_calibration:
            return
        Q = self.baseline_Q
        self.sigma_a2 = Q[self.vel_idx, self.vel_idx].astype(np.float64)
        self.extra_q_diagonal = np.diag(Q).astype(np.float64).copy()
        self._needs_calibration = False

    def build_Q(self, frame_step: float, frame_rate: float | None = None) -> NDArray[np.float64]:
        """Return `baseline_Q` within the near-nominal band of `1.0`, else DWNA-scaled `Q` for `frame_step`."""
        if frame_rate is not None and frame_rate > 0:
            tolerance = _NOMINAL_FRAME_STEP_TOLERANCE_SECONDS * frame_rate
        else:
            tolerance = _NOMINAL_FRAME_STEP_TOLERANCE
        if abs(frame_step - 1.0) <= tolerance:
            return self.baseline_Q.copy()
        self._ensure_calibrated()
        return self._dwna(frame_step)

    def _dwna(self, frame_step: float) -> NDArray[np.float64]:
        Q = np.zeros((self.dim_x, self.dim_x), dtype=np.float64)
        dt2 = frame_step * frame_step
        dt3 = dt2 * frame_step
        dt4 = dt2 * dt2
        for k, (p, v) in enumerate(zip(self.pos_idx, self.vel_idx, strict=True)):
            p_i = int(p)
            v_i = int(v)
            sa2 = float(self.sigma_a2[k])
            Q[p_i, p_i] = sa2 * dt4 / 4.0
            Q[p_i, v_i] = sa2 * dt3 / 2.0
            Q[v_i, p_i] = sa2 * dt3 / 2.0
            Q[v_i, v_i] = sa2 * dt2
        for i in self._nonkinematic_idx:
            Q[i, i] = float(self.extra_q_diagonal[i])
        return Q


@dataclass
class KalmanMotionModel:
    """Write ``F`` and ``Q`` onto a ``KalmanFilter`` for one predict step."""

    dim_x: int
    pos_idx: NDArray[np.int64]
    vel_idx: NDArray[np.int64]
    process_noise: ScalableProcessNoise
    cached_step: float | None = field(default=None, init=False)
    _cached_transition_mtx: NDArray[np.float64] | None = field(default=None, init=False)
    _cached_process_noise: NDArray[np.float64] | None = field(default=None, init=False)

    @classmethod
    def from_filter(
        cls,
        kf: KalmanFilter,
        pos_idx: NDArray[np.int64],
        vel_idx: NDArray[np.int64],
    ) -> KalmanMotionModel:
        """Create a motion model seeded from `kf.process_noise` as the one-frame reference `Q`."""
        dim_x = kf.dim_x
        return cls(
            dim_x=dim_x,
            pos_idx=pos_idx,
            vel_idx=vel_idx,
            process_noise=ScalableProcessNoise(
                dim_x=dim_x,
                pos_idx=pos_idx,
                vel_idx=vel_idx,
                baseline_Q=kf.process_noise.copy(),
                sigma_a2=np.ones(len(pos_idx), dtype=np.float64),
                extra_q_diagonal=np.diag(kf.process_noise).astype(np.float64).copy(),
            ),
        )

    def calibrate_from_process_noise(self, process_noise: np.ndarray) -> None:
        """Update the one-frame reference `Q` and invalidate the cached `Q` (keeps cached `F`)."""
        self.process_noise.calibrate(process_noise)
        self._cached_process_noise = None

    def apply(self, kf: KalmanFilter, frame_step: float, frame_rate: float | None = None) -> None:
        """Set cached `transition_mtx` and `process_noise` on `kf` in place for `frame_step`."""
        if frame_step != self.cached_step or self._cached_transition_mtx is None:
            self._cached_transition_mtx = constant_velocity_transition_matrix(
                self.dim_x, self.pos_idx, self.vel_idx, frame_step
            )
            self.cached_step = frame_step
            self._cached_process_noise = None
        if self._cached_process_noise is None:
            self._cached_process_noise = self.process_noise.build_Q(frame_step, frame_rate)
        kf.transition_mtx = self._cached_transition_mtx
        kf.process_noise = self._cached_process_noise

    def reset_cache(self) -> None:
        """Clear cached step and `F`/`Q` matrices (call after restoring filter state)."""
        self.cached_step = None
        self._cached_transition_mtx = None
        self._cached_process_noise = None


def init_constant_velocity_filter(
    dim_x: int,
    dim_z: int,
    pos_idx: NDArray[np.int64],
    vel_idx: NDArray[np.int64],
    measurement: np.ndarray,
) -> KalmanFilter:
    """Create a constant-velocity `KalmanFilter` with `F(1)`, identity `H`, and initial `measurement` (`Q`/`R`/`P` left at defaults)."""
    kf = KalmanFilter(dim_x=dim_x, dim_z=dim_z)
    kf.transition_mtx = constant_velocity_transition_matrix(dim_x, pos_idx, vel_idx, 1.0)
    kf.observation_mtx = np.eye(dim_z, dim_x, dtype=np.float64)
    kf.state[:dim_z] = np.asarray(measurement, dtype=np.float64).reshape((dim_z, 1))
    return kf
