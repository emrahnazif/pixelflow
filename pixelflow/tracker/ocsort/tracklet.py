# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/core/ocsort/tracklet.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: import paths only.
# ------------------------------------------------------------------------

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from pixelflow.tracker.utils.base_tracklet import BaseTracklet
from pixelflow.tracker.utils.cmc import CMC, _warp_kalman_states
from pixelflow.tracker.utils.converters import (
    xyxy_to_xcycsr,
)
from pixelflow.tracker.utils.predict_timing import FIXED_RATE_TIMING, PredictTiming
from pixelflow.tracker.utils.state_representations import (
    BaseStateEstimator,
    XCYCSRStateEstimator,
    XYXYStateEstimator,
)

#: Output norms at or below this are treated as zero when rescaling warped directions.
_DIRECTION_EPS = 1e-12


def _rotate_directions(directions: np.ndarray, rot_mtx: np.ndarray) -> np.ndarray:
    dy = directions[:, 0]
    dx = directions[:, 1]
    # Element-wise rather than a matmul, so each row's result does not depend on how
    # many rows are transformed together.
    new_dx = rot_mtx[0, 0] * dx + rot_mtx[0, 1] * dy
    new_dy = rot_mtx[1, 0] * dx + rot_mtx[1, 1] * dy
    norm_in = np.sqrt(dx * dx + dy * dy)
    norm_out = np.sqrt(new_dx * new_dx + new_dy * new_dy)
    scale = np.divide(norm_in, norm_out, out=np.zeros_like(norm_out), where=norm_out > _DIRECTION_EPS)
    return np.stack([new_dy * scale, new_dx * scale], axis=1)


def _warp_observation_boxes(
    boxes: np.ndarray,
    rot_mtx: np.ndarray,
    translation: np.ndarray,
    *,
    corner_wise: bool,
) -> np.ndarray:
    if corner_wise:
        return np.stack(
            CMC.warp_xyxy_corners(boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3], rot_mtx, translation),
            axis=1,
        )
    centre_x = (boxes[:, 0] + boxes[:, 2]) / 2.0
    centre_y = (boxes[:, 1] + boxes[:, 3]) / 2.0
    # Displacement (R - I) c + t of each centre, element-wise so that an identity linear
    # part shifts by exactly ``translation`` and rows do not depend on batch size.
    shift_x = (rot_mtx[0, 0] - 1.0) * centre_x + rot_mtx[0, 1] * centre_y + translation[0]
    shift_y = rot_mtx[1, 0] * centre_x + (rot_mtx[1, 1] - 1.0) * centre_y + translation[1]
    return boxes + np.stack([shift_x, shift_y, shift_x, shift_y], axis=1)


def _warp_velocities(tracklets: Sequence[OCSORTTracklet], rot_mtx: np.ndarray) -> None:
    groups: dict[np.dtype, tuple[list[OCSORTTracklet], list[np.ndarray]]] = {}
    for tracklet in tracklets:
        velocity = tracklet.velocity
        if velocity is not None:
            members, directions = groups.setdefault(velocity.dtype, ([], []))
            members.append(tracklet)
            directions.append(velocity)
    for members, directions in groups.values():
        rotated = _rotate_directions(np.stack(directions), rot_mtx)
        for tracklet, direction in zip(members, rotated, strict=True):
            tracklet.velocity = direction


def _warp_observation_histories(
    tracklets: Sequence[OCSORTTracklet],
    rot_mtx: np.ndarray,
    translation: np.ndarray,
    *,
    corner_wise: bool,
) -> None:
    boxes: list[np.ndarray] = []
    for tracklet in tracklets:
        boxes.append(tracklet.last_observation)
        boxes.extend(tracklet.observations.values())
        if tracklet.previous_to_last_observation is not None:
            boxes.append(tracklet.previous_to_last_observation)
    warped = _warp_observation_boxes(np.asarray(boxes, dtype=np.float64), rot_mtx, translation, corner_wise=corner_wise)
    rows = iter(warped)
    for tracklet in tracklets:
        tracklet.last_observation = next(rows)
        tracklet.observations = {age: next(rows) for age in tracklet.observations}
        if tracklet.previous_to_last_observation is not None:
            tracklet.previous_to_last_observation = next(rows)


def _warp_frozen_states(tracklets: Sequence[OCSORTTracklet], affine_mtx: np.ndarray, *, is_xyxy: bool) -> None:
    frozen_states = [state for tracklet in tracklets if (state := tracklet._frozen_state) is not None]
    if not frozen_states:
        return
    # Not bit-identical to warping each frozen state on its own: for the centre-based
    # layouts ``_warp_kalman_states`` maps the centre and its velocity with one 2-D
    # ``(K, 2) @ (2, 2)`` product, and the BLAS kernel picked for it depends on K (a
    # single row and a stacked batch round differently in the last ulp; measured
    # relative deviation below 1e-14, so ``np.allclose(rtol=1e-12, atol=0)`` holds).
    # The live states already take this batched path in ``CMC.apply_batch``, so the
    # frozen states now follow the same arithmetic. The covariance product and the
    # ``XYXY`` corner warp are stacked per-slice matmuls and stay bit-identical.
    states, covariances = _warp_kalman_states(
        np.array([state["state"].reshape(-1) for state in frozen_states], dtype=np.float64),
        np.array([state["state_covariance"] for state in frozen_states], dtype=np.float64),
        affine_mtx,
        is_xyxy=is_xyxy,
    )
    for frozen, warped_state, warped_covariance in zip(frozen_states, states, covariances, strict=True):
        frozen["state"] = warped_state.reshape(-1, 1)
        frozen["state_covariance"] = warped_covariance


class OCSORTTracklet(BaseTracklet):
    """Tracklet for `OCSORT` with observation history, direction velocity, and ORU freeze/unfreeze."""

    def __init__(
        self,
        initial_bbox: np.ndarray,
        state_estimator_class: type[BaseStateEstimator] = XCYCSRStateEstimator,
        delta_t: int = 3,
    ) -> None:
        # Initialize state estimator (wraps KalmanFilter + state repr)
        super().__init__(initial_bbox, state_estimator_class)
        self._configure_noise()
        # Observation history for ORU and delta_t
        self.delta_t = delta_t
        self.last_observation = initial_bbox
        self.previous_to_last_observation: np.ndarray | None = None
        self.observations: dict[int, np.ndarray] = {}
        self.velocity: np.ndarray | None = None

        # ORU: saved state for freeze/unfreeze
        self._frozen_state: dict | None = None
        self._observed = True

    def _freeze(self) -> None:
        self._frozen_state = self.state_estimator.get_state()

    def _unfreeze(self, new_bbox: np.ndarray, timing: PredictTiming) -> None:
        if self._frozen_state is None:
            return

        # Restore to frozen state
        self.state_estimator.set_state(self._frozen_state)

        time_gap = self.time_since_update
        sub_step = timing.frame_step
        # this is oc-sort specific
        if isinstance(self.state_estimator, XCYCSRStateEstimator):
            self._unfreeze_xcycsr(new_bbox, time_gap, sub_step)
        else:
            # Every other estimator: interpolate linearly in xyxy, then encode per estimator.
            self._unfreeze_linear(new_bbox, time_gap, sub_step)

        self._frozen_state = None

    def _unfreeze_xcycsr(self, new_bbox: np.ndarray, time_gap: int, sub_step: float) -> None:
        # Convert to (x, y, s, r) format
        last_xcycsr = xyxy_to_xcycsr(self.last_observation)
        new_xcycsr = xyxy_to_xcycsr(new_bbox)

        # Convert s, r back to w, h for interpolation
        x1, y1, s1, r1 = last_xcycsr
        w1 = np.sqrt(s1 * r1)
        h1 = np.sqrt(s1 / r1) if r1 != 0 else np.float64(0.0)

        x2, y2, s2, r2 = new_xcycsr
        w2 = np.sqrt(s2 * r2)
        h2 = np.sqrt(s2 / r2) if r2 != 0 else np.float64(0.0)

        # Linear interpolation deltas
        dx = (x2 - x1) / time_gap
        dy = (y2 - y1) / time_gap
        dw = (w2 - w1) / time_gap
        dh = (h2 - h1) / time_gap

        for i in range(time_gap):
            x = x1 + (i + 1) * dx
            y = y1 + (i + 1) * dy
            w = w1 + (i + 1) * dw
            h = h1 + (i + 1) * dh

            # Convert back to (x, y, s, r)
            s = w * h
            r = w / h
            virtual_obs = np.array([x, y, s, r]).reshape((4, 1))

            self.state_estimator.kf.update(virtual_obs)
            if i < time_gap - 1:
                self.state_estimator.predict(sub_step)

    def _unfreeze_linear(self, new_bbox: np.ndarray, time_gap: int, sub_step: float) -> None:
        last_xyxy = self.last_observation
        new_xyxy = new_bbox

        # Linear interpolation deltas for each coordinate
        delta = (new_xyxy - last_xyxy) / time_gap

        for i in range(time_gap):
            virtual_bbox = last_xyxy + (i + 1) * delta
            virtual_obs = self.state_estimator.bbox_to_measurement(virtual_bbox).reshape((4, 1))

            self.state_estimator.kf.update(virtual_obs)
            if i < time_gap - 1:
                self.state_estimator.predict(sub_step)

    def get_k_previous_obs(self) -> np.ndarray | None:
        """Return the observation up to `delta_t` steps ago (falling back to most recent, or `None`)."""
        if len(self.observations) == 0:
            return None
        for i in range(self.delta_t):
            dt = self.delta_t - i
            if self.age - dt in self.observations:
                return self.observations[self.age - dt]
        max_age = max(self.observations.keys())
        return self.observations[max_age]

    @staticmethod
    def _compute_velocity(bbox1: np.ndarray, bbox2: np.ndarray) -> np.ndarray:
        cx1, cy1 = (bbox1[0] + bbox1[2]) / 2.0, (bbox1[1] + bbox1[3]) / 2.0
        cx2, cy2 = (bbox2[0] + bbox2[2]) / 2.0, (bbox2[1] + bbox2[3]) / 2.0
        speed = np.array([cy2 - cy1, cx2 - cx1])
        norm = np.sqrt((cy2 - cy1) ** 2 + (cx2 - cx1) ** 2) + 1e-6
        return speed / norm

    def update(self, bbox: np.ndarray, timing: PredictTiming = FIXED_RATE_TIMING) -> None:
        """Update tracklet with a matched XYXY `bbox`, running ORU if previously lost."""
        # Compute velocity only after the track has been observed at least once
        # (matches original OC-SORT: velocity is None until 2nd match)
        previous_box = self.get_k_previous_obs()
        if previous_box is not None:
            self.velocity = self._compute_velocity(previous_box, bbox)

        # Check if we need to unfreeze (was lost, now observed)
        if not self._observed and self._frozen_state is not None:
            self._unfreeze(bbox, timing)

        # Update KF with the real observation
        # (after ORU this is the final update at the correct time step;
        #  without ORU this is the normal measurement update)
        self.state_estimator.update(bbox)

        self._observed = True
        self.time_since_update = 0
        self.time_since_update_seconds = 0.0
        self.number_of_successful_consecutive_updates += 1
        self.previous_to_last_observation = self.last_observation
        self.last_observation = bbox
        self.observations[self.age] = bbox
        # Prune entries beyond the delta_t lookback window to bound memory.
        cutoff = self.age - self.delta_t
        for key in [k for k in self.observations if k < cutoff]:
            del self.observations[key]

    def predict(self, timing: PredictTiming = FIXED_RATE_TIMING) -> np.ndarray:
        """Predict next XYXY bbox, freezing state on the first missed frame."""
        # Freeze KF state on the first miss. At the start of predict,
        # time_since_update reflects last frame: if it is already > 0 and
        # _observed is still True, the track went unmatched last frame and
        # this is the earliest point we can act on that information while
        # capturing the same frozen KF state as miss() would.
        if self._observed and self.time_since_update > 0:
            self._freeze()
            self._observed = False

        self.state_estimator.predict(timing.frame_step, timing.frame_rate)

        if self.time_since_update > 0:
            self.number_of_successful_consecutive_updates = 0

        self._advance_miss_clocks(timing)
        return self.state_estimator.state_to_bbox()

    def apply_camera_motion(self, affine_mtx: np.ndarray) -> None:
        """Warp stored observations, velocity direction, and frozen ORU state by a `(2, 3)` affine."""
        self.apply_camera_motion_batch([self], affine_mtx)

    @staticmethod
    def apply_camera_motion_batch(tracklets: Sequence[OCSORTTracklet], affine_mtx: np.ndarray) -> None:
        """Batch-warp stored observations, directions, and frozen states for homogeneous `tracklets`.

        Raises `TypeError` if tracklets use mixed state estimator types.
        """
        if len(tracklets) == 0:
            return
        estimator_type = type(tracklets[0].state_estimator)
        mismatch = next((t for t in tracklets if type(t.state_estimator) is not estimator_type), None)
        if mismatch is not None:
            raise TypeError(
                "OCSORTTracklet.apply_camera_motion_batch requires homogeneous state types; "
                f"got {estimator_type.__name__!r} and {type(mismatch.state_estimator).__name__!r}."
            )
        is_xyxy = issubclass(estimator_type, XYXYStateEstimator)
        rot_mtx = affine_mtx[:2, :2].astype(np.float64)
        translation = affine_mtx[:2, 2].astype(np.float64)

        _warp_velocities(tracklets, rot_mtx)
        _warp_observation_histories(tracklets, rot_mtx, translation, corner_wise=is_xyxy)
        _warp_frozen_states(tracklets, affine_mtx, is_xyxy=is_xyxy)

    def get_state_bbox(self) -> np.ndarray:
        return self.state_estimator.state_to_bbox()

    def _configure_noise(self) -> None:
        kf = self.state_estimator.kf
        measurement_noise = kf.measurement_noise
        state_covariance = kf.state_covariance
        process_noise = kf.process_noise
        if isinstance(self.state_estimator, XCYCSRStateEstimator):
            measurement_noise[2:, 2:] *= 10.0
            state_covariance[4:, 4:] *= 1000.0
            state_covariance *= 10.0
            process_noise[-1, -1] *= 0.01
            process_noise[4:, 4:] *= 0.01
        else:
            # XYXY / XCYCWH: same velocity uncertainty scaling
            state_covariance[4:, 4:] *= 1000.0
            state_covariance *= 10.0
            process_noise[4:, 4:] *= 0.01
        self.state_estimator.set_kf_covariances(
            measurement_noise=measurement_noise,
            process_noise=process_noise,
            state_covariance=state_covariance,
        )

    def resolve_tracker_id(
        self,
        minimum_consecutive_frames: int,
        frame_count: int,
        allocate_tracker_id: Callable[[], int],
    ) -> int:
        """Allocate and return the tracklet's integer ID once mature (or during warm-up), else `-1`."""
        is_mature = self.number_of_successful_consecutive_updates >= minimum_consecutive_frames
        if frame_count <= minimum_consecutive_frames:
            if self.time_since_update == 0:
                if self.tracker_id == -1:
                    self.tracker_id = allocate_tracker_id()
                return self.tracker_id
        else:
            if is_mature:
                if self.tracker_id == -1:
                    self.tracker_id = allocate_tracker_id()
                return self.tracker_id
        return -1
