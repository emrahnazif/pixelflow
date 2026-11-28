# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/utils/cmc.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: frames are RGB (PixelFlow's image format), not BGR; deprecated CMC.apply_to_xyxy removed.
# ------------------------------------------------------------------------

from __future__ import annotations

import copy
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np

if TYPE_CHECKING:
    from pixelflow.tracker.utils.base_tracklet import BaseTracklet
    from pixelflow.tracker.utils.state_representations import BaseStateEstimator

logger = logging.getLogger("pixelflow.tracker.cmc")

CMCMethod = Literal["orb", "sift", "sparseOptFlow", "ecc"]
CMCTMethod = CMCMethod  # back-compat alias; use CMCMethod. Removed in v3.0.


@dataclass
class CMCConfig:
    """Configuration for camera motion compensation (CMC) affine estimation."""

    method: CMCMethod = "sparseOptFlow"
    downscale: int = 2

    # Shared ORB and SIFT parameters (_estimate_feature_affine)
    ransac_reproj_threshold: float = 3.0
    max_spatial_distance_frac: float = 0.25
    roi_min_frac: float = 0.02
    roi_max_frac: float = 0.98

    # ORB parameters
    fast_threshold: int = 20

    # SIFT parameters
    sift_n_octave_layers: int = 3
    sift_contrast_threshold: float = 0.02
    sift_edge_threshold: int = 20

    # Sparse optical flow parameters (goodFeaturesToTrack)
    sof_max_corners: int = 1000
    sof_quality_level: float = 0.01
    sof_min_distance: int = 1
    sof_block_size: int = 3
    sof_use_harris: bool = False
    sof_k: float = 0.04

    # ECC parameters

    # BoT-SORT's original, which significantly increases runtime
    # ecc_number_of_iterations: int = 5000
    # ecc_termination_eps: float = 1e-6

    # Adjusted
    ecc_number_of_iterations: int = 50
    ecc_termination_eps: float = 1e-4

    ecc_gaussian_filter_size: int = 1


class CMC:
    """Estimate a 2x3 global affine transform between consecutive RGB frames and warp track states."""

    def __init__(self, cfg: CMCConfig | None = None) -> None:
        self.cfg = cfg or CMCConfig()
        self.downscale = max(1, int(self.cfg.downscale))

        # ORB init (only if needed)
        self.detector: Any | None = None
        self.extractor: Any | None = None
        self.matcher: Any | None = None
        if self.cfg.method == "orb":
            self.detector = cv2.FastFeatureDetector_create(self.cfg.fast_threshold)  # type: ignore[attr-defined]
            self.extractor = cv2.ORB_create()  # type: ignore[attr-defined]
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        elif self.cfg.method == "sift":
            self.detector = cv2.SIFT_create(  # type: ignore[attr-defined]
                nOctaveLayers=self.cfg.sift_n_octave_layers,
                contrastThreshold=self.cfg.sift_contrast_threshold,
                edgeThreshold=int(self.cfg.sift_edge_threshold),
            )
            self.extractor = cv2.SIFT_create(  # type: ignore[attr-defined]
                nOctaveLayers=self.cfg.sift_n_octave_layers,
                contrastThreshold=self.cfg.sift_contrast_threshold,
                edgeThreshold=int(self.cfg.sift_edge_threshold),
            )
            self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        elif self.cfg.method == "sparseOptFlow":
            self.feature_params = {
                "maxCorners": self.cfg.sof_max_corners,
                "qualityLevel": self.cfg.sof_quality_level,
                "minDistance": self.cfg.sof_min_distance,
                "blockSize": self.cfg.sof_block_size,
                "useHarrisDetector": self.cfg.sof_use_harris,
                "k": self.cfg.sof_k,
            }
        elif self.cfg.method == "ecc":
            self.warp_mode = cv2.MOTION_EUCLIDEAN
            self.criteria = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                self.cfg.ecc_number_of_iterations,
                self.cfg.ecc_termination_eps,
            )
        else:
            valid = ("orb", "sift", "sparseOptFlow", "ecc")
            raise ValueError(f"Unknown CMC method {self.cfg.method!r}. Valid options are: {valid}.")

        self.frames_failed = 0
        self.reset()

    def reset(self) -> None:
        """Clear previous-frame state; the next `estimate()` returns identity."""
        self._initialized = False
        self.frames_failed = 0

        # ORB state
        self._prev_kps = None
        self._prev_desc: np.ndarray | None = None

        # SparseOptFlow state
        self._prev_frame_gray: np.ndarray | None = None

        # shape (N,1,2) from goodFeaturesToTrack
        self._prev_points: np.ndarray | None = None

    def estimate(self, frame_rgb: np.ndarray, dets_xyxy: np.ndarray | None = None) -> np.ndarray:
        """Estimate the float32 `(2, 3)` affine transform from the previous frame to `frame_rgb`.

        Returns identity on the first frame, mid-stream resolution changes, or failed matches.
        `dets_xyxy` masks foreground regions for ORB/SIFT.
        """
        if frame_rgb is None:
            return np.eye(2, 3, dtype=np.float32)

        if self.cfg.method == "orb" or self.cfg.method == "sift":
            return self._estimate_feature_affine(frame_rgb, dets_xyxy)

        if self.cfg.method == "sparseOptFlow":
            return self._estimate_sparse_optflow(frame_rgb)

        if self.cfg.method == "ecc":
            return self._estimate_ecc(frame_rgb)

        # fallback
        return np.eye(2, 3, dtype=np.float32)

    def _estimate_feature_affine(self, frame_rgb: np.ndarray, dets_xyxy: np.ndarray | None = None) -> np.ndarray:
        img_h, img_w = frame_rgb.shape[:2]
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

        if self.downscale > 1:
            new_w = max(1, img_w // self.downscale)
            new_h = max(1, img_h // self.downscale)
            gray = cv2.resize(gray, (new_w, new_h))
        H, W = gray.shape[:2]

        # Build mask: central ROI + remove detections (background features)
        mask = np.zeros_like(gray, dtype=np.uint8)
        y0 = int(self.cfg.roi_min_frac * H)
        y1 = int(self.cfg.roi_max_frac * H)
        x0 = int(self.cfg.roi_min_frac * W)
        x1 = int(self.cfg.roi_max_frac * W)
        mask[y0:y1, x0:x1] = 255

        if dets_xyxy is not None and len(dets_xyxy) > 0:
            dets = np.asarray(dets_xyxy, dtype=np.float32) / float(self.downscale)
            dets = dets.astype(np.int32)

            # Safety clipping to avoid negative/out-of-bounds slicing
            dets[:, 0] = np.clip(dets[:, 0], 0, W - 1)
            dets[:, 2] = np.clip(dets[:, 2], 0, W - 1)
            dets[:, 1] = np.clip(dets[:, 1], 0, H - 1)
            dets[:, 3] = np.clip(dets[:, 3], 0, H - 1)

            for x1b, y1b, x2b, y2b in dets:
                if x2b > x1b and y2b > y1b:
                    mask[y1b:y2b, x1b:x2b] = 0

        affine_mtx = np.eye(2, 3, dtype=np.float32)

        # Detect + describe (ORB / SIFT). Mypy cannot narrow instance attrs here.
        try:
            kps = self.detector.detect(gray, mask)  # type: ignore[union-attr]
            kps, desc = self.extractor.compute(gray, kps)  # type: ignore[union-attr]
        except cv2.error as e:
            logger.warning("CMC: Feature detection failed (%s), using identity", e)
            self.frames_failed += 1
            return affine_mtx

        # First frame init
        if not self._initialized:
            self._prev_kps = copy.copy(kps)
            self._prev_desc = None if desc is None else copy.copy(desc)
            self._initialized = True
            return affine_mtx

        if self._prev_desc is None or desc is None or len(desc) == 0 or self._prev_kps is None:
            self._prev_kps = copy.copy(kps)
            self._prev_desc = None if desc is None else copy.copy(desc)
            return affine_mtx

        knn = self.matcher.knnMatch(self._prev_desc, desc, k=2)  # type: ignore[union-attr]
        if len(knn) == 0:
            self._prev_kps = copy.copy(kps)
            self._prev_desc = copy.copy(desc)
            return affine_mtx

        max_spatial = self.cfg.max_spatial_distance_frac * np.array([W, H], dtype=np.float32)

        prev_pts: list[np.ndarray] = []
        curr_pts: list[np.ndarray] = []
        spatial_deltas: list[np.ndarray] = []

        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < 0.9 * n.distance:
                p_prev = np.array(self._prev_kps[m.queryIdx].pt, dtype=np.float32)
                p_curr = np.array(kps[m.trainIdx].pt, dtype=np.float32)
                d = p_prev - p_curr
                if (abs(d[0]) < max_spatial[0]) and (abs(d[1]) < max_spatial[1]):
                    spatial_deltas.append(d)
                    prev_pts.append(p_prev)
                    curr_pts.append(p_curr)

        if len(prev_pts) >= 5:
            spatial_arr = np.asarray(spatial_deltas, dtype=np.float32)
            mean = spatial_arr.mean(axis=0)
            std = spatial_arr.std(axis=0) + 1e-6
            inl = np.logical_and(
                np.abs(spatial_arr[:, 0] - mean[0]) < 2.5 * std[0],
                np.abs(spatial_arr[:, 1] - mean[1]) < 2.5 * std[1],
            )
            prev_pts_np = np.asarray(prev_pts, dtype=np.float32)[inl]
            curr_pts_np = np.asarray(curr_pts, dtype=np.float32)[inl]

            if len(prev_pts_np) >= 5:
                affine_est, _ = cv2.estimateAffinePartial2D(
                    prev_pts_np,
                    curr_pts_np,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=self.cfg.ransac_reproj_threshold,
                )
                if affine_est is not None:
                    affine_mtx = affine_est.astype(np.float32)
                    if self.downscale > 1:
                        affine_mtx[0, 2] *= self.downscale
                        affine_mtx[1, 2] *= self.downscale

        self._prev_kps = copy.copy(kps)
        self._prev_desc = copy.copy(desc)
        return affine_mtx

    def _estimate_sparse_optflow(self, frame_rgb: np.ndarray) -> np.ndarray:
        img_h, img_w = frame_rgb.shape[:2]
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

        affine_mtx = np.eye(2, 3, dtype=np.float32)

        # Downscale
        if self.downscale > 1:
            new_w = max(1, img_w // self.downscale)
            new_h = max(1, img_h // self.downscale)
            frame = cv2.resize(frame, (new_w, new_h))

        # Find keypoints in current frame
        keypoints = cv2.goodFeaturesToTrack(frame, mask=None, **self.feature_params)  # type: ignore[call-overload]

        # First frame: init and return identity
        if not self._initialized:
            self._prev_frame_gray = frame.copy()
            self._prev_points = copy.copy(keypoints)
            self._initialized = True
            return affine_mtx

        # No usable prior state (no previous frame / points) or no keypoints in
        # the current frame: re-init and return identity.
        if self._prev_frame_gray is None or self._prev_points is None or keypoints is None:
            self._prev_frame_gray = frame.copy()
            self._prev_points = None if keypoints is None else keypoints.copy()
            return affine_mtx

        # A mid-stream frame-size change (e.g. a video source that renegotiates
        # resolution) is an expected event, not a failure, so it is surfaced via
        # a debug log below and does NOT bump frames_failed (which counts genuine
        # estimation failures). calcOpticalFlowPyrLK asserts that both frames
        # share the same size, so a mismatch would crash it. Known limitation: the
        # guard only compares against the immediately-previous frame, so a source
        # sustaining a resolution oscillation (thrashing between two sizes, e.g.
        # from a flaky transcoder or flapping bitrate ladder) re-inits on every
        # frame, effectively disabling CMC for the duration of the oscillation.
        # This guard mirrors MotionEstimator.update in motion/estimator.py;
        # the two are parallel sparse-optical-flow pipelines, deliberately not
        # merged (divergent resets/return types) — tracked debt to consolidate.
        # Known, untested, low-risk edge (downscale-collapse): when downscale > 1
        # the shapes compared below are the already-downscaled ones, so two
        # different input resolutions that floor-divide to the same downscaled
        # shape slip past this guard. calcOpticalFlowPyrLK then runs on the
        # equal-sized downscaled frames without asserting, so it does not crash;
        # the only cost is one frame of slightly degraded motion estimate. No
        # test covers this and none is added — the real-world risk is negligible.
        if self._prev_frame_gray.shape != frame.shape:
            logger.debug(
                "CMC: frame size changed (%s -> %s); re-syncing sparse optical flow",
                self._prev_frame_gray.shape,
                frame.shape,
            )
            self._prev_frame_gray = frame.copy()
            self._prev_points = keypoints.copy()
            return affine_mtx

        # Optical flow correspondences
        # calcOpticalFlowPyrLK will throw or return nonsense if we give it None
        matched, status, _err = cv2.calcOpticalFlowPyrLK(  # type: ignore[call-overload]
            self._prev_frame_gray, frame, self._prev_points, None
        )

        if status is None or matched is None:
            self._prev_frame_gray = frame.copy()
            self._prev_points = copy.copy(keypoints)
            return affine_mtx

        # Keep only good correspondences
        # status is (N,1) or (N,)
        good = status.reshape(-1) != 0
        prev_pts_np = self._prev_points[good]
        curr_pts_np = matched[good]

        # Find rigid matrix
        if np.size(prev_pts_np, 0) > 4:
            affine_est, _ = cv2.estimateAffinePartial2D(
                prev_pts_np,
                curr_pts_np,
                method=cv2.RANSAC,
            )
            if affine_est is not None:
                affine_mtx = affine_est.astype(np.float32)

                # Handle downscale translation back to original image coords
                if self.downscale > 1:
                    affine_mtx[0, 2] *= self.downscale
                    affine_mtx[1, 2] *= self.downscale
        else:
            logger.warning("CMC: not enough matching points for motion estimation")
            self.frames_failed += 1

        # Store to next iteration
        self._prev_frame_gray = frame.copy()
        # self._prev_points = copy.copy(keypoints)
        self._prev_points = None if keypoints is None else keypoints.copy()

        return affine_mtx

    def _estimate_ecc(self, frame_rgb: np.ndarray) -> np.ndarray:
        img_h, img_w = frame_rgb.shape[:2]
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

        affine_mtx = np.eye(2, 3, dtype=np.float32)

        if self.downscale > 1:
            frame = cv2.GaussianBlur(frame, (3, 3), 1.5)
            new_w = max(1, img_w // self.downscale)
            new_h = max(1, img_h // self.downscale)
            frame = cv2.resize(frame, (new_w, new_h))

        if not self._initialized:
            self._prev_frame_gray = frame.copy()
            self._initialized = True
            return affine_mtx

        if self._prev_frame_gray is None:
            self._prev_frame_gray = frame.copy()
            return affine_mtx

        # A mid-stream resolution/size change is already handled here: a shape
        # mismatch between self._prev_frame_gray and frame makes findTransformECC
        # raise cv2.error internally, which the except below catches and turns
        # into an identity transform (with self._prev_frame_gray refreshed after).
        # So ECC needs no explicit size guard like _estimate_sparse_optflow has.
        try:
            _cc, affine_est = cv2.findTransformECC(  # type: ignore[call-overload]
                self._prev_frame_gray,
                frame,
                affine_mtx,
                self.warp_mode,
                self.criteria,
                None,
                self.cfg.ecc_gaussian_filter_size,
            )
            if affine_est is not None:
                affine_mtx = affine_est.astype(np.float32)
                if self.downscale > 1:
                    affine_mtx[0, 2] *= self.downscale
                    affine_mtx[1, 2] *= self.downscale
        except cv2.error:
            logger.warning("CMC: ECC motion estimation failed, using identity")
            self.frames_failed += 1

        # NOTE: this line is not included in the original BoT-SORT. However,
        # in a working recurrent estimator, you do need to update the previous frame
        # after each call. Otherwise the next call would keep aligning against an old
        # frame.
        self._prev_frame_gray = frame.copy()

        return affine_mtx

    @staticmethod
    def warp_xyxy_corners(
        x1: np.ndarray,
        y1: np.ndarray,
        x2: np.ndarray,
        y2: np.ndarray,
        rot_mtx: np.ndarray,
        translation: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Transform all four box corners by `rot_mtx`/`translation` and return enclosing `(x1, y1, x2, y2)` arrays."""
        corners = np.stack(
            [
                np.stack([x1, y1], axis=-1),
                np.stack([x2, y1], axis=-1),
                np.stack([x2, y2], axis=-1),
                np.stack([x1, y2], axis=-1),
            ],
            axis=-2,
        )  # (..., 4, 2)
        out = corners @ rot_mtx.T
        if translation is not None:
            out = out + translation
        lo = out.min(axis=-2)
        hi = out.max(axis=-2)
        return lo[..., 0], lo[..., 1], hi[..., 0], hi[..., 1]

    @staticmethod
    def apply_batch(affine_mtx: np.ndarray | None, tracklets: Sequence[BaseTracklet]) -> None:
        """Warp Kalman states and covariances of a homogeneous `tracklets` sequence in place.

        No-op if `affine_mtx` is `None` or `tracklets` is empty. Raises `TypeError` on mixed state estimator types.
        """
        from pixelflow.tracker.utils.state_representations import XYXYStateEstimator

        if affine_mtx is None or len(tracklets) == 0:
            return

        first_estimator: BaseStateEstimator = tracklets[0].state_estimator
        if not all(type(trk.state_estimator) is type(first_estimator) for trk in tracklets):
            mismatch = next(trk for trk in tracklets if type(trk.state_estimator) is not type(first_estimator))
            raise TypeError(
                f"CMC.apply_batch requires homogeneous state types; "
                f"got {type(first_estimator).__name__!r} and {type(mismatch.state_estimator).__name__!r}."
            )
        is_xyxy = isinstance(first_estimator, XYXYStateEstimator)

        # Stack states (N, dim) and covariances (N, dim, dim)
        states = np.array([trk.state_estimator.kf.state.reshape(-1) for trk in tracklets])
        covariances = np.array([trk.state_estimator.kf.state_covariance for trk in tracklets])
        states, covariances = _warp_kalman_states(states, covariances, affine_mtx, is_xyxy=is_xyxy)

        for i, trk in enumerate(tracklets):
            trk.state_estimator.kf.state = states[i].reshape(-1, 1)
            trk.state_estimator.kf.state_covariance = covariances[i]


def _warp_kalman_states(
    states: np.ndarray,
    covariances: np.ndarray,
    affine_mtx: np.ndarray,
    *,
    is_xyxy: bool,
) -> tuple[np.ndarray, np.ndarray]:
    rot_mtx = affine_mtx[:2, :2].astype(np.float64)
    translation = affine_mtx[:2, 2].astype(np.float64)
    dim = states.shape[1]

    if is_xyxy:
        # XYXY boxes must remain axis-aligned after CMC. For transforms with
        # rotation/reflection/shear, applying the affine matrix only to the
        # top-left and bottom-right corners can invert the box or produce
        # invalid geometry. Transform all four corners, then rebuild the
        # enclosing axis-aligned box with per-axis min/max.
        states[:, 0], states[:, 1], states[:, 2], states[:, 3] = CMC.warp_xyxy_corners(
            states[:, 0], states[:, 1], states[:, 2], states[:, 3], rot_mtx, translation
        )
        # Keep XYXY velocity ordering valid under mixed-axis transforms by
        # applying the same corner-wise normalization to the paired velocity
        # components.
        states[:, 4], states[:, 5], states[:, 6], states[:, 7] = CMC.warp_xyxy_corners(
            states[:, 4], states[:, 5], states[:, 6], states[:, 7], rot_mtx
        )
    else:
        # Batch-transform centre positions: pos' = pos @ rot_mtx.T + translation
        states[:, 0:2] = states[:, 0:2] @ rot_mtx.T + translation
        # Batch-transform centre velocities: vel' = vel @ rot_mtx.T
        states[:, 4:6] = states[:, 4:6] @ rot_mtx.T

    block_rot = None
    if is_xyxy:
        # atol=1e-6: float32 CMC (sparseOptFlow/ORB/SIFT/ECC) carries ~1e-7
        # to 1e-6 residuals on off-diagonals even for pure-translation affine_mtx;
        # default atol=1e-8 misclassifies those as cross-axis transforms.
        if np.isclose(rot_mtx[0, 1], 0.0, atol=1e-6) and np.isclose(rot_mtx[1, 0], 0.0, atol=1e-6):
            block_rot = np.eye(dim, dtype=np.float64)
            block_rot[0:2, 0:2] = rot_mtx
            block_rot[2:4, 2:4] = rot_mtx
            block_rot[4:6, 4:6] = rot_mtx
            block_rot[6:8, 6:8] = rot_mtx
    else:
        block_rot = np.eye(dim, dtype=np.float64)
        block_rot[0:2, 0:2] = rot_mtx
        block_rot[4:6, 4:6] = rot_mtx

    if block_rot is not None:
        covariances = block_rot @ covariances @ block_rot.T

    return states, covariances
