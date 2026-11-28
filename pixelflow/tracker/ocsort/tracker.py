# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/core/ocsort/tracker.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: PixelFlow Detections in and out; RGB frames; see pixelflow/tracker/UPSTREAM.md.
# ------------------------------------------------------------------------

import warnings
import numpy as np
from scipy.optimize import linear_sum_assignment

from pixelflow.detections import Detections
from pixelflow.tracker.base import BaseTracker
from pixelflow.tracker.ocsort.tracklet import OCSORTTracklet
from pixelflow.tracker.ocsort.utils import _build_direction_consistency_matrix_batch
from pixelflow.tracker.utils.base_tracklet import BaseTracklet
from pixelflow.tracker.utils.cmc import CMC, CMCConfig, CMCMethod
from pixelflow.tracker.utils.iou import BaseIoU, IoU
from pixelflow.tracker.utils.predict_timing import PredictTiming
from pixelflow.tracker.utils.state_representations import (
    BaseStateEstimator,
    XCYCSRStateEstimator,
)


class OCSORT(BaseTracker):
    """OC-SORT observation-centric tracker (direction consistency, last-observation recovery, ORU, optional CMC).

    Only detections with confidence `>= high_conf_det_threshold` enter association; others return `tracker_id=None`.
    """

    def __init__(
        self,
        lost_track_buffer: int = 30,
        frame_rate: float = 30.0,
        minimum_consecutive_frames: int = 3,
        minimum_iou_threshold: float = 0.3,
        direction_consistency_weight: float = 0.2,
        high_conf_det_threshold: float = 0.6,
        delta_t: int = 3,
        state_estimator_class: type[BaseStateEstimator] = XCYCSRStateEstimator,
        iou: BaseIoU | None = None,
        enable_cmc: bool = False,
        *,
        cmc_method: CMCMethod = "sparseOptFlow",
        cmc_downscale: int = 2,
    ) -> None:
        self.maximum_frames_without_update = self._compute_maximum_frames_without_update(
            lost_track_buffer=lost_track_buffer,
            frame_rate=frame_rate,
        )
        self.maximum_time_without_update: float = lost_track_buffer / 30.0
        self.minimum_consecutive_frames = minimum_consecutive_frames
        self.minimum_iou_threshold = minimum_iou_threshold
        self.direction_consistency_weight = direction_consistency_weight
        self.high_conf_det_threshold = high_conf_det_threshold
        self.delta_t = delta_t

        self.tracks: list[OCSORTTracklet] = []
        self.frame_count = 0
        self.state_estimator_class = state_estimator_class
        self.iou = iou if iou is not None else IoU()
        self._reset_id_allocator()

        self.enable_cmc = enable_cmc
        self.cmc = CMC(CMCConfig(method=cmc_method, downscale=cmc_downscale)) if enable_cmc else None
        self._warned_cmc_without_frame = False

        self._init_timestamp_state(frame_rate)

    def _get_associated_indices(
        self,
        iou_matrix: np.ndarray,
        direction_consistency_matrix: np.ndarray | None,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        matched_indices = []
        n_tracks, n_detections = iou_matrix.shape
        unmatched_tracks = set(range(n_tracks))
        unmatched_detections = set(range(n_detections))
        if n_tracks > 0 and n_detections > 0:
            # Find optimal assignment using scipy.optimize.linear_sum_assignment.
            # ``direction_consistency_matrix is None`` is the weight-0 sentinel passed
            # by ``update()``: cost is IoU alone (bounded finite matrix ⇒
            # ``iou + 0.0 * matrix == iou``). Guard the invariant so a caller that
            # passes ``None`` while a nonzero weight is configured gets a loud error
            # instead of a silently dropped direction term.
            if direction_consistency_matrix is None:
                if self.direction_consistency_weight != 0:
                    raise ValueError(
                        "direction_consistency_matrix is None but direction_consistency_weight is "
                        f"{self.direction_consistency_weight}; None is only valid when the weight is 0 "
                        "(IoU-only association)."
                    )
                cost_matrix = iou_matrix
            else:
                cost_matrix = iou_matrix + self.direction_consistency_weight * direction_consistency_matrix
            row_indices, col_indices = linear_sum_assignment(cost_matrix, maximize=True)
            for row, col in zip(row_indices, col_indices):
                if iou_matrix[row, col] >= self.minimum_iou_threshold:
                    matched_indices.append((row, col))
                    unmatched_tracks.remove(row)
                    unmatched_detections.remove(col)

        # Return sorted lists for deterministic order across CPython versions.
        return matched_indices, sorted(unmatched_tracks), sorted(unmatched_detections)

    def _spawn_new_tracklets(self, boxes: np.ndarray) -> None:
        for xyxy in boxes:
            self.tracks.append(
                OCSORTTracklet(
                    xyxy,
                    delta_t=self.delta_t,
                    state_estimator_class=self.state_estimator_class,
                )
            )

    def update(
        self,
        detections: Detections,
        frame: np.ndarray | None = None,
        timestamp: float | None = None,
    ) -> Detections:
        """Associate `detections` via OCM/OCR and return a copy with `tracker_id` populated.

        Pass RGB `frame` when `enable_cmc=True` (warns if passed with `enable_cmc=False`).
        """
        detection_boxes_full, confidences_full = self._to_arrays(detections)
        if not self.enable_cmc or self.cmc is None:
            self._warn_if_frame_unused(frame)
        timing = self._predict_timing(timestamp)
        if timing.skip_update:
            return self._result(detections)

        if len(self.tracks) == 0 and len(detections) == 0:
            return self._result(detections)

        # Only high-confidence detections enter association/spawning below (OC-SORT
        # has no ByteTrack-style low-confidence recovery stage). Low-confidence
        # detections still need one row in the output, so their indices are kept
        # separately instead of dropping them from `detections` outright.
        # A detection without a confidence counts as 1.0 (see `_to_arrays`), so it
        # is high-confidence for any threshold up to 1.
        high_mask = confidences_full >= self.high_conf_det_threshold
        high_indices = np.where(high_mask)[0]
        low_indices = np.where(~high_mask)[0]

        # Subset arrays are indexed *locally* (position within `high_indices`), unlike
        # ByteTrack's same-named full-length arrays -- `high_indices[i]` maps back to
        # the caller's detection index. Named `high_*` to match BoT-SORT/CBIoU.
        high_boxes = detection_boxes_full[high_indices]
        high_scores = confidences_full[high_indices]

        # Collect (detection_index, tracker_id) pairs; assembled into
        # the output once at the end.
        out_det_indices: list[int] = []
        out_tracker_ids: list[int] = []

        # Predicted boxes may alias live Kalman state (see state_to_bbox's Note in
        # state_representations.py) rather than being fresh copies. The only
        # mutation allowed between this call and the decode step further down is
        # the CMC warp in _compensate_camera_motion, and when it runs the cache is
        # discarded and the warped states are decoded again. Anything else that
        # mutates tracklet/Kalman state here would silently change the cached values.
        predicted_boxes_by_tracklet = self._predict_tracklets(self.tracks, timing, return_predictions=True)

        # Ghost-ID prevention: only prune before association in variable-FPS mode.
        # At fixed frame rate the same frame-count check runs post-association, so
        # tracks keep their last-frame re-association opportunity.
        if self._lost_track_time_budget(timing, self.maximum_time_without_update) is not None:
            self.tracks = self._prune_expired_tracklets(timing)

        cmc_applied = self._compensate_camera_motion(frame, high_boxes)

        # The cache is empty either because predict was skipped (duplicate
        # timestamp) or because self.tracks was empty when predicted; in both
        # cases decode the tracklets' current states instead. Applied CMC also
        # invalidates it: the states were warped after predict() returned.
        predicted_boxes = np.array(
            [predicted_boxes_by_tracklet[t] for t in self.tracks]
            if not (timing.skip_predict or cmc_applied)
            else [t.get_state_bbox() for t in self.tracks]
        )
        iou_matrix = self.iou.compute(predicted_boxes, high_boxes)

        # Skip the direction-consistency computation entirely when it carries no
        # weight. Bit-identical: the matrix is finite and bounded, so the old
        # ``iou_matrix + 0.0 * matrix`` reduces exactly to ``iou_matrix``.
        direction_consistency_matrix = (
            self._compute_direction_consistency_matrix(high_boxes, high_scores)
            if self.direction_consistency_weight != 0
            else None
        )

        # 1st association (OCM)
        matched_indices, unmatched_tracks, unmatched_detections = self._get_associated_indices(
            iou_matrix, direction_consistency_matrix
        )

        for row, col in matched_indices:
            self.tracks[row].update(high_boxes[col], timing)
            tid = self.tracks[row].resolve_tracker_id(
                self.minimum_consecutive_frames,
                self.frame_count,
                self._allocate_tracker_id,
            )
            out_det_indices.append(int(high_indices[col]))
            out_tracker_ids.append(tid)

        # 2nd chance association (OCR)
        if len(unmatched_detections) > 0 and len(unmatched_tracks) > 0:
            last_observation_of_tracks = np.array([self.tracks[t].last_observation for t in unmatched_tracks])
            # OCR uses standard IoU per the OC-SORT paper (configured variant applies to the primary OCM pass only).
            ocr_iou_matrix = IoU().compute(
                last_observation_of_tracks,
                high_boxes[unmatched_detections],
            )
            ocr_matched, _ocr_unmatched_tracks, ocr_unmatched_dets = self._get_associated_indices(
                ocr_iou_matrix, np.zeros_like(ocr_iou_matrix)
            )

            for ocr_row, ocr_col in ocr_matched:
                track_idx = unmatched_tracks[ocr_row]
                det_idx = unmatched_detections[ocr_col]
                self.tracks[track_idx].update(high_boxes[det_idx], timing)
                tid = self.tracks[track_idx].resolve_tracker_id(
                    self.minimum_consecutive_frames,
                    self.frame_count,
                    self._allocate_tracker_id,
                )
                out_det_indices.append(int(high_indices[det_idx]))
                out_tracker_ids.append(tid)

            remaining_indices = [unmatched_detections[i] for i in ocr_unmatched_dets]
            self._spawn_new_tracklets(high_boxes[remaining_indices])
            for det_idx in remaining_indices:
                out_det_indices.append(int(high_indices[det_idx]))
                out_tracker_ids.append(-1)
        else:
            self._spawn_new_tracklets(high_boxes[unmatched_detections])
            for det_idx in unmatched_detections:
                out_det_indices.append(int(high_indices[det_idx]))
                out_tracker_ids.append(-1)

        # Low-confidence detections never entered association or spawning above, but
        # the output must still include one row per input detection (matching the
        # documented update() contract and SORT/ByteTrack behaviour). BoT-SORT, CBIoU
        # and McByte are stricter: they discard detections with confidence <= 0.1
        # outright, so those rows never reach their output at all.
        for det_idx in low_indices:
            out_det_indices.append(int(det_idx))
            out_tracker_ids.append(-1)

        # Post-association budget prune: removes tracks that exceeded budget after predict
        self.tracks = self._prune_expired_tracklets(timing)

        self.frame_count += 1
        # In PixelFlow every input detection comes back (see BaseTracker._result), so the
        # low_indices loop above is redundant here; it is kept to stay in step with upstream.
        return self._result(detections, out_det_indices, out_tracker_ids)

    def reset(self) -> None:
        """Clear all tracks, CMC state, and reset ID allocation to 1."""
        self.tracks = []
        self.frame_count = 0
        self._last_timestamp = None
        self._reset_id_allocator()
        if self.cmc is not None:
            self.cmc.reset()

    def _compensate_camera_motion(self, frame: np.ndarray | None, detection_boxes: np.ndarray) -> bool:
        if not self.enable_cmc or self.cmc is None:
            return False
        if frame is None:
            if not self._warned_cmc_without_frame:
                warnings.warn(
                    f"{type(self).__name__} has enable_cmc=True but update() received frame=None; "
                    "camera motion compensation is skipped for that step. Pass the current video "
                    "frame as update(frame=...). This warning is shown once per tracker instance.",
                    UserWarning,
                    stacklevel=3,
                )
                self._warned_cmc_without_frame = True
            return False
        affine_mtx = self.cmc.estimate(frame, detection_boxes if len(detection_boxes) > 0 else None)
        # ``CMC.estimate`` returns an exact identity on the first frame and when
        # estimation fails. Warping by it is a no-op, so skip it and keep the
        # predicted boxes cached by ``_predict_tracklets`` valid.
        if np.array_equal(affine_mtx, np.eye(2, 3)):
            return False
        CMC.apply_batch(affine_mtx, self.tracks)
        OCSORTTracklet.apply_camera_motion_batch(self.tracks, affine_mtx)
        return True

    def _prune_expired_tracklets(self, timing: PredictTiming) -> list[OCSORTTracklet]:
        seconds_budget = self._lost_track_time_budget(timing, self.maximum_time_without_update)
        if seconds_budget is not None:
            return [
                tracklet
                for tracklet in self.tracks
                if BaseTracklet.within_lost_track_budget(
                    tracklet,
                    maximum_frames_without_update=self.maximum_frames_without_update,
                    maximum_time_without_update=seconds_budget,
                )
            ]
        return [
            tracklet for tracklet in self.tracks if tracklet.time_since_update <= self.maximum_frames_without_update
        ]

    def _compute_direction_consistency_matrix(self, detection_boxes: np.ndarray, confidences: np.ndarray) -> np.ndarray:
        tracklet_velocities = np.array(
            [t.velocity if t.velocity is not None else np.array([0.0, 0.0]) for t in self.tracks]
        )
        reference_boxes = np.array(
            [
                previous_obs if (previous_obs := t.get_k_previous_obs()) is not None else t.last_observation
                for t in self.tracks
            ]
        )
        velocity_mask = np.array(
            [t.velocity is not None for t in self.tracks],
            dtype=np.float32,
        )[:, np.newaxis]
        matrix = _build_direction_consistency_matrix_batch(
            tracklet_velocities=tracklet_velocities,
            reference_boxes=reference_boxes,
            detection_boxes=detection_boxes,
            velocity_mask=velocity_mask,
        )
        matrix *= confidences[np.newaxis, :]
        return matrix
