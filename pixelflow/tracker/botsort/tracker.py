# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/core/botsort/tracker.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: PixelFlow Detections in and out; RGB frames; ReID removed; see pixelflow/tracker/UPSTREAM.md.
# ------------------------------------------------------------------------

import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment

from pixelflow.detections import Detections
from pixelflow.tracker.base import BaseTracker
from pixelflow.tracker.botsort.tracklet import BoTSORTTracklet
from pixelflow.tracker.botsort.utils import _fuse_score, get_alive_tracklets
from pixelflow.tracker.utils.cmc import CMC, CMCConfig, CMCMethod
from pixelflow.tracker.utils.iou import BaseIoU, IoU
from pixelflow.tracker.utils.state_representations import (
    BaseStateEstimator,
    XCYCWHStateEstimator,
)


class BoTSORT(BaseTracker):
    """BoT-SORT multi-object tracker using score-fused IoU association and optional camera motion compensation (CMC).

    Pass either `frame` (when `enable_cmc=True`) or a precomputed `(2, 3)` `cmc_transform`
    to `update()`; passing both raises `ValueError`.
    """

    def __init__(
        self,
        lost_track_buffer: int = 30,
        frame_rate: float = 30.0,
        track_activation_threshold: float = 0.7,
        minimum_consecutive_frames: int = 2,
        minimum_iou_threshold_first_assoc: float = 0.2,
        minimum_iou_threshold_second_assoc: float = 0.5,
        minimum_iou_threshold_unconfirmed_assoc: float = 0.3,
        high_conf_det_threshold: float = 0.6,
        enable_cmc: bool = True,
        cmc_method: CMCMethod = "sparseOptFlow",
        cmc_downscale: int = 2,
        instant_first_frame_activation: bool = True,
        state_estimator_class: type[BaseStateEstimator] = XCYCWHStateEstimator,
        iou: BaseIoU | None = None,
    ) -> None:
        self.maximum_frames_without_update = self._compute_maximum_frames_without_update(
            lost_track_buffer=lost_track_buffer,
            frame_rate=frame_rate,
        )
        self.maximum_time_without_update: float = lost_track_buffer / 30.0
        self.minimum_consecutive_frames = minimum_consecutive_frames
        self.minimum_iou_threshold_first_assoc = minimum_iou_threshold_first_assoc
        self.minimum_iou_threshold_second_assoc = minimum_iou_threshold_second_assoc
        self.minimum_iou_threshold_unconfirmed_assoc = minimum_iou_threshold_unconfirmed_assoc
        self.track_activation_threshold = track_activation_threshold
        self.high_conf_det_threshold = high_conf_det_threshold
        self.instant_first_frame_activation = instant_first_frame_activation
        self.tracks: list[BoTSORTTracklet] = []
        self.state_estimator_class = state_estimator_class
        self.iou = iou if iou is not None else IoU()
        self.frame_id: int = 0
        self._reset_id_allocator()

        self.enable_cmc = enable_cmc
        self.cmc = CMC(CMCConfig(method=cmc_method, downscale=cmc_downscale)) if enable_cmc else None
        self._warned_cmc_without_frame = False

        self._init_timestamp_state(frame_rate)

    @staticmethod
    def _validate_cmc_matrix(cmc_transform: np.ndarray) -> np.ndarray:
        try:
            matrix = np.asarray(cmc_transform)
        except ValueError as exc:
            raise ValueError(
                f"cmc_transform must be a numeric array of shape (2, 3); conversion failed: {exc}"
            ) from exc
        if matrix.dtype.kind not in "iuf":
            raise ValueError(f"cmc_transform must contain real numbers, got dtype {matrix.dtype}")
        if matrix.shape != (2, 3):
            hint = (
                "; 3x3 homographies are not accepted, pass the per-frame previous-to-current 2x3 affine"
                if matrix.shape == (3, 3)
                else ""
            )
            raise ValueError(f"cmc_transform must have shape (2, 3), got {matrix.shape}{hint}")
        if not np.isfinite(matrix).all():
            raise ValueError("cmc_transform contains non-finite values (NaN or inf)")
        return matrix.astype(np.float64)

    def update(
        self,
        detections: Detections,
        frame: np.ndarray | None = None,
        timestamp: float | None = None,
        *,
        cmc_transform: np.ndarray | None = None,
    ) -> Detections:
        """Associate `detections` and return a copy with `tracker_id` populated.

        Supply at most one of RGB `frame` (internal CMC when `enable_cmc=True`) or
        keyword-only `(2, 3)` `cmc_transform`; detections with confidence `<= 0.1` are ignored.
        """
        detection_boxes, confidences = self._to_arrays(detections)
        if frame is not None and cmc_transform is not None:
            raise ValueError(
                "update() received both frame and cmc_transform; pass frame for the internal CMC estimate "
                "or cmc_transform for a precomputed transform, not both"
            )
        if cmc_transform is not None:
            cmc_transform = self._validate_cmc_matrix(cmc_transform)
        timing = self._predict_timing(timestamp)
        if timing.skip_update:
            return self._result(detections)
        self.frame_id += 1

        if len(self.tracks) == 0 and len(detections) == 0:
            return self._result(detections)

        out_det_indices: list[int] = []
        out_tracker_ids: list[int] = []

        # Predict new locations for existing tracks
        self._predict_tracklets(self.tracks, timing)

        # Ghost-ID prevention: budget-only filter before association.
        # Keeps immature tracks alive for matching; full lifecycle prune runs after.
        _budget = self._lost_track_time_budget(timing, self.maximum_time_without_update)
        self._prune_lost_tracks(timing)

        # Split indices into high / low / discarded by confidence
        high_mask = confidences >= self.high_conf_det_threshold
        low_mask = (confidences > 0.1) & (~high_mask)

        high_indices = np.where(high_mask)[0]
        low_indices = np.where(low_mask)[0]

        high_boxes = detection_boxes[high_indices]
        low_boxes = detection_boxes[low_indices]
        high_scores = confidences[high_indices]

        # Split tracks into confirmed, unconfirmed, and lost.
        # After predict(), time_since_update == 1 means the track was matched in
        # the previous frame ("tracked"), while time_since_update > 1 means the
        # track has been unmatched for multiple frames ("lost").
        confirmed_tracks: list[BoTSORTTracklet] = []
        unconfirmed_tracks: list[BoTSORTTracklet] = []
        lost_tracks: list[BoTSORTTracklet] = []
        for track in self.tracks:
            if track.time_since_update > 1:
                lost_tracks.append(track)
            elif track.tracker_id != -1 or track.number_of_successful_updates >= self.minimum_consecutive_frames:
                # Maturity is sticky: a track that already holds a real
                # tracker_id (e.g. an instant-activated first-frame track) stays
                # confirmed even before it reaches minimum_consecutive_frames.
                # On a miss it is kept as a confirmed (then eventually lost)
                # track rather than discarded as an unconfirmed one.
                confirmed_tracks.append(track)
            else:
                unconfirmed_tracks.append(track)

        # CMC: apply to all predicted tracks before association
        # A precomputed cmc_transform is applied regardless of enable_cmc, which only
        # controls the internal frame-based estimator (self.cmc).
        H: np.ndarray | None = None
        if cmc_transform is not None:
            H = cmc_transform
            if self.cmc is not None:
                # Motion for this step is compensated externally; drop the internal
                # estimator's previous-frame state so a later frame-based call
                # re-initializes instead of re-applying motion already compensated.
                self.cmc.reset()
        elif self.cmc is not None and frame is not None:
            mask_boxes = high_boxes if len(high_boxes) > 0 else None
            H = self.cmc.estimate(frame, mask_boxes)
        elif self.cmc is not None and not self._warned_cmc_without_frame:
            # PixelFlow change: warn once, as OC-SORT does, instead of skipping CMC silently.
            warnings.warn(
                f"{type(self).__name__} has enable_cmc=True but update() received neither frame nor "
                "cmc_transform; camera motion compensation is skipped. Pass the current video frame as "
                "update(frame=...), or create the tracker with enable_cmc=False. This warning is shown "
                "once per tracker instance.",
                UserWarning,
                stacklevel=2,
            )
            self._warned_cmc_without_frame = True
        CMC.apply_batch(H, self.tracks)  # None (no CMC this step) is a no-op

        # Cache each tracklet's predicted state bbox once per update. Track state
        # is unchanged across the three association stages: a track matched in an
        # earlier stage never re-enters a later one, and the CMC adjustment above
        # is already applied. Recomputing get_state_bbox() per stage would be
        # redundant, so all stages read boxes from this map keyed by ``id()``.
        predicted_state_boxes = {id(track): track.get_state_bbox() for track in self.tracks}

        # Step 1: associate high-confidence detections to confirmed + lost tracks.
        # Lost tracks are included here (following the original ByteTrack), and
        # IoU is fused with detection scores.
        strack_pool = confirmed_tracks + lost_tracks
        similarity_matrix = self._association_similarity(strack_pool, high_boxes, predicted_state_boxes, high_scores)
        matched, unmatched_pool, unmatched_high = self._get_associated_indices(
            similarity_matrix, self.minimum_iou_threshold_first_assoc
        )

        for row, col in matched:
            self._assign_track_detection(
                strack_pool[row],
                high_boxes[col],
                int(high_indices[col]),
                out_det_indices,
                out_tracker_ids,
            )

        # Step 2: associate low-confidence detections to remaining *tracked* tracks
        # only (excluding lost tracks, following the original ByteTrack).
        remaining_tracked = [strack_pool[i] for i in unmatched_pool if strack_pool[i].time_since_update == 1]
        iou_matrix = self._get_iou_matrix(remaining_tracked, low_boxes, predicted_state_boxes)
        matched, _, unmatched_low = self._get_associated_indices(iou_matrix, self.minimum_iou_threshold_second_assoc)

        for row, col in matched:
            self._assign_track_detection(
                remaining_tracked[row],
                low_boxes[col],
                int(low_indices[col]),
                out_det_indices,
                out_tracker_ids,
            )

        # Unmatched low-confidence detections
        for det_local_idx in sorted(unmatched_low):
            out_det_indices.append(int(low_indices[det_local_idx]))
            out_tracker_ids.append(-1)

        # Step 3: match unconfirmed tracks with remaining unmatched high-confidence
        # detections (with score fusing, following the original ByteTrack).
        # Unmatched unconfirmed tracks are removed (not kept as lost).
        unmatched_high_list = sorted(unmatched_high)
        unmatched_uc_indices: list[int] = list(range(len(unconfirmed_tracks)))

        if len(unconfirmed_tracks) > 0 and len(unmatched_high_list) > 0:
            uh_boxes = high_boxes[unmatched_high_list]
            uh_scores = high_scores[unmatched_high_list]
            similarity_matrix = self._association_similarity(
                unconfirmed_tracks, uh_boxes, predicted_state_boxes, uh_scores
            )

            matched_uc, unmatched_uc_indices, remaining_uh = self._get_associated_indices(
                similarity_matrix, self.minimum_iou_threshold_unconfirmed_assoc
            )

            for row, col in matched_uc:
                orig_high_idx = unmatched_high_list[col]
                self._assign_track_detection(
                    unconfirmed_tracks[row],
                    high_boxes[orig_high_idx],
                    int(high_indices[orig_high_idx]),
                    out_det_indices,
                    out_tracker_ids,
                )

            # Only remaining unmatched high-conf dets proceed to spawning
            unmatched_high = [unmatched_high_list[i] for i in remaining_uh]

        # Remove unmatched unconfirmed tracks (following original ByteTrack,
        # which marks them as removed rather than keeping them as lost).
        if len(unmatched_uc_indices) > 0:
            remove_ids = {id(unconfirmed_tracks[i]) for i in unmatched_uc_indices}
            self.tracks = [t for t in self.tracks if id(t) not in remove_ids]

        # Spawn new tracks from unmatched high-confidence detections
        self._spawn_new_tracks(
            detection_boxes,
            confidences,
            unmatched_high,
            high_indices,
            out_det_indices,
            out_tracker_ids,
            is_first_frame=(self.frame_id == 1),
        )

        # Full lifecycle prune: removes immature+unmatched and any remaining expired
        self.tracks = get_alive_tracklets(
            tracklets=self.tracks,
            maximum_frames_without_update=self.maximum_frames_without_update,
            minimum_consecutive_frames=self.minimum_consecutive_frames,
            maximum_time_without_update=_budget,
        )

        # Detections at confidence 0.1 or less are not in out_det_indices: they get None.
        return self._result(detections, out_det_indices, out_tracker_ids)

    def _assign_track_detection(
        self,
        track: BoTSORTTracklet,
        bbox: np.ndarray,
        global_det_index: int,
        out_det_indices: list[int],
        out_tracker_ids: list[int],
    ) -> None:
        track.update(bbox)
        if track.number_of_successful_updates >= self.minimum_consecutive_frames and track.tracker_id == -1:
            track.tracker_id = self._allocate_tracker_id()
        out_det_indices.append(global_det_index)
        out_tracker_ids.append(track.tracker_id)

    def _association_similarity(
        self,
        tracklets: list[BoTSORTTracklet],
        boxes: np.ndarray,
        tracklet_boxes_by_id: dict[int, np.ndarray],
        scores: np.ndarray,
    ) -> np.ndarray:
        iou_sim_raw = self.iou.normalize_for_fusion(self._get_iou_matrix(tracklets, boxes, tracklet_boxes_by_id))
        return _fuse_score(iou_sim_raw, scores)

    def _get_iou_matrix(
        self,
        tracklets: list[BoTSORTTracklet],
        detections: np.ndarray,
        tracklet_boxes_by_id: dict[int, np.ndarray],
        *,
        metric: BaseIoU | None = None,
    ) -> np.ndarray:
        if len(tracklets) == 0:
            tracklet_boxes = np.empty((0, 4))
        else:
            try:
                tracklet_boxes = np.array([tracklet_boxes_by_id[id(tracklet)] for tracklet in tracklets])
            except KeyError as exc:
                raise KeyError(
                    f"tracklet id {exc.args[0]} missing from the per-frame decode-once box cache; "
                    "tracklet_boxes_by_id must contain every tracklet passed to this helper "
                    "(it is built from self.tracks once per update())"
                ) from exc
        return (metric or self.iou).compute(tracklet_boxes, detections)

    def _get_associated_indices(
        self,
        similarity_matrix: np.ndarray,
        min_similarity_thresh: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        matched_indices = []
        n_tracks, n_detections = similarity_matrix.shape
        unmatched_tracks = set(range(n_tracks))
        unmatched_detections = set(range(n_detections))

        if n_tracks > 0 and n_detections > 0:
            row_indices, col_indices = linear_sum_assignment(similarity_matrix, maximize=True)
            for row, col in zip(row_indices, col_indices):
                if similarity_matrix[row, col] >= min_similarity_thresh:
                    matched_indices.append((row, col))
                    unmatched_tracks.remove(row)
                    unmatched_detections.remove(col)

        # Return sorted lists for deterministic order across Python runtimes.
        return matched_indices, sorted(unmatched_tracks), sorted(unmatched_detections)

    def _spawn_new_tracks(
        self,
        detection_boxes: np.ndarray,
        confidences: np.ndarray,
        unmatched_high_local: list[int],
        high_indices: np.ndarray,
        out_det_indices: list[int],
        out_tracker_ids: list[int],
        is_first_frame: bool = False,
    ) -> None:
        for det_local_idx in unmatched_high_local:
            global_idx = int(high_indices[det_local_idx])
            conf = float(confidences[global_idx])
            out_det_indices.append(global_idx)
            if conf >= self.track_activation_threshold:
                tracklet = BoTSORTTracklet(
                    initial_bbox=detection_boxes[global_idx],
                    state_estimator_class=self.state_estimator_class,
                )
                if is_first_frame and self.instant_first_frame_activation:
                    tracklet.tracker_id = self._allocate_tracker_id()
                self.tracks.append(tracklet)
                out_tracker_ids.append(tracklet.tracker_id)
            else:
                out_tracker_ids.append(-1)

    def reset(self) -> None:
        """Clear all tracks, CMC state, and reset ID allocation to 1."""
        self.tracks = []
        self.frame_id = 0
        self._last_timestamp = None
        self._reset_id_allocator()
        if self.cmc is not None:
            self.cmc.reset()

