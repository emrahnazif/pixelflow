# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/core/cbiou/tracker.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: PixelFlow Detections in and out; see pixelflow/tracker/UPSTREAM.md.
# ------------------------------------------------------------------------

import warnings
import numpy as np

from pixelflow.detections import Detections
from pixelflow.tracker.botsort.tracker import BoTSORT
from pixelflow.tracker.botsort.tracklet import BoTSORTTracklet
from pixelflow.tracker.botsort.utils import _fuse_score, get_alive_tracklets
from pixelflow.tracker.utils.base_tracklet import BaseTracklet
from pixelflow.tracker.utils.iou import BIoU
from pixelflow.tracker.utils.state_representations import BaseStateEstimator, XCYCWHStateEstimator


class CBIoU(BoTSORT):
    """Cascaded-Buffered IoU (C-BIoU) tracker using two buffered-IoU stages (`buffer_ratio_first`, `buffer_ratio_second`).

    Does not use camera motion compensation; detections with confidence `<= 0.1` are ignored.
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
        instant_first_frame_activation: bool = True,
        state_estimator_class: type[BaseStateEstimator] = XCYCWHStateEstimator,
        buffer_ratio_first: float = 0.3,
        buffer_ratio_second: float = 0.5,
    ) -> None:
        super().__init__(
            lost_track_buffer=lost_track_buffer,
            frame_rate=frame_rate,
            track_activation_threshold=track_activation_threshold,
            minimum_consecutive_frames=minimum_consecutive_frames,
            minimum_iou_threshold_first_assoc=minimum_iou_threshold_first_assoc,
            minimum_iou_threshold_second_assoc=minimum_iou_threshold_second_assoc,
            minimum_iou_threshold_unconfirmed_assoc=minimum_iou_threshold_unconfirmed_assoc,
            high_conf_det_threshold=high_conf_det_threshold,
            enable_cmc=False,
            instant_first_frame_activation=instant_first_frame_activation,
            state_estimator_class=state_estimator_class,
        )
        self.iou_first = BIoU(buffer_ratio=buffer_ratio_first)
        self.iou_second = BIoU(buffer_ratio=buffer_ratio_second)
        self.buffer_ratio_first = buffer_ratio_first
        self.buffer_ratio_second = buffer_ratio_second

    def _biou_matrix(
        self,
        tracklets: list[BoTSORTTracklet],
        boxes: np.ndarray,
        iou: BIoU,
        tracklet_boxes_by_id: dict[int, np.ndarray],
    ) -> np.ndarray:
        if len(tracklets) == 0:
            track_boxes = np.empty((0, 4))
        else:
            try:
                track_boxes = np.array([tracklet_boxes_by_id[id(t)] for t in tracklets])
            except KeyError as exc:
                raise KeyError(
                    f"tracklet id {exc.args[0]} missing from the per-frame decode-once box cache; "
                    "tracklet_boxes_by_id must contain every tracklet passed to this helper "
                    "(it is built from self.tracks once per update())"
                ) from exc
        return iou.compute(track_boxes, boxes)

    def _warn_if_cmc_matrix_unused(self, cmc_transform: np.ndarray | None) -> None:
        if cmc_transform is not None:
            warnings.warn(
                f"{type(self).__name__}.update() received an cmc_transform argument but does not use it.",
                UserWarning,
                stacklevel=3,
            )

    def update(
        self,
        detections: Detections,
        frame: np.ndarray | None = None,
        timestamp: float | None = None,
        *,
        cmc_transform: np.ndarray | None = None,
    ) -> Detections:
        """Associate `detections` via cascaded BIoU matching and return a copy with `tracker_id` set.

        Ignores `frame` and `cmc_transform` (warns if either is passed).
        """
        detection_boxes, confidences = self._to_arrays(detections)
        timing = self._predict_timing(timestamp)
        if timing.skip_update:
            return self._result(detections)
        self._warn_if_frame_unused(frame)
        self._warn_if_cmc_matrix_unused(cmc_transform)
        self.frame_id += 1

        if len(self.tracks) == 0 and len(detections) == 0:
            return self._result(detections)

        out_det_indices: list[int] = []
        out_tracker_ids: list[int] = []

        # Predict new locations for existing tracks
        self._predict_tracklets(self.tracks, timing)

        # Ghost-ID prevention: budget-only filter before association (variable-FPS only).
        # At fixed frame rate the frame-count budget is enforced post-association, so
        # tracks keep their last-frame re-association opportunity.
        _budget = self._lost_track_time_budget(timing, self.maximum_time_without_update)
        if _budget is not None:
            self.tracks = [
                t
                for t in self.tracks
                if BaseTracklet.within_lost_track_budget(
                    t,
                    maximum_frames_without_update=self.maximum_frames_without_update,
                    maximum_time_without_update=_budget,
                )
            ]

        # Split detections into high / low / discarded by confidence
        high_mask = confidences >= self.high_conf_det_threshold
        low_mask = (confidences > 0.1) & (~high_mask)
        high_indices = np.where(high_mask)[0]
        low_indices = np.where(low_mask)[0]
        high_boxes = detection_boxes[high_indices]
        low_boxes = detection_boxes[low_indices]
        high_scores = confidences[high_indices]

        # Split tracks into confirmed, unconfirmed, and lost.
        # After predict(), time_since_update == 1 means "tracked"; > 1 means "lost".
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

        # Cache each tracklet's predicted state bbox once per update. Track state
        # is unchanged across the three association stages: a track matched in an
        # earlier stage never re-enters a later one, and C-BIoU performs no CMC.
        # Recomputing get_state_bbox() per stage would be redundant, so all stages
        # read boxes from this map keyed by ``id()``.
        predicted_state_boxes = {id(track): track.get_state_bbox() for track in self.tracks}

        # Step 1: associate high-confidence detections to confirmed + lost tracks.
        # Paper b1 (small buffer); BIoU fused with detection scores.
        strack_pool = confirmed_tracks + lost_tracks
        iou_matrix = self._biou_matrix(strack_pool, high_boxes, self.iou_first, predicted_state_boxes)
        iou_matrix = _fuse_score(self.iou_first.normalize_for_fusion(iou_matrix), high_scores)
        matched, unmatched_pool, unmatched_high = self._get_associated_indices(
            iou_matrix, self.minimum_iou_threshold_first_assoc
        )

        for row, col in matched:
            track = strack_pool[row]
            track.update(high_boxes[col])
            if track.number_of_successful_updates >= self.minimum_consecutive_frames and track.tracker_id == -1:
                track.tracker_id = self._allocate_tracker_id()
            out_det_indices.append(int(high_indices[col]))
            out_tracker_ids.append(track.tracker_id)

        # Step 2: associate low-confidence detections to remaining *tracked* tracks
        # only (excluding lost tracks). Paper b2 (large buffer); no score fusion.
        remaining_tracked = [strack_pool[i] for i in unmatched_pool if strack_pool[i].time_since_update == 1]
        iou_matrix = self._biou_matrix(remaining_tracked, low_boxes, self.iou_second, predicted_state_boxes)
        matched, _, unmatched_low = self._get_associated_indices(iou_matrix, self.minimum_iou_threshold_second_assoc)

        for row, col in matched:
            track = remaining_tracked[row]
            track.update(low_boxes[col])
            if track.number_of_successful_updates >= self.minimum_consecutive_frames and track.tracker_id == -1:
                track.tracker_id = self._allocate_tracker_id()
            out_det_indices.append(int(low_indices[col]))
            out_tracker_ids.append(track.tracker_id)

        # Unmatched low-confidence detections (output with tracker_id=-1)
        for det_local_idx in sorted(unmatched_low):
            out_det_indices.append(int(low_indices[det_local_idx]))
            out_tracker_ids.append(-1)

        # Step 3: match unconfirmed tracks with remaining unmatched high-confidence
        # detections (ByteTrack lifecycle; reuses b1 / iou_first).
        # Unmatched unconfirmed tracks are removed (not kept as lost).
        unmatched_high_list = sorted(unmatched_high)
        unmatched_uc_indices: list[int] = list(range(len(unconfirmed_tracks)))

        if len(unconfirmed_tracks) > 0 and len(unmatched_high_list) > 0:
            uh_boxes = high_boxes[unmatched_high_list]
            uh_scores = high_scores[unmatched_high_list]
            iou_matrix = self._biou_matrix(unconfirmed_tracks, uh_boxes, self.iou_first, predicted_state_boxes)
            iou_matrix = _fuse_score(self.iou_first.normalize_for_fusion(iou_matrix), uh_scores)
            matched_uc, unmatched_uc_indices, remaining_uh = self._get_associated_indices(
                iou_matrix, self.minimum_iou_threshold_unconfirmed_assoc
            )

            for row, col in matched_uc:
                track = unconfirmed_tracks[row]
                orig_high_idx = unmatched_high_list[col]
                track.update(high_boxes[orig_high_idx])
                if track.number_of_successful_updates >= self.minimum_consecutive_frames and track.tracker_id == -1:
                    track.tracker_id = self._allocate_tracker_id()
                out_det_indices.append(int(high_indices[orig_high_idx]))
                out_tracker_ids.append(track.tracker_id)

            # Only remaining unmatched high-conf dets proceed to spawning
            unmatched_high = [unmatched_high_list[i] for i in remaining_uh]

        # Remove unmatched unconfirmed tracks (following original ByteTrack)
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
