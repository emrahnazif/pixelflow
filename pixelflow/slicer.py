import warnings

import numpy as np
from typing import List, Literal, Tuple, Callable, Optional
from .arrays import box_iou_batch, box_ios_batch
from .detections import Detections, Detection
from .masks import shift_masks
from .transforms.detections import _translate_detection

__all__ = ["SlicedInference", "auto_slice_size"]


class SlicedInference:
    """Tile large images into overlapping slices, run a detector on each, and merge predictions.

    Overlap ratios are clamped to `[0.0, 0.9]`; `merge_mode` is `'nms'` or `'nmm'`.
    `ios_threshold` suppresses smaller same-class boxes largely contained inside larger ones.
    """

    def __init__(
        self,
        slice_height: int = 640,
        slice_width: int = 640,
        overlap_ratio_h: float = 0.2,
        overlap_ratio_w: float = 0.2,
        iou_threshold: float = 0.5,
        ios_threshold: float = 0.9,
        merge_mode: Literal['nms', 'nmm'] = 'nms',
        min_slice_area_ratio: Optional[float] = None
    ):
        self.slice_height = slice_height
        self.slice_width = slice_width
        self.overlap_ratio_h = max(0, min(overlap_ratio_h, 0.9))
        self.overlap_ratio_w = max(0, min(overlap_ratio_w, 0.9))
        self.iou_threshold = iou_threshold
        self.ios_threshold = ios_threshold
        self.merge_mode = merge_mode
        if min_slice_area_ratio is not None:
            warnings.warn(
                "SlicedInference(min_slice_area_ratio=...) has no effect and will be removed.",
                DeprecationWarning,
                stacklevel=2,
            )
        
        # Calculate step sizes based on overlap
        # From the clamped ratios, and at least 1 px: an overlap of 1.0 made the step 0 and
        # generate_slices never advanced.
        self.step_height = max(1, int(slice_height * (1 - self.overlap_ratio_h)))
        self.step_width = max(1, int(slice_width * (1 - self.overlap_ratio_w)))
    
    def generate_slices(self, image_height: int, image_width: int) -> List[Tuple[int, int, int, int, int]]:
        """Return `(x1, y1, x2, y2, slice_id)` tiles covering `(image_height, image_width)` in row-major order."""
        slices = []
        slice_id = 0
        
        y = 0
        while y < image_height:
            x = 0
            while x < image_width:
                # Calculate slice boundaries
                x1 = x
                y1 = y
                x2 = min(x + self.slice_width, image_width)
                y2 = min(y + self.slice_height, image_height)
                
                slices.append((x1, y1, x2, y2, slice_id))
                slice_id += 1
                
                # Move to next horizontal position
                if x2 >= image_width:
                    break
                x += self.step_width
            
            # Move to next vertical position
            if y2 >= image_height:
                break
            y += self.step_height
        
        return slices
    
    def shift_predictions(self, predictions: Detections, offset_x: int, offset_y: int, slice_id: int,
                          image_shape: Optional[Tuple[int, int]] = None) -> Detections:
        """Return a copy of `predictions` shifted by `(offset_x, offset_y)` with `metadata['slice_id']` set.

        When `image_shape=(H, W)` is given, raster masks are placed on a full-image canvas.
        """
        shifted_results = Detections()
        for pred in predictions:
            shifted = pred.copy()
            _translate_detection(shifted, offset_x, offset_y, canvas_shape=image_shape)
            shifted.metadata = {**(pred.metadata or {}), 'slice_id': slice_id}
            shifted_results.add_detection(shifted)
        return shifted_results

    def calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        """Return Intersection over Union (IoU) for two XYXY boxes."""
        # Calculate intersection area
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 < x1 or y2 < y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        
        # Calculate union area
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        if union <= 0:
            return 0.0
        
        return intersection / union
    
    def calculate_ios(self, box1: List[float], box2: List[float]) -> float:
        """Return Intersection over Smaller area (IoS) for two XYXY boxes."""
        # Calculate intersection area
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 < x1 or y2 < y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        
        # Calculate smaller area
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        smaller_area = min(area1, area2)
        
        if smaller_area <= 0:
            return 0.0
        
        return intersection / smaller_area
    
    def are_adjacent_slices(self, slice_id1: int, slice_id2: int, slices: List[Tuple]) -> bool:
        """Return whether two distinct slices touch or overlap."""
        if slice_id1 == slice_id2:
            return False
        
        slice1 = slices[slice_id1]
        slice2 = slices[slice_id2]
        
        # Check if slices overlap or touch
        x_overlap = not (slice1[2] < slice2[0] or slice2[2] < slice1[0])
        y_overlap = not (slice1[3] < slice2[1] or slice2[3] < slice1[1])
        
        return x_overlap and y_overlap
    
    def merge_predictions(self, all_predictions: List[Detection], slices: List[Tuple]) -> Detections:
        """Merge shifted slice predictions via NMS or NMM using IoU, IoS, and slice adjacency.

        Never merges different classes, or `class_id=None` detections with distinct `text`.
        """
        if not all_predictions:
            return Detections()

        # Sort predictions by confidence (descending)
        sorted_preds = sorted(all_predictions, key=lambda x: x.confidence or 0, reverse=True)
        boxes = np.array([p.bbox for p in sorted_preds], dtype=np.float64)
        iou_matrix = box_iou_batch(boxes, boxes)
        ios_matrix = box_ios_batch(boxes, boxes)
        slice_ids = [
            p.metadata.get('slice_id', -1) if p.metadata else -1
            for p in sorted_preds
        ]

        merged_results = Detections()
        suppressed = set()

        for i, pred_i in enumerate(sorted_preds):
            if i in suppressed:
                continue

            merge_candidates = [pred_i]
            slice_i = slice_ids[i]

            for j in range(i + 1, len(sorted_preds)):
                if j in suppressed:
                    continue

                pred_j = sorted_preds[j]

                # Never merge different classes; for unnamed detections (e.g. OCR),
                # never merge distinct text strings.
                if pred_i.class_id != pred_j.class_id:
                    continue
                if (
                    pred_i.class_id is None
                    and pred_i.text is not None
                    and pred_j.text is not None
                    and pred_i.text != pred_j.text
                ):
                    continue

                iou = float(iou_matrix[i, j])
                ios = float(ios_matrix[i, j])
                slice_j = slice_ids[j]
                adjacent = (
                    self.are_adjacent_slices(slice_i, slice_j, slices)
                    if slice_i >= 0 and slice_j >= 0
                    else False
                )

                should_suppress = False
                if adjacent and iou > self.iou_threshold * 0.7:
                    should_suppress = True
                elif not adjacent and iou > self.iou_threshold:
                    should_suppress = True
                elif ios > self.ios_threshold:
                    should_suppress = True

                if should_suppress:
                    suppressed.add(j)
                    if self.merge_mode == 'nmm' and adjacent:
                        merge_candidates.append(pred_j)

            if self.merge_mode == 'nmm' and len(merge_candidates) > 1:
                merged_results.add_detection(self._merge_boxes(merge_candidates))
            else:
                merged_results.add_detection(pred_i)

        return merged_results
    
    def _merge_boxes(self, predictions: List[Detection]) -> Detection:
        # Use confidence as weight
        weights = np.array([p.confidence or 1.0 for p in predictions])
        weights = weights / weights.sum()
        
        # Weighted average of box coordinates
        merged_bbox = np.zeros(4)
        for pred, weight in zip(predictions, weights):
            merged_bbox += np.array(pred.bbox) * weight
        
        merged_bbox = merged_bbox.tolist()
        
        # Use highest confidence detection as base, preserving all fields
        max_conf_pred = max(predictions, key=lambda x: x.confidence or 0)
        merged = max_conf_pred.copy(share_masks=True)
        merged.bbox = merged_bbox
        return merged
    
    def predict(
        self,
        image: np.ndarray,
        detector_func: Callable,
        verbose: bool = False,
        **detector_kwargs
    ) -> Detections:
        """Run `detector_func(slice_img, **detector_kwargs)` over every slice and return merged `Detections`.

        Raises `TypeError` if `detector_func` does not return a `Detections` instance.
        """
        image_height, image_width = image.shape[:2]
        
        # Generate slices
        slices = self.generate_slices(image_height, image_width)
        
        if verbose:
            print(f"Generated {len(slices)} slices for {image_width}x{image_height} image")
        
        # Run inference on each slice
        all_predictions = []
        
        for x1, y1, x2, y2, slice_id in slices:
            # Extract slice from image
            slice_img = image[y1:y2, x1:x2]
            
            # Run detector
            slice_results = detector_func(slice_img, **detector_kwargs)
            
            # A raw model output here used to become empty Detections, so a detector that
            # forgot its converter returned nothing for the whole image and said nothing.
            if not isinstance(slice_results, Detections):
                raise TypeError(
                    f"detector_func must return pixelflow Detections, got "
                    f"{type(slice_results).__name__}. Convert the model's output inside it, "
                    f"for example with pf.from_mayaku(...)."
                )

            # Shift coordinates to full image space. Raster masks stay slice-sized until
            # after the merge: most duplicates are dropped there, and an image-sized
            # canvas each (2.5 MB at 1920x1280) would be allocated only to be discarded.
            shifted_results = self.shift_predictions(slice_results, x1, y1, slice_id)
            
            # Collect all predictions
            all_predictions.extend(shifted_results.detections)
            
            if verbose:
                print(f"Slice {slice_id}: {len(slice_results)} detections")
        
        if verbose:
            print(f"Total predictions before merging: {len(all_predictions)}")
        
        # Merge predictions
        merged_results = self.merge_predictions(all_predictions, slices)

        # Raster masks of the detections that survived go onto image-sized canvases,
        # at the corner of the slice they came from.
        for detection in merged_results:
            if detection.masks and detection.metadata and 'slice_id' in detection.metadata:
                sx, sy = slices[detection.metadata['slice_id']][:2]
                detection.masks = [
                    shift_masks([mask], sx, sy, (image_height, image_width))[0]
                    if isinstance(mask, np.ndarray) else mask
                    for mask in detection.masks
                ]
        
        if verbose:
            print(f"Predictions after merging: {len(merged_results)}")
        
        return merged_results


def auto_slice_size(image_height: int, image_width: int, target_size: int = 640) -> Tuple[int, int]:
    """Return aspect-preserving `(slice_height, slice_width)` clamped to `[320, image_dim]`."""
    # Calculate aspect ratio
    aspect_ratio = image_width / image_height
    
    # Adjust slice dimensions to maintain aspect ratio
    if aspect_ratio > 1:  # Wider image
        slice_width = target_size
        slice_height = int(target_size / aspect_ratio)
    else:  # Taller image
        slice_height = target_size
        slice_width = int(target_size * aspect_ratio)
    
    # Ensure minimum size
    slice_height = max(slice_height, 320)
    slice_width = max(slice_width, 320)
    
    # Don't make slices larger than the image
    slice_height = min(slice_height, image_height)
    slice_width = min(slice_width, image_width)
    
    return slice_height, slice_width