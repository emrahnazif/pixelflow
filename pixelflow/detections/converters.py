"""Converters from external ML framework outputs and plain arrays into `Detections`."""

import cv2
import warnings
import numpy as np
from typing import (List, Dict, Any, Union, Optional)
from pixelflow.arrays import to_numpy
from pixelflow.labels import get_label_info
from pixelflow.validators import round_coord, validate_segments

__all__ = [
    "from_arrays",
    "from_florence2",
    "from_detectron2",
    "from_mayaku",
    "from_ultralytics",
    "from_transformers",
    "from_sam",
    "from_supervision",
    "from_rfdetr",
    "from_falcon_perception",
    "from_efficienttam",
    "from_easyocr"
]


def _build_keypoints(kpt_data, kp_names):
    from .detections import KeyPoint

    return [
        KeyPoint(
            x=kpt[0], y=kpt[1], id=idx,
            name=kp_names[idx] if kp_names and idx < len(kp_names) else None,
            confidence=float(kpt[2]),
        )
        for idx, kpt in enumerate(kpt_data)
    ]


def _hull_bbox(points):
    xs, ys = zip(*points)
    return [min(xs), min(ys), max(xs), max(ys)]


def _detection_from_quad(quad, text, confidence=None):
    from .detections import Detection

    detection = Detection(segments=quad, text=text, confidence=confidence)
    if detection.segments is None or len(detection.segments) != 4:
        return None

    detection.bbox = _hull_bbox(detection.segments)
    return detection


def _flat_coord_lists(nested):
    if nested is None:
        return

    # A flat run of numbers is a polygon in itself.
    if not isinstance(nested, (list, tuple)):
        return
    if all(isinstance(v, (int, float)) for v in nested):
        if nested:
            yield list(nested)
        return

    for item in nested:
        yield from _flat_coord_lists(item)


# Florence-2 tasks whose `labels` are category names drawn from a vocabulary, so
# they belong in `class_name`. Every other region task returns a free-form string
# the model wrote or the caller supplied as a phrase, which belongs in `text`:
# <DENSE_REGION_CAPTION> describes ("a red car parked"), <OCR_WITH_REGION>
# transcribes, and <CAPTION_TO_PHRASE_GROUNDING> and
# <REFERRING_EXPRESSION_SEGMENTATION> hand back the caller's own words located in
# the image. None of those is a class, and putting them in `class_name` made that
# field mean two things.
#
# The output shapes cannot tell these apart - <OD> and <DENSE_REGION_CAPTION> both
# return {"bboxes": [...], "labels": [...]} - so this branches on task_prompt,
# which the caller passes in. Unrecognised tasks fall to `text`: Florence-2 is a
# captioning model whose region tasks emit prose by default, and a category name
# sitting in `text` is inert, where prose in `class_name` mints fake class_ids and
# leaks into the crossings class-name map.
# <OPEN_VOCABULARY_DETECTION> cannot reach the vocabulary branch yet - it returns
# `bboxes_labels`/`polygons_labels` rather than `labels`, so it raises before the
# routing runs. It is listed anyway so that whoever adds that branch gets the
# routing for free rather than having to rediscover this decision.
_FLORENCE2_VOCABULARY_TASKS = frozenset((
    '<OD>',
    '<REGION_PROPOSAL>',
    '<OPEN_VOCABULARY_DETECTION>',
))

# Tasks the processor post-processes as "pure_text": they return a string with no
# geometry at all, so there is nothing to locate. Declared beside the set above so
# that everything known about a task prompt lives in one place.
_FLORENCE2_TEXT_ONLY_TASKS = frozenset((
    '<CAPTION>',
    '<DETAILED_CAPTION>',
    '<MORE_DETAILED_CAPTION>',
    '<OCR>',  # Pure OCR without regions
    '<REGION_TO_CATEGORY>',
    '<REGION_TO_DESCRIPTION>',
    '<REGION_TO_OCR>',
))


def _florence2_label_fields(label, label_to_id, names_a_class):
    if names_a_class:
        return {"class_id": label_to_id[label], "class_name": label}
    return {"text": label}


def from_florence2(
    parsed_result: Dict[str, Any],
    task_prompt: str,
    image_size: Union[tuple, None] = None
):
    """Convert `processor.post_process_generation()` output for Florence-2 into `Detections`.

    Vocabulary tasks (`<OD>`, `<REGION_PROPOSAL>`) populate `class_id`/`class_name`;
    captioning/grounding/OCR tasks populate `text`. Text-only tasks raise `ValueError`.
    """
    from .detections import Detections, Detection

    detections_obj = Detections()

    # Validate that task_prompt exists in parsed_result
    if task_prompt not in parsed_result:
        raise ValueError(
            f"Task prompt '{task_prompt}' not found in parsed_result. "
            f"Available keys: {list(parsed_result.keys())}"
        )

    # Reject text-only tasks
    if task_prompt in _FLORENCE2_TEXT_ONLY_TASKS:
        raise ValueError(
            f"Task '{task_prompt}' returns text only and cannot be converted to Detections. "
            f"Text-only tasks: {sorted(_FLORENCE2_TEXT_ONLY_TASKS)}"
        )

    # Extract the task-specific data
    task_data = parsed_result[task_prompt]

    # Whether this task's labels name a class or are free-form strings. See
    # _FLORENCE2_VOCABULARY_TASKS for why this branches on the prompt and not the shape.
    names_a_class = task_prompt in _FLORENCE2_VOCABULARY_TASKS

    # Sequential class IDs give stable colours per class. Only meaningful when the
    # labels are a vocabulary and repeat; for captions every label is unique, so an
    # id would just be the row number dressed up as a class.
    label_to_id = {}
    if names_a_class:
        for label in task_data.get('labels') or []:
            label_to_id.setdefault(label, len(label_to_id))

    # Handle different task types based on available data fields
    if 'bboxes' in task_data and 'labels' in task_data:
        # Detection tasks: <OD>, <REGION_PROPOSAL>, <CAPTION_TO_PHRASE_GROUNDING>,
        # <DENSE_REGION_CAPTION> - all the same shape, told apart by task_prompt.
        bboxes = task_data['bboxes']
        labels = task_data['labels']
        scores = task_data.get('scores', None)  # Optional confidence scores

        for idx, (bbox, label) in enumerate(zip(bboxes, labels)):
            confidence = float(scores[idx]) if scores is not None else 1.0

            # Florence-2 bboxes are already in XYXY format [x1, y1, x2, y2]
            detection = Detection(
                bbox=[float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
                confidence=confidence,
                **_florence2_label_fields(label, label_to_id, names_a_class)
            )
            detections_obj.add_detection(detection)

    elif 'quad_boxes' in task_data and 'labels' in task_data:
        # <OCR_WITH_REGION>: the processor builds labels from inst["text"], and each
        # quad_box is a flat [x1, y1, x2, y2, x3, y3, x4, y4] run of corners. Same
        # treatment as from_easyocr - the quad is kept because rotated text is the
        # normal case and bbox alone throws the orientation away.
        for quad, label in zip(task_data['quad_boxes'], task_data['labels']):
            # Pair the flat run into [x, y]; _detection_from_quad rounds and validates.
            points = [quad[i:i + 2] for i in range(0, len(quad) - 1, 2)]
            detection = _detection_from_quad(points, label, confidence=1.0)
            if detection is None:
                warnings.warn(
                    f"Skipping Florence-2 OCR region with unusable geometry: {quad!r}"
                )
                continue
            detections_obj.add_detection(detection)

    elif 'polygons' in task_data and 'labels' in task_data:
        # Segmentation tasks: <REFERRING_EXPRESSION_SEGMENTATION>
        # polygons[i] holds every polygon belonging to instance i, each a flat
        # [x1,y1,x2,y2,...] list. Nesting depth varies between Florence-2
        # versions, so _flat_coord_lists normalises it.
        polygons = task_data['polygons']
        labels = task_data['labels']

        for poly_nested, label in zip(polygons, labels):
            # Every polygon for this instance is kept — an instance split by
            # occlusion has more than one, and dropping the rest loses geometry.
            all_polygons = []
            for coords in _flat_coord_lists(poly_nested):
                points = [
                    (round_coord(coords[i]), round_coord(coords[i + 1]))
                    for i in range(0, len(coords) - 1, 2)
                ]
                if points:
                    all_polygons.append(points)

            if not all_polygons:
                continue

            detection = Detection(
                # The hull spans every polygon of the instance, not just the first.
                bbox=_hull_bbox([p for poly in all_polygons for p in poly]),
                segments=all_polygons[0],  # segments holds a single polygon
                masks=all_polygons,        # masks keeps every part
                confidence=1.0,
                **_florence2_label_fields(label, label_to_id, names_a_class)
            )
            detections_obj.add_detection(detection)

    else:
        # Unknown task format
        raise ValueError(
            f"Unsupported Florence-2 task format for '{task_prompt}'. "
            f"Available data fields: {list(task_data.keys())}. "
            f"Expected 'bboxes+labels', 'quad_boxes+labels' or 'polygons+labels'."
        )

    return detections_obj


def from_arrays(boxes, scores, class_ids=None, masks=None, keypoints=None, labels=None,
                texts=None, segments=None):
    """Convert plain NumPy/Torch arrays into `Detections`.

    `boxes` must be `(N, 4)` absolute pixel XYXY; `scores` is `(N,)`; optional
    `class_ids`, `masks` `(N, H, W)`, `keypoints` `(N, K, 3)`, `texts`, and `segments`
    must match `len(boxes)`. `labels` resolves class/keypoint names.
    """
    from .detections import Detections, Detection

    detections_obj = Detections()

    boxes = to_numpy(boxes)
    scores = to_numpy(scores)
    class_ids = to_numpy(class_ids)
    masks = to_numpy(masks)
    keypoints = to_numpy(keypoints)
    # texts and segments stay in whatever sequence they arrived in. numpy would turn
    # strings into `numpy.str_` and would collapse polygons of differing vertex counts
    # into an object array, so neither gains anything from the round-trip.

    count = len(boxes)
    for name, array in (("scores", scores), ("class_ids", class_ids),
                        ("masks", masks), ("keypoints", keypoints),
                        ("texts", texts), ("segments", segments)):
        if array is not None and len(array) != count:
            raise ValueError(
                f"{name} describes {len(array)} detections but boxes describes {count}"
            )

    for i in range(count):
        # A model that locates without naming has no class_id, and `get_label_info`
        # already answers (None, None) for one -- so an unnamed detection costs no branch
        # here beyond not casting None to int.
        class_id = int(class_ids[i]) if class_ids is not None else None
        class_name, kp_names = get_label_info(labels, class_id)

        kpts = _build_keypoints(keypoints[i], kp_names) if keypoints is not None else None

        # Handed over raw: `Detection.segments` is a validating property, and normalizing
        # here as well would run the numpy round-trip twice on a per-frame path.
        detections_obj.add_detection(Detection(
            bbox=boxes[i].tolist(),
            masks=[masks[i].astype(bool)] if masks is not None else None,
            segments=segments[i] if segments is not None else None,
            keypoints=kpts,
            class_id=class_id,
            class_name=class_name,
            confidence=float(scores[i]),
            # str() rather than the value itself, so a caller who did pass a numpy array
            # of strings gets `str` out. An empty read is content; only None is absence.
            text=None if texts is None or texts[i] is None else str(texts[i]),
        ))

    return detections_obj


def from_detectron2(detectron2_results: Dict[str, Any], labels=None):
    """Convert Detectron2 `DefaultPredictor` output (`{"instances": ...}`) into `Detections`.

    Pass `labels` (list of names, `{id: name}` dict, or rich label dicts) to populate `class_name` and keypoint names.
    """
    from .detections import Detections, Detection
    
    detections_obj = Detections()
    
    # Get instances and ensure they're on CPU for processing
    instances = detectron2_results["instances"].to("cpu")
    
    # Check if we have any instances
    if len(instances) == 0:
        return detections_obj

    # Extract prediction data
    # Bounding boxes - Detectron2 uses XYXY format
    boxes = instances.pred_boxes.tensor.numpy() if instances.has("pred_boxes") else None
    
    # Confidence scores
    scores = instances.scores.numpy() if instances.has("scores") else None
    
    # Class IDs  
    classes = instances.pred_classes.numpy() if instances.has("pred_classes") else None
    
    # Segmentation masks
    masks = None
    if instances.has("pred_masks"):
        masks = instances.pred_masks.numpy()
    
    # Keypoints if available
    keypoints = None
    if instances.has("pred_keypoints"):
        keypoints = instances.pred_keypoints.numpy()

    # Iterate over each detection
    for i in range(len(instances)):
        # Extract bounding box in XYXY format
        bbox = boxes[i].tolist() if boxes is not None else None
        
        # Extract confidence score
        confidence = float(scores[i]) if scores is not None else None
        
        # Extract class ID
        class_id = int(classes[i]) if classes is not None else None

        # Extract class name and keypoint names from labels
        class_name, kp_names = get_label_info(labels, class_id)

        # Handle segmentation masks
        mask = None
        if masks is not None:
            mask_data = masks[i].astype(bool)
            mask = mask_data

        # Handle keypoints if available
        # keypoints[i] has shape (K, 3): x, y, confidence
        kpts = _build_keypoints(keypoints[i], kp_names) if keypoints is not None else None
        
        # Create a Detection object
        detection = Detection(
            bbox=bbox,
            masks=[mask] if mask is not None else None,
            segments=None,
            keypoints=kpts,
            class_id=class_id,
            class_name=class_name,
            confidence=confidence
        )

        # Add the detection to the Detections object
        detections_obj.add_detection(detection)

    return detections_obj


def from_mayaku(mayaku_result, labels=None):
    """Convert a single-image Mayaku `Detections` result into PixelFlow `Detections`.

    Pass `labels=predictor.class_names` to resolve the checkpoint's vocabulary.
    """
    r = mayaku_result
    return from_arrays(r.boxes, r.scores, r.labels, masks=r.masks,
                       keypoints=r.keypoints, labels=labels)


def from_ultralytics(ultralytics_results: Union[Any, List[Any]], labels=None):
    """Convert Ultralytics YOLO detection, segmentation, pose, tracking, or OBB results into `Detections`.

    Raises `ValueError` on classification results (use `from_ultralytics_classification`).
    `labels` overrides `result.names` and supplies pose keypoint names.
    """
    from .detections import Detections, Detection

    detections_obj = Detections()

    # Handle empty results
    if not ultralytics_results:
        return detections_obj

    # Handle both single result and list of results
    if isinstance(ultralytics_results, list):
        # Get the first result (YOLO returns a list with one result per image)
        result = ultralytics_results[0]
    else:
        # Already a single result object
        result = ultralytics_results

    # A classification model localises nothing, so it has no detections to report.
    # Saying so beats returning an empty Detections, which reads as "the model found
    # nothing" when the model was never asked to find anything.
    if getattr(result, 'probs', None) is not None:
        raise ValueError(
            "this Result carries class probabilities rather than boxes, so it came "
            "from a classification model. Use pf.from_ultralytics_classification()."
        )

    # Handle OBB models (result.boxes is None, detections live in result.obb)
    obb = getattr(result, 'obb', None)
    if (result.boxes is None or len(result.boxes) == 0) and obb is not None and len(obb) > 0:
        obb_np = obb.cpu().numpy()
        xyxy = obb_np.xyxy
        corners = getattr(obb_np, 'xyxyxyxy', None)
        confidences = obb_np.conf
        class_ids = obb_np.cls.astype(int)
        tracker_ids = obb_np.id.astype(int) if getattr(obb_np, 'id', None) is not None else None
        names_map = getattr(result, 'names', None)

        for i in range(len(xyxy)):
            class_id = int(class_ids[i])
            class_name = None
            if labels is not None:
                class_name, _ = get_label_info(labels, class_id)
            elif names_map and class_id in names_map:
                class_name = names_map[class_id]

            detections_obj.add_detection(Detection(
                bbox=xyxy[i].tolist(),
                segments=corners[i] if corners is not None else None,
                class_id=class_id,
                class_name=class_name,
                confidence=float(confidences[i]),
                tracker_id=int(tracker_ids[i]) if tracker_ids is not None else None,
            ))
        return detections_obj

    # Handle case where there are no detections
    if result.boxes is None or len(result.boxes) == 0:
        return detections_obj
    
    # One device-to-host copy, then named fields rather than `data` columns: tracking
    # inserts the track id before conf and cls, and only Ultralytics knows the layout.
    boxes = result.boxes.cpu().numpy()
    xyxy = boxes.xyxy
    confidences = boxes.conf
    class_ids = boxes.cls.astype(int)
    tracker_ids = boxes.id.astype(int) if boxes.id is not None else None
    
    # Check if we have segmentation masks
    has_masks = hasattr(result, 'masks') and result.masks is not None
    
    # Process each detection
    num_detections = len(xyxy)
    
    # Get binary masks if available (shape: [num_masks, height, width])
    binary_masks = None
    orig_shape = None
    if has_masks and hasattr(result.masks, 'data'):
        # Convert masks to numpy arrays
        binary_masks = result.masks.data.cpu().numpy()
        # Get original image shape from masks or result
        if hasattr(result.masks, 'orig_shape'):
            orig_shape = result.masks.orig_shape  # (height, width)
        elif hasattr(result, 'orig_shape'):
            orig_shape = result.orig_shape  # (height, width)

    # Check if we have keypoints (pose estimation)
    has_keypoints = hasattr(result, 'keypoints') and result.keypoints is not None
    keypoints_data = None
    if has_keypoints:
        keypoints_data = result.keypoints.data.cpu().numpy()  # Shape: [N, 17, 3]

    for i in range(num_detections):
        # Basic detection info
        bbox = xyxy[i].tolist()
        confidence = float(confidences[i])
        class_id = int(class_ids[i])
        
        # Extract class name — labels overrides result.names when provided
        class_name = None
        if labels is not None:
            class_name, _ = get_label_info(labels, class_id)
        elif hasattr(result, 'names') and result.names:
            if class_id in result.names:
                class_name = result.names[class_id]
        
        # Get tracker ID if available
        tracker_id = None
        if tracker_ids is not None:
            tracker_id = int(tracker_ids[i])
        
        # Handle masks if available
        masks = None
        segments = None
        if has_masks:
            # Store polygon format (xy) for segments
            # Detection would normalize this anyway; doing it here too means the
            # mask fallback below also gets plain rounded lists.
            segments = validate_segments(result.masks.xy[i])
            
            # Store binary mask if available
            if binary_masks is not None:
                # Get the binary mask for this detection
                mask = binary_masks[i]
                
                # Handle letterbox padding and resize mask to original shape
                if orig_shape is not None and mask.shape[:2] != orig_shape:
                    # YOLO uses letterboxing: it pads to square then resizes
                    # We need to remove padding and resize to original dimensions
                    mask_h, mask_w = mask.shape[:2]  # Should be 640x640
                    orig_h, orig_w = orig_shape  # Original image dimensions
                    
                    # Calculate the scale and padding used by YOLO
                    scale = min(mask_h / orig_h, mask_w / orig_w)
                    new_h, new_w = int(orig_h * scale), int(orig_w * scale)
                    
                    # Calculate padding
                    pad_h = (mask_h - new_h) // 2
                    pad_w = (mask_w - new_w) // 2
                    
                    # Remove padding
                    mask = mask[pad_h:pad_h + new_h, pad_w:pad_w + new_w]
                    
                    # Resize to original dimensions
                    mask = cv2.resize(mask.astype(np.uint8), 
                                    (orig_w, orig_h),  # cv2 uses (width, height)
                                    interpolation=cv2.INTER_NEAREST)
                
                mask = mask.astype(bool)
                masks = [mask]  # Wrap in list for consistency with API
            elif segments is not None:
                # Fallback to polygon format if binary not available
                masks = [segments]

        # Handle keypoints if available (pose estimation)
        keypoints_list = None
        if has_keypoints and keypoints_data is not None:
            # keypoints_data[i] has shape (K, 3): x, y, confidence
            _, kpt_names = get_label_info(labels, class_id)
            keypoints_list = _build_keypoints(keypoints_data[i], kpt_names)

        # Create detection object
        detection = Detection(
            bbox=bbox,
            masks=masks,  # Can be either binary mask or polygon coordinates
            segments=segments,  # Always polygon coordinates
            keypoints=keypoints_list,
            class_id=class_id,
            class_name=class_name,
            confidence=confidence,
            tracker_id=tracker_id
        )
        
        detections_obj.add_detection(detection)

    return detections_obj


def _mask_bbox(mask: np.ndarray) -> Optional[List[int]]:
    rows = np.any(mask, axis=1)
    if not rows.any():
        return None
    cols = np.any(mask, axis=0)
    y1, y2 = int(np.where(rows)[0][0]), int(np.where(rows)[0][-1])
    x1, x2 = int(np.where(cols)[0][0]), int(np.where(cols)[0][-1])
    return [x1, y1, x2, y2]


def from_transformers(transformers_results: Any, labels=None):
    """Convert Hugging Face Transformers `pipeline(...)` or `processor.post_process_*` outputs into `Detections`.

    Pass `labels=model.config.id2label` for integer-label post-processed results.
    """
    from .detections import Detections, Detection

    detections_obj = Detections()
    if transformers_results is None:
        return detections_obj

    # Format B: processor.post_process_* -> dict or 1-element list of dicts with "boxes"/"scores"
    is_post_dict = isinstance(transformers_results, dict) and "boxes" in transformers_results
    is_post_list = (
        isinstance(transformers_results, list)
        and len(transformers_results) > 0
        and isinstance(transformers_results[0], dict)
        and "boxes" in transformers_results[0]
    )
    if is_post_dict or is_post_list:
        if is_post_list:
            if len(transformers_results) > 1:
                raise ValueError(
                    f"{len(transformers_results)} images were passed, and only one can be "
                    "converted -- convert each result separately: "
                    "[pf.from_transformers(r, labels=...) for r in results]"
                )
            result = transformers_results[0]
        else:
            result = transformers_results

        boxes = to_numpy(result["boxes"])
        scores = to_numpy(result.get("scores"))
        raw_labels = result.get("labels")
        text_labels = result.get("text_labels")
        masks = to_numpy(result.get("masks"))

        if len(boxes) == 0:
            return detections_obj

        if hasattr(raw_labels, "detach") or isinstance(raw_labels, np.ndarray):
            raw_labels = to_numpy(raw_labels).tolist()

        label_to_id: Dict[str, int] = {}
        for i in range(len(boxes)):
            score = float(scores[i]) if scores is not None else None
            raw_lbl = raw_labels[i] if raw_labels is not None else None

            if isinstance(raw_lbl, str):
                class_name = raw_lbl
                class_id = label_to_id.setdefault(class_name, len(label_to_id))
            elif raw_lbl is not None:
                class_id = int(raw_lbl)
                class_name, _ = get_label_info(labels, class_id)
                if class_name is None and text_labels is not None and i < len(text_labels):
                    class_name = str(text_labels[i])
            else:
                class_id, class_name = None, None

            det_masks = [masks[i].astype(bool)] if masks is not None else None
            detections_obj.add_detection(Detection(
                bbox=boxes[i].tolist(),
                masks=det_masks,
                class_id=class_id,
                class_name=class_name,
                confidence=score,
            ))
        return detections_obj

    # Format A: pipeline(...) -> list of per-detection dicts with "box" or "mask"
    if isinstance(transformers_results, list):
        if len(transformers_results) == 0:
            return detections_obj
        if not all(isinstance(item, dict) and ("box" in item or "mask" in item) for item in transformers_results):
            raise ValueError(
                "Unrecognized Transformers output format. Expected pipeline() dicts with "
                "'box'/'mask' keys, or a post_process_object_detection() dict with 'boxes'."
            )

        label_to_id = {}
        for item in transformers_results:
            raw_lbl = item.get("label")
            if isinstance(raw_lbl, str):
                class_name = raw_lbl
                class_id = label_to_id.setdefault(class_name, len(label_to_id))
            elif raw_lbl is not None:
                class_id = int(raw_lbl)
                class_name, _ = get_label_info(labels, class_id)
            else:
                class_id, class_name = None, None

            det_masks = None
            mask_val = item.get("mask")
            if mask_val is not None:
                mask_arr = np.asarray(mask_val) > 0
                if mask_arr.ndim == 2:
                    det_masks = [mask_arr]

            box_val = item.get("box")
            if isinstance(box_val, dict):
                bbox = [box_val["xmin"], box_val["ymin"], box_val["xmax"], box_val["ymax"]]
            elif box_val is not None:
                bbox = list(box_val)
            elif det_masks is not None:
                bbox = _mask_bbox(det_masks[0])
            else:
                bbox = None

            score = item.get("score")
            detections_obj.add_detection(Detection(
                bbox=bbox,
                masks=det_masks,
                class_id=class_id,
                class_name=class_name,
                confidence=float(score) if score is not None else None,
            ))
        return detections_obj

    raise ValueError(
        "Unrecognized Transformers output format. Expected pipeline() dicts with "
        "'box'/'mask' keys, or a post_process_object_detection() dict with 'boxes'."
    )


def from_efficienttam(masks, scores):
    """Convert EfficientTAM/SAM `(C, H, W)` masks and `(C,)` scores into `Detections` with tight bboxes."""
    from .detections import Detections, Detection

    detections_obj = Detections()

    masks = to_numpy(masks)
    scores = to_numpy(scores)

    if masks.shape[0] == 0:
        return detections_obj

    for i in range(masks.shape[0]):
        mask = masks[i].astype(bool)

        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)

        if not rows.any():
            continue

        y1, y2 = int(np.where(rows)[0][0]), int(np.where(rows)[0][-1])
        x1, x2 = int(np.where(cols)[0][0]), int(np.where(cols)[0][-1])

        detections_obj.add_detection(Detection(
            bbox=[x1, y1, x2, y2],
            masks=[mask],
            confidence=float(scores[i]),
        ))

    return detections_obj


def from_sam(masks, scores):
    """Convert SAM `(C, H, W)` masks and `(C,)` scores into `Detections` (alias for `from_efficienttam`)."""
    return from_efficienttam(masks, scores)


def from_supervision(
    supervision_detections: Any,
    labels=None,
) -> "Detections":
    """Convert a `supervision.Detections` object into PixelFlow `Detections`.

    Explicit `labels` override `sv_detections.data['class_name']`.
    """
    from .detections import Detections, Detection

    detections_obj = Detections()

    # Check if input has required xyxy attribute
    if not hasattr(supervision_detections, 'xyxy'):
        raise AttributeError(
            "Input must be supervision library's sv.Detections with 'xyxy' attribute"
        )

    xyxy = supervision_detections.xyxy  # shape (n, 4) numpy array

    # Handle empty detections
    if len(xyxy) == 0:
        return detections_obj

    # Extract optional fields from supervision detections
    confidence = getattr(supervision_detections, 'confidence', None)  # Optional, shape (n,) or None
    class_id = getattr(supervision_detections, 'class_id', None)  # Optional, shape (n,) or None
    mask = getattr(supervision_detections, 'mask', None)  # Optional, list of masks or None
    tracker_id = getattr(supervision_detections, 'tracker_id', None)  # Optional, shape (n,) or None
    data = getattr(supervision_detections, 'data', None)
    data_class_names = data.get('class_name') if isinstance(data, dict) else None

    for i in range(len(xyxy)):
        cid = int(class_id[i]) if class_id is not None and class_id[i] is not None else None

        # Resolve class_name: explicit labels override sv.Detections.data['class_name'].
        # Never fabricate str(cid) when no vocabulary or name was supplied.
        class_name, _ = get_label_info(labels, cid)
        if class_name is None and data_class_names is not None and i < len(data_class_names):
            raw_name = data_class_names[i]
            if raw_name is not None:
                class_name = str(raw_name)

        tid = int(tracker_id[i]) if tracker_id is not None and tracker_id[i] is not None else None

        detection = Detection(
            bbox=xyxy[i].tolist(),  # Convert [x1,y1,x2,y2] numpy array to list
            confidence=float(confidence[i]) if confidence is not None else None,
            class_id=cid,
            class_name=class_name,
            tracker_id=tid,
        )

        # Handle masks if present - store as list of mask arrays
        if mask is not None and i < len(mask) and mask[i] is not None:
            detection.masks = [mask[i]]  # Store single mask as list element

        detections_obj.add_detection(detection)

    return detections_obj


def from_rfdetr(
    supervision_detections: Any,
    labels=None,
) -> "Detections":
    """Convert RF-DETR output (`sv.Detections`) into `Detections` (alias for `from_supervision`)."""
    # Delegate to from_supervision for actual conversion
    return from_supervision(supervision_detections, labels=labels)


def from_easyocr(easyocr_results: List[Any]):
    """Convert EasyOCR `readtext(..., detail=1)` results into `Detections`.

    Stores the 4-point quad in `segments`, its hull in `bbox`, and the string in `text`.
    Raises `ValueError` on string-only (`detail=0` / `output_format='json'`) outputs.
    """
    from .detections import Detections

    detections_obj = Detections()

    for item in easyocr_results:
        if isinstance(item, str):
            raise ValueError(
                "EasyOCR returned strings, not located text: readtext() was called with "
                "detail=0 or output_format='json'. pixelflow needs the boxes -- use "
                "detail=1 with output_format='standard' or 'dict'."
            )

        if isinstance(item, dict):
            quad, text, conf = item.get("boxes"), item.get("text"), item.get("confident")
        else:
            # 'standard' and 'free_merge' give (quad, text, confidence) tuples. paragraph=True
            # merges lines and drops the confidence, leaving a 2-element item, and the Arabic
            # path rebuilds every item as a list -- so index rather than unpack.
            quad, text = item[0], item[1]
            conf = item[2] if len(item) > 2 else None

        # The quad arrives in whichever shape EasyOCR used - numpy ints for rotated
        # boxes, Python ints for horizontal ones - and is normalized on the way in.
        detection = _detection_from_quad(quad, text, confidence=conf)
        if detection is None:
            # One degenerate quad should not cost the other 499 regions, so skip it.
            # But every quad failing means this is not EasyOCR output at all, and a
            # silent empty result is a bad way to find that out - see below.
            warnings.warn(
                f"Skipping EasyOCR result with unusable geometry: {quad!r}. "
                "Expected four corner points."
            )
            continue

        detections_obj.add_detection(detection)

    if easyocr_results and len(detections_obj) == 0:
        # Cannot tell "every region was degenerate" from "this is not EasyOCR
        # output" - both look identical from here - so the message names both.
        raise ValueError(
            f"None of the {len(easyocr_results)} results had usable geometry. Either "
            "every region was degenerate, or this is not EasyOCR output -- expected "
            "[(quad, text, confidence), ...] from reader.readtext(...)."
        )

    return detections_obj


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape[:2] == (height, width):
        return mask
    return cv2.resize(
        mask.astype(np.uint8), (width, height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)


def _decode_rle(rle: Dict[str, Any]) -> np.ndarray:
    try:
        from pycocotools import mask as coco_mask
    except ImportError:
        raise ImportError(
            "pycocotools is required to decode COCO RLE masks from falcon-perception. "
            "Install it with: pip install pycocotools"
        )
    decoded = coco_mask.decode(rle)  # uint8, shape (H, W), Fortran-order
    return decoded.astype(bool)


def from_falcon_perception(
    output: Any,
    image_size: Optional[tuple] = None,
    label: Optional[str] = None,
) -> "Detections":
    """Convert Falcon Perception local `AuxOutput` or server dict output into `Detections`.

    `image_size=(width, height)` is required for `AuxOutput` (normalized boxes) and
    optional for dict responses (resizes decoded RLE masks, which require `pycocotools`).
    """
    from .detections import Detections, Detection

    detections_obj = Detections()

    # Format detection
    is_api_format = isinstance(output, dict) and "masks" in output
    is_raw_format = not is_api_format and hasattr(output, "bboxes_raw")

    if not is_api_format and not is_raw_format:
        raise ValueError(
            "Unrecognized falcon-perception output format. "
            "Expected either a dict with a 'masks' key (API server response) "
            "or an object with a 'bboxes_raw' attribute (raw AuxOutput)."
        )

    # API dict format
    if is_api_format:
        mask_entries = output.get("masks", [])

        if not mask_entries:
            return detections_obj

        # Build label-to-sequential-int mapping for consistent class_id assignment
        # (matches from_florence2 pattern for open-vocabulary models)
        label_to_id: Dict[str, int] = {}
        for entry in mask_entries:
            lbl = entry.get("label", "")
            if lbl not in label_to_id:
                label_to_id[lbl] = len(label_to_id)

        response_model = output.get("model", "falcon-perception")
        response_query = output.get("query", None)
        response_id = output.get("id", None)
        if image_size is not None:
            api_w, api_h = image_size

        for entry in mask_entries:
            lbl = entry.get("label", "")
            class_id = label_to_id.get(lbl, 0)

            raw_bbox = entry.get("bbox", None)
            bbox = list(raw_bbox) if raw_bbox is not None else None

            masks = None
            rle = entry.get("rle", None)
            if rle is not None:
                mask = _decode_rle(rle)
                if image_size is not None:
                    mask = _resize_mask(mask, api_w, api_h)
                masks = [mask]

            detection = Detection(
                bbox=bbox,
                masks=masks,
                class_id=class_id,
                class_name=lbl if lbl else None,
                confidence=None,
                metadata={
                    "source": "falcon-perception-api",
                    "model": response_model,
                    "query": response_query,
                    "inference_id": response_id,
                    "color": entry.get("color", None),
                },
            )
            detections_obj.add_detection(detection)

        return detections_obj

    # Raw AuxOutput format
    if image_size is None:
        raise ValueError(
            "image_size=(width, height) is required when output is a raw AuxOutput "
            "object, because bounding boxes are in normalized coordinates."
        )

    bboxes_raw = getattr(output, "bboxes_raw", None)
    masks_rle = getattr(output, "masks_rle", None)
    output_text = getattr(output, "text", None)

    if not bboxes_raw:
        return detections_obj

    if len(bboxes_raw) % 2 != 0:
        warnings.warn(
            f"bboxes_raw has odd length ({len(bboxes_raw)}); "
            "dropping last incomplete entry (likely truncated generation)."
        )
        bboxes_raw = bboxes_raw[:-1]

    img_w, img_h = image_size
    num_detections = len(bboxes_raw) // 2
    class_id = 0 if label is not None else None

    for i in range(num_detections):
        center = bboxes_raw[2 * i]      # {"x": cx, "y": cy}  normalized
        size   = bboxes_raw[2 * i + 1]  # {"h": h,  "w": w}   normalized

        cx = center.get("x", 0.0)
        cy = center.get("y", 0.0)
        bw = size.get("w", 0.0)
        bh = size.get("h", 0.0)

        # Convert normalized cxcywh → pixel xyxy
        x1 = (cx - bw / 2) * img_w
        y1 = (cy - bh / 2) * img_h
        x2 = (cx + bw / 2) * img_w
        y2 = (cy + bh / 2) * img_h

        masks = None
        if masks_rle is not None and i < len(masks_rle):
            rle = masks_rle[i]
            if rle is not None:
                masks = [_resize_mask(_decode_rle(rle), img_w, img_h)]

        detection = Detection(
            bbox=[x1, y1, x2, y2],
            masks=masks,
            class_id=class_id,
            class_name=label,
            confidence=None,
            metadata={
                "source": "falcon-perception-raw",
                "query_text": output_text,
            },
        )
        detections_obj.add_detection(detection)

    return detections_obj
