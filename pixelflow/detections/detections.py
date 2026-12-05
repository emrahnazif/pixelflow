import copy as copy_module
import io
import math
import json
import base64
import numpy as np
from PIL import Image
from pixelflow.validators import (validate_bbox,
                                  validate_segments,
                                  round_coord,
                                  round_to_decimal)
from pixelflow.masks import select_rasters, shift_masks, simplify_polygon, trace_regions
from pixelflow.serialization import constructor_fields, own
from typing import (Callable, Iterable, List,
                    Iterator, Optional, Tuple, Union, Any, Dict)

__all__ = ["KeyPoint", "Detection", "Detections"]


# Mask dtypes Pillow round-trips losslessly through PNG. Pillow's 'I' mode
# (int8/int16/int32/uint32) is deliberately excluded: saving it as PNG is
# deprecated and removed in Pillow 13. Arrays outside this set - float
# probability maps, int64, stacked 3D masks, empty arrays - use the raw
# fallback in Detection.to_dict().
_PNG_MASK_DTYPES = frozenset(("bool", "uint8", "uint16"))


def _is_raster_mask(mask: Any) -> bool:
    return isinstance(mask, np.ndarray)


def _is_png_encodable(mask: np.ndarray) -> bool:
    if mask.size == 0 or str(mask.dtype) not in _PNG_MASK_DTYPES:
        return False
    if mask.ndim == 2:
        return True
    # Multi-channel is only representable as 8-bit RGB/RGBA.
    return mask.ndim == 3 and mask.dtype == np.uint8 and mask.shape[2] in (3, 4)


class KeyPoint:
    """One landmark of a detected object: pixel `(x, y)` (rounded to 2 decimals), vocabulary `id`, optional `name` and raw `confidence`.

    `visible` is a labelled landmark's visibility: `True` visible, `False` labelled but occluded, `None` unknown.
    """

    def __init__(self, x: float, y: float, id: int, name: Optional[str] = None,
                 confidence: Optional[float] = None, visible: Optional[bool] = None):
        # __init__ is the choke point: with_xy funnels every transform through it.
        # round_coord raises on a non-finite coordinate, which is deliberate -
        # unlike bbox there is no None convention for consumers to guard against.
        self.x = round_coord(x)
        self.y = round_coord(y)
        self.id = id
        self.name = name
        self.confidence = confidence
        self.visible = bool(visible) if visible is not None else None

    def with_xy(self, x: float, y: float) -> "KeyPoint":
        """Return a copy moved to `(x, y)`, preserving `id`, `name`, `confidence`, and `visible`."""
        return KeyPoint(x, y, self.id, self.name, self.confidence, self.visible)

    def _clone(self) -> "KeyPoint":
        twin = object.__new__(KeyPoint)
        twin.__dict__.update(self.__dict__)
        return twin

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-safe dict."""
        return {
            # round_coord already returned native floats, so no numpy scalars
            # can reach here.
            "x": self.x,
            "y": self.y,
            "id": int(self.id) if self.id is not None else None,
            "name": self.name,
            "confidence": float(self.confidence) if self.confidence is not None else None,
            "visible": self.visible,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KeyPoint":
        """Rebuild a `KeyPoint` from a `to_dict()` dict, ignoring unknown keys."""
        return cls(**own(constructor_fields(cls, data)))


class Detection:
    """Single object detection with validated XYXY `bbox`, optional `masks`, `segments`, `keypoints`, class/text labels, and tracking/zone fields.

    `bbox` and `segments` are validated and rounded to 2 decimals on assignment
    (invalid boxes become `None`); `confidence` is rounded to `CONFIDENCE_DECIMALS`.
    `segments` is a list of polygon parts `[[[x, y], ...], ...]`; a single polygon is wrapped as one part.
    """
    
    def __init__(self,
                 inference_id: Optional[str] = None,
                 bbox: Optional[List[float]] = None,
                 masks: Optional[List[Any]] = None,
                 segments: Optional[List[Any]] = None,
                 keypoints: Optional[List[KeyPoint]] = None,
                 class_id: Optional[Union[int, str]] = None,
                 class_name: Optional[str] = None,
                 confidence: Optional[float] = None,
                 tracker_id: Optional[int] = None,
                 metadata: Optional[Dict[str, Any]] = None,
                 zones: Optional[List[str]] = None,
                 zone_names: Optional[List[str]] = None,
                 line_crossings: Optional[List[Dict]] = None,
                 first_seen_time: Optional[float] = None,
                 total_time: float = 0.0,
                 text: Optional[str] = None):
        self.inference_id = inference_id
        self.bbox = bbox  # goes through the validating property setter below
        self.masks = masks
        self.segments = segments
        self.keypoints = keypoints if keypoints is not None else None
        self.class_id = class_id
        self.class_name = class_name
        self.text = text
        self.confidence = round_to_decimal(confidence)
        self.tracker_id = tracker_id

        self.metadata = metadata

        self.zones = zones if zones is not None else []  # List of zone IDs
        self.zone_names = zone_names if zone_names is not None else []  # List of zone names
        self.line_crossings = line_crossings if line_crossings is not None else []  # List of line crossing events
        self.first_seen_time = first_seen_time  # Seconds when first detected (see TimeTracker)
        self.total_time = total_time  # Total time since first detection (in seconds)

    @property
    def bbox(self) -> Optional[List[float]]:
        return self._bbox

    @bbox.setter
    def bbox(self, value: Optional[List[float]]) -> None:
        self._bbox = validate_bbox(value)

    @property
    def segments(self) -> Optional[List[List[List[float]]]]:
        return self._segments

    @segments.setter
    def segments(self, value) -> None:
        self._segments = validate_segments(value)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-safe dict; raster masks are base64 PNG (or raw fallback).

        Mutable fields (`metadata`, `zones`, `segments`) are referenced directly; treat as read-only.
        """
        def to_python_type(value):
            if value is None:
                return None
            if isinstance(value, np.integer):
                return int(value)
            if isinstance(value, np.floating):
                return float(value)
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, (list, tuple)):
                return [to_python_type(v) for v in value]
            return value
        # Process masks - PNG-encode numpy arrays, keep polygons as-is
        serializable_masks = None
        if self.masks:
            serializable_masks = []
            for mask in self.masks:
                if _is_raster_mask(mask):
                    if _is_png_encodable(mask):
                        # Binary mask - PNG-encode, then base64 for JSON
                        # transport. PNG compresses masks losslessly; encoding
                        # the raw bitmap instead costs ~600x the payload on
                        # full-frame masks.
                        buffer = io.BytesIO()
                        Image.fromarray(mask).save(buffer, format='PNG')
                        mask_format, mask_bytes = 'png', buffer.getvalue()
                    else:
                        # Not representable as an image - fall back to the
                        # uncompressed buffer so every dtype stays serializable.
                        mask_format, mask_bytes = 'raw', mask.tobytes()
                    serializable_masks.append({
                        'format': mask_format,
                        'data': base64.b64encode(mask_bytes).decode('utf-8'),
                        'shape': list(mask.shape),
                        'dtype': str(mask.dtype)
                    })
                else:
                    # Polygon format - keep as-is (already JSON-compatible)
                    serializable_masks.append({
                        'format': 'polygon',
                        'data': mask
                    })

        return {
            "inference_id": self.inference_id,
            "bbox": to_python_type(self.bbox),
            "masks": serializable_masks,
            "segments": self.segments,  # already plain lists of floats
            "keypoints": [kp.to_dict() for kp in self.keypoints] if self.keypoints is not None else None,
            "class_id": to_python_type(self.class_id),
            "class_name": self.class_name,
            "text": self.text,
            "confidence": to_python_type(self.confidence),
            "tracker_id": to_python_type(self.tracker_id),
            "metadata": self.metadata,
            "zones": self.zones,
            "zone_names": self.zone_names,
            "line_crossings": self.line_crossings,
            "first_seen_time": to_python_type(self.first_seen_time),
            "total_time": to_python_type(self.total_time)
        }

    @staticmethod
    def decode_mask(mask_dict: Dict[str, Any]) -> Union[np.ndarray, List]:
        """Decode a serialized mask dict (`'png'`, `'raw'`, or `'polygon'`) from `to_dict()`."""
        if mask_dict['format'] == 'png':
            # Decode PNG-encoded binary mask
            png_bytes = base64.b64decode(mask_dict['data'])
            mask = np.array(Image.open(io.BytesIO(png_bytes)))
            return mask.astype(mask_dict['dtype'])
        elif mask_dict['format'] == 'raw':
            # Uncompressed buffer - wrapping in bytearray keeps the decoded
            # array writable, which np.frombuffer alone does not.
            mask_bytes = bytearray(base64.b64decode(mask_dict['data']))
            mask = np.frombuffer(mask_bytes, dtype=mask_dict['dtype'])
            return mask.reshape(mask_dict['shape'])
        elif mask_dict['format'] == 'polygon':
            # Polygon format - return as-is
            return mask_dict['data']
        else:
            raise ValueError(f"Unknown mask format: {mask_dict['format']}")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Detection":
        """Rebuild an independent `Detection` from a `to_dict()` dict, decoding masks and keypoints.

        Unknown keys are ignored and missing keys take constructor defaults.
        """
        fields = constructor_fields(cls, data)
        # Each keypoint is rebuilt from its own dictionary below, and copies it there.
        keypoints = fields.pop("keypoints", None)
        fields = own(fields)

        if fields.get("masks") is not None:
            fields["masks"] = [cls.decode_mask(mask) if isinstance(mask, dict) else mask
                               for mask in fields["masks"]]
        if keypoints is not None:
            fields["keypoints"] = [KeyPoint.from_dict(kp) for kp in keypoints]

        return cls(**fields)

    def simplify_masks(self, tolerance: float = 2.0, preserve_topology: bool = True) -> None:
        """Simplify polygon masks in-place with Douglas-Peucker; raster masks are unchanged."""
        if self.masks:
            # A raster is not a polygon: it passes through untouched, as documented.
            self.masks = [
                mask if _is_raster_mask(mask)
                else simplify_polygon(mask, tolerance, preserve_topology)
                for mask in self.masks
            ]

    def masks_to_segments(self, tolerance: float = 1.5, keep_masks: bool = True) -> bool:
        """Trace 2D raster masks in `masks` into `segments` in-place; return whether `segments` was set.

        Each separate region becomes one polygon part, largest first. Multiple same-shape rasters
        are OR-merged before tracing; set `keep_masks=False` to drop them.
        """
        # Only a 2D raster can be traced; stacked or multi-channel arrays are left alone.
        rasters = select_rasters(self.masks)
        if not rasters:
            return False

        polygons = trace_regions(np.logical_or.reduce(rasters), tolerance=tolerance)
        if not polygons:
            return False

        self.segments = polygons
        if not keep_masks:
            converted = {id(m) for m in rasters}
            self.masks = [m for m in self.masks if id(m) not in converted] or None
        return True

    def translate(self, dx: float, dy: float, canvas_shape: Optional[Tuple[int, int]] = None) -> "Detection":
        """Shift `bbox`, `keypoints`, `segments`, and `masks` in-place by `(dx, dy)` and return `self`.

        When `canvas_shape=(H, W)` is given, raster masks are placed on that canvas size.
        """
        if self.bbox is not None:
            x1, y1, x2, y2 = self.bbox
            self.bbox = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
        if self.keypoints:
            self.keypoints = [kp.with_xy(kp.x + dx, kp.y + dy) for kp in self.keypoints]
        if self.segments:
            self.segments = [[[x + dx, y + dy] for x, y in part] for part in self.segments]
        self.masks = shift_masks(self.masks, dx, dy, canvas_shape)
        return self

    def copy(self, share_masks: bool = False) -> "Detection":
        """Return an independent deep copy of this detection.

        Pass `share_masks=True` to keep references to raster mask arrays while copying all other fields.
        """
        duplicate = Detection(
            inference_id=self.inference_id,
            bbox=None,
            masks=(list(self.masks) if share_masks else copy_module.deepcopy(self.masks)) if self.masks else None,
            segments=None,
            keypoints=[kp._clone() for kp in self.keypoints] if self.keypoints else None,
            class_id=self.class_id,
            class_name=self.class_name,
            text=self.text,
            confidence=self.confidence,
            tracker_id=self.tracker_id,
            metadata=copy_module.deepcopy(self.metadata) if self.metadata is not None else None,
            zones=self.zones.copy() if self.zones else [],
            zone_names=self.zone_names.copy() if self.zone_names else [],
            line_crossings=copy_module.deepcopy(self.line_crossings) if self.line_crossings else [],
            first_seen_time=self.first_seen_time,
            total_time=self.total_time
        )
        # Already validated on the way in, so bypass the setter rather than
        # re-running validate_bbox: transforms copy then rewrite, and paying
        # for validation twice per detection showed up on their hot path.
        duplicate._bbox = self._bbox.copy() if self._bbox else None
        duplicate._segments = ([[p.copy() for p in part] for part in self._segments]
                               if self._segments else None)
        return duplicate


class Detections:
    """Collection of `Detection` objects supporting indexing/slicing, `+`, filtering, and serialization."""

    def __init__(self, detections: Optional[Iterable[Detection]] = None):
        self.detections: List[Detection] = []
        if detections is not None:
            for detection in detections:
                self.add_detection(detection)

    def add_detection(self, detection: Detection) -> None:
        """Append `detection`, silently dropping entries with `bbox is None` or NaN `confidence`."""
        # Geometry was already judged by validate_bbox on assignment, which leaves
        # None for anything that does not enclose pixels.
        if detection.bbox is None:
            return
        if detection.confidence is not None and math.isnan(detection.confidence):
            return

        self.detections.append(detection)

    def _drop_boxless(self) -> "Detections":
        self.detections = [d for d in self.detections if d.bbox is not None]
        return self

    def update_zones(self, zone_manager: Any) -> 'Detections':
        """Update zone membership in-place via `zone_manager` and return `self`."""
        if zone_manager is not None:
            zone_manager.update(self)
        return self

    def __len__(self):
        return len(self.detections)

    def __iter__(self) -> Iterator[Detection]:
        return iter(self.detections)

    def __getitem__(self, index: Union[int, slice]) -> Union[Detection, "Detections"]:
        if isinstance(index, slice):
            subset = self.__class__()
            subset.detections = list(self.detections[index])
            return subset
        return self.detections[index]

    def __add__(self, other: "Detections") -> "Detections":
        """Return a new `Detections` combining this collection and `other`."""
        if not isinstance(other, Detections):
            return NotImplemented
        return self.__class__.merge((self, other))

    @classmethod
    def merge(cls, collections: Iterable["Detections"]) -> "Detections":
        """Combine multiple `Detections` collections into one new collection.

        Copies each detection with `share_masks=True` so originals stay independent.
        """
        merged = cls()
        for collection in collections:
            if not isinstance(collection, Detections):
                raise TypeError(f"Expected Detections, got {type(collection).__name__}")
            for detection in collection.detections:
                merged.add_detection(detection.copy(share_masks=True))
        return merged

    def filter(self, predicate: Callable[[Detection], bool]) -> "Detections":
        """Return a new `Detections` keeping items for which `predicate(detection)` is truthy."""
        filtered = self.__class__()
        for detection in self.detections:
            if predicate(detection):
                filtered.add_detection(detection.copy(share_masks=True))
        return filtered

    @property
    def xyxy(self) -> np.ndarray:
        """Bounding boxes as a `(N, 4)` float64 NumPy array in `[x1, y1, x2, y2]` format."""
        if not self.detections:
            return np.empty((0, 4), dtype=np.float64)
        return np.array(
            [d.bbox if d.bbox is not None else [np.nan, np.nan, np.nan, np.nan] for d in self.detections],
            dtype=np.float64,
        )

    @property
    def confidences(self) -> np.ndarray:
        """Confidence scores as a `(N,)` float64 NumPy array (`np.nan` where `None`)."""
        if not self.detections:
            return np.empty((0,), dtype=np.float64)
        return np.array(
            [np.nan if d.confidence is None else d.confidence for d in self.detections],
            dtype=np.float64,
        )

    @property
    def class_ids(self) -> np.ndarray:
        """Class IDs as a `(N,)` NumPy array (`int64` when all are ints, otherwise `object`)."""
        if not self.detections:
            return np.empty((0,), dtype=np.int64)
        values = [d.class_id for d in self.detections]
        if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in values):
            return np.array(values, dtype=np.int64)
        return np.array(values, dtype=object)

    @property
    def tracker_ids(self) -> np.ndarray:
        """Tracker IDs as a `(N,)` NumPy array (`int64` when all are ints, otherwise `object`)."""
        if not self.detections:
            return np.empty((0,), dtype=np.int64)
        values = [d.tracker_id for d in self.detections]
        if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in values):
            return np.array(values, dtype=np.int64)
        return np.array(values, dtype=object)


    def simplify(self, tolerance: float = 2.0, preserve_topology: bool = True) -> 'Detections':
        """Simplify polygon masks on every detection in-place and return `self`."""
        for detection in self.detections:
            detection.simplify_masks(tolerance=tolerance, preserve_topology=preserve_topology)
        return self

    def masks_to_segments(self, tolerance: float = 1.5, keep_masks: bool = True) -> 'Detections':
        """Trace raster masks into `segments` on every detection in-place and return `self`."""
        for detection in self.detections:
            detection.masks_to_segments(tolerance=tolerance, keep_masks=keep_masks)
        return self

    def translate(self, dx: float, dy: float, canvas_shape: Optional[Tuple[int, int]] = None) -> 'Detections':
        """Shift every detection's geometry in-place by `(dx, dy)` and return `self`."""
        for detection in self.detections:
            detection.translate(dx, dy, canvas_shape=canvas_shape)
        return self

    def copy(self, share_masks: bool = False) -> "Detections":
        """Create an independent copy of this collection.

        Pass `share_masks=True` to keep references to raster mask arrays while copying all other fields.
        """
        new_detections = self.__class__()
        for detection in self.detections:
            new_detections.add_detection(detection.copy(share_masks=share_masks))
        return new_detections

    def to_json(self, indent: Optional[int] = 4) -> str:
        """Serialize all detections to a JSON string. Pass `indent=None` for compact output."""
        detections_dict = [detection.to_dict() for detection in self.detections]
        return json.dumps(detections_dict, indent=indent)

    def to_dict(self) -> List[Dict[str, Any]]:
        """Convert all detections to a list of `Detection.to_dict()` dicts."""
        return [detection.to_dict() for detection in self.detections]

    @classmethod
    def from_dict(cls, items: List[Dict[str, Any]]) -> "Detections":
        """Rebuild a `Detections` collection from a list of `to_dict()` dicts."""
        detections = cls()
        for item in items:
            detections.add_detection(Detection.from_dict(item))
        return detections

    @classmethod
    def from_json(cls, text: Union[str, bytes]) -> "Detections":
        """Rebuild a `Detections` collection from a `to_json()` string or bytes."""
        return cls.from_dict(json.loads(text))


# Import filter methods and attach them to Detections class for zero overhead
from .filters import (
    filter_by_confidence,
    filter_by_class_id,
    filter_by_class_name,
    remap_class_ids,
    filter_by_size,
    filter_by_dimensions,
    filter_by_aspect_ratio,
    filter_by_zones,
    filter_by_position,
    filter_by_relative_size,
    filter_by_tracking_duration,
    filter_by_first_seen_time,
    filter_tracked_objects,
    remove_duplicates,
    filter_overlapping,
)


# Attach filter methods directly to Detections class - zero overhead method injection
Detections.filter_by_confidence = filter_by_confidence
Detections.filter_by_class_id = filter_by_class_id
Detections.filter_by_class_name = filter_by_class_name
Detections.remap_class_ids = remap_class_ids
Detections.filter_by_size = filter_by_size
Detections.filter_by_dimensions = filter_by_dimensions
Detections.filter_by_aspect_ratio = filter_by_aspect_ratio
Detections.filter_by_zones = filter_by_zones
Detections.filter_by_position = filter_by_position
Detections.filter_by_relative_size = filter_by_relative_size
Detections.filter_by_tracking_duration = filter_by_tracking_duration
Detections.filter_by_first_seen_time = filter_by_first_seen_time
Detections.filter_tracked_objects = filter_tracked_objects
Detections.remove_duplicates = remove_duplicates
Detections.filter_overlapping = filter_overlapping