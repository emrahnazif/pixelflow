# PixelFlow Codebase Memory & Architecture Map

Maintainer reference for fast orientation without rescanning the repository.
Last verified against `v0.11.0` (commit `6f0f8ef`, 971 passed / 2 skipped in ~4s via `.venv/bin/python -m pytest -q --no-cov`).

---

## 1. Environment, Packaging & Tooling

- **Python**: `>=3.10` (`.venv/bin/python` is Python 3.12.12).
- **Runtime dependencies** (`pyproject.toml`): `shapely>=2.0.0`, `numpy>=1.21.0`, `opencv-python>=4.8.0`, `scipy>=1.10.0`, `Pillow>=9.0.0`.
- **License**: Apache-2.0 (`LICENSE`, `NOTICE` credits `roboflow/trackers`).
- **Tests**: `.venv/bin/python -m pytest -q --no-cov`
  - `tests/unit/test_packaging.py` fails if a new code subpackage isn't manually listed in `pyproject.toml` `[tool.setuptools].packages` (docs are mapped in as `pixelflow.docs = docs`, disabling auto-discovery).
  - Serialization tests pin `Detection.to_dict()` keys to `Detection.__init__` constructor params (via `pixelflow/serialization.py`).
- **Docs**: `docs/` follows `DOCS-GUIDE.md`, ships inside wheel (`pixelflow/docs/` + `llms.txt`). Regenerate `llms.txt` with `scripts/llms_txt.py`.
- **Sibling libraries** (same author/ecosystem): Mayaku, Mozo, Babasu (docs live together on `https://emrah.fr/`).

---

## 2. Core Architectural Invariants

1. **RGB `uint8` `HxWx3` everywhere**: BGR↔RGB conversion happens ONLY at the codec boundary in `pixelflow/media.py` (`_require_rgb` guards inputs). RGBA `HxWx4` is accepted only by `save_image` and `encode_image` for `.png`, `.webp`, `.tif`, `.tiff`.
2. **Two peer result types** (top-level `pf.Detections`, `pf.Classifications`):
   - `Detections`: anything that localizes (detection, segmentation, pose, OBB, OCR, region captions). Every member in a `Detections` container is guaranteed to have a valid finite non-empty `bbox` and non-NaN `confidence` (enforced by `add_detection` and `_drop_boxless`).
   - `Classifications`: whole-image competing hypotheses. No geometry. Scores pass through untouched (never re-softmaxed or clamped to `[0, 1]`; logits and negative cosine similarities are valid).
3. **Coordinate & score precision** (`pixelflow/validators.py`):
   - Coordinates (`bbox`, `KeyPoint`, `segments`) round to `COORD_DECIMALS = 2`.
   - Confidences round to `CONFIDENCE_DECIMALS = 3`.
   - `Detection.bbox` and `Detection.segments` are validating property setters.
4. **Pixel-corner polygon convention** (`pixelflow/masks.py`):
   - Pixel `(row i, col j)` spans `x in [j, j+1]`, `y in [i, i+1]`. `mask_to_polygon` traces pixel corners and pins extreme vertices so polygon bbox == mask bbox.
5. **Lazy `tracker` import** (`pixelflow/__init__.py`):
   - `pf.tracker` loads via PEP 562 `__getattr__` to avoid paying ~436 ms `scipy` import cost for callers that don't track. Keep `scipy` imports strictly inside `pixelflow/tracker/`.
6. **Media contract** (`pixelflow/media.py`):
   - "Size is discovered, rate is declared." Sources (`VideoReader`, `CameraStream`) share `width`, `height`, `fps`, `frames`, `duration`, `is_live`, `read()`, `__iter__`. `VideoWriter(path, like=source)` carries rate, discovers size on first frame.
   - Uniform exceptions: `FileNotFoundError`, `IsADirectoryError`, `ValueError` (bad data/codec/rate), `TypeError`, `OSError`. Never `RuntimeError`.
7. **Serialization round-trip** (`pixelflow/serialization.py`):
   - `from_dict` uses `inspect.signature(cls)` (`constructor_fields`) + `own()` container copying. Adding a param to `__init__` and `to_dict()` keeps serialization in sync automatically.

---

## 3. Module Map (`pixelflow/`)

| Module / Package | Owns | Key Symbols & Notes |
|---|---|---|
| `__init__.py` | Top-level exports + PEP 562 lazy `tracker` | Re-exports `detections.__all__`, `classifications.__all__`, `annotate`, `transform`, `colors`, media classes/fns, `mask_to_polygon`, `Zones`, `Crossings`, `SlicedInference`, `auto_slice_size`, `Buffer`, `smooth`, `TimeTracker`. |
| `detections/detections.py` | `KeyPoint`, `Detection`, `Detections` | Object-oriented (list of `Detection` objects, not columnar NumPy). Dynamically attaches all filter functions from `filters.py` onto `Detections`. |
| `detections/converters.py` | Model → `Detections` adapters | `from_arrays` (core array entry), `from_ultralytics`, `from_detectron2`, `from_mayaku`, `from_florence2`, `from_sam`, `from_efficienttam`, `from_supervision`, `from_rfdetr`, `from_falcon_perception`, `from_easyocr`, `from_transformers` (stub!). |
| `detections/filters.py` | 15 chainable methods on `Detections` | `filter_by_confidence`, `filter_by_class_id`, `filter_by_class_name`, `remap_class_ids`, `filter_by_size`, `filter_by_dimensions`, `filter_by_aspect_ratio`, `filter_by_zones`, `filter_by_position`, `filter_by_relative_size`, `filter_by_tracking_duration`, `filter_by_first_seen_time`, `filter_tracked_objects`, `remove_duplicates`, `filter_overlapping`. |
| `classifications/` | `Classification`, `Classifications`, converters | `from_scores`, `from_ultralytics_classification`. `top1`, `top_k(n)`, `filter_by_confidence`, slicing returns `Classifications`. |
| `arrays.py` | Shared tensor/list → numpy helper | `to_numpy()` (detaches torch tensors, passes `None` through). |
| `labels.py` | Shared class/keypoint name resolution | `get_label_info`, `build_name_index`. Supports `List[str]`, `Dict[int, str]`, `List[dict]` (`id`, `name`, `keypoints`). Never invents names. |
| `validators.py` | Shared precision & geometry validation | `round_coord`, `validate_bbox`, `validate_segments`, `round_to_decimal`. |
| `serialization.py` | Shared `from_dict` machinery | `constructor_fields`, `own`. |
| `masks.py` | Mask geometry & shifting | `mask_to_polygon`, `simplify_polygon` (OpenCV), `shift_masks` (handles negative offsets & clipping). |
| `media.py` | Image/video/camera I/O & display | `VideoReader` (`stride`, `start`, `rate`, `read_frame`, `timestamps`, `frame_number`, `frame_time`), `CameraStream`, `VideoWriter`, `read_image`, `save_image`, `encode_image`, `read_video`, `display_image`, `display_video`, `close_display`, `to_pil`, `from_pil`. |
| `colors.py` | Color palettes & assignment | `DEFAULT_PALETTE`, `VIBRANT_PALETTE`, `PASTEL_PALETTE`, `PALETTES`, `_get_color_for_prediction` (class_id mod palette), `_color_for_id` (golden-ratio HSV via CRC32). |
| `annotators/` | Functional in-place drawing (`pf.annotate.*`) | Exported: `anchors`, `box`, `classification`, `label`, `mask`, `keypoint`, `keypoint_skeleton`, `blur`, `pixelate`, `oval`, `polygon`, `zones`, `crossings`, `fps_counter`. Imported but missing from `__all__`: `filled_box`, `grid_overlay`. Unimplemented stubs: `dot`, `heatmap`, `motion_dots`, `motion_trails`, `scale_bar`. Shared helpers in `utils.py` (`_get_adaptive_params`, `_meets_confidence`, `_caption_with_score`). |
| `tracker/` | 5 MOT trackers ported from `roboflow/trackers` | `ByteTrack`, `SORT`, `OCSORT`, `BoTSORT` (with CMC, no ReID), `CBIoU`, plus IoU variants & state estimators. `BaseTracker` handles `Detections` ↔ numpy adapter, timestamps, `tracked_objects`, `share_masks=True`. Provenance in `tracker/UPSTREAM.md`. |
| `strategies.py` | Box anchor & Shapely region tests | 9 point strategies (`POINT_STRATEGIES`) + 5 box/area strategies (`any_corner`, `all_corners`, `overlap`, `contains`, `percentage`). Used by `zones.py`, `crossings.py`, `annotators/anchors.py`. |
| `zones.py` | `Zone`, `Zones` | Polygon zones using Shapely. Tracks `current_count`, `total_entered`, `_tracked_ids`. Updates `det.zones`, `det.zone_names` in place. |
| `crossings.py` | `Crossing`, `Crossings` | Line-crossing counting with side history, `boundary_margin`, `debounce_time`, `minimum_distance`, per-class counts. Updates `det.line_crossings`. |
| `timer.py` | `TimeTracker` | Tracks `first_seen_time`, `total_time`, zone entry times, crossing times (frame-based with `fps` or wall-clock). |
| `buffer.py` | `Buffer` | Rolling temporal frame+results buffer (`update` returns `(None, None)` while filling, `flush()` drains tail, `get_temporal_context()`). |
| `smoother.py` | `smooth(buffer, temporal_weight_decay)` | Temporal box/confidence smoothing + linear gap interpolation (moves masks/segments/keypoints via `_translate_detection`). |
| `slicer.py` | `SlicedInference`, `auto_slice_size` | Tiled inference with IoU/IoS suppression and NMS/NMM merging. Uses `_translate_detection`. |
| `transforms/` | `image.py`, `detections.py`, `inverse.py` | Image geometric + enhancement ops; detection-aware transforms (`rotate_detections`, `flip_*`, `crop_detections`, `crop_around_detections`, `rotate_to_align`, `update_bbox_from_keypoints`, `add_padding`); LIFO `inverse_transforms` via `metadata['transforms']`. |

### Internal Cross-Module Coupling Points
- `transforms/detections.py::_translate_detection` is imported by `transforms/inverse.py`, `slicer.py`, `smoother.py`.
- `annotators/utils.py::_get_adaptive_params` caches by `(H, W)` using `utils.ADAPTIVE_SCALE_MULTIPLIER`.
- `colors.py::_get_color_for_prediction` is used by nearly all annotators (`box`, `label`, `mask`, `polygon`, `filled_box`, `grid_overlay`, `oval`, `anchors`, `keypoint`, `keypoint_skeleton`, `classification`).

---

## 4. Verified Bugs, Technical Debt & Sharp Edges

### Correctness Bugs (Remaining)
1. **`from_ultralytics` remaining issues** (`pixelflow/detections/converters.py:589-767`):
   - Gives pose keypoints `name=None` unless user manually passes COCO keypoint names, causing `annotate.keypoint_skeleton` to silently draw nothing.
   - Multi-image list silently takes `[0]` (unlike `from_ultralytics_classification`, which raises).
3. **`from_transformers` is exported but raises `NotImplementedError`** (`pixelflow/detections/converters.py:770`). Also advertised in `README.md`.
4. **`TimeTracker` semantic bugs** (`pixelflow/timer.py`):
   - `zone_times` records first entry and never resets on exit (measures time since *first* entry, not dwell time inside zone).
   - No `last_seen` tracking, so `get_tracker_stats(id)["total_time"]` keeps growing forever after an object leaves.
   - `since_line_crossing` only appears on the single crossing frame (always ~0) because `det.line_crossings` is transient.
   - `TimeTracker(fps=None)` silently uses wall clock, whereas trackers treat `frame_rate=None` as `30.0`.
5. **`SlicedInference.merge_predictions` with `class_id=None`** (`pixelflow/slicer.py:570`): `pred_i.class_id != pred_j.class_id` merges all `class_id=None` detections (OCR/SAM) together.
6. **Annotator API inconsistencies**:
   - `label.py`: ASCII-only (`cv2.putText` renders non-ASCII / Unicode OCR as `????`); lacks `colors`/`palette` param; uses `"center_left"` while `anchors.py`/`strategies.py` use `"left_center"`.
   - `fps_counter.py`: `detections` arg is required but unused; state is a process-global function attribute; unsmoothed 1-frame FPS; passing `thickness` forces `font_scale=1`.
   - `annotators/__init__.py`: `crossing()` (per-line with styling options) is not exported, while `crossings()` accepts zero options; `ADAPTIVE_SCALE_MULTIPLIER` re-export is a value copy so mutating `pf.annotate.ADAPTIVE_SCALE_MULTIPLIER` does nothing (and `_adaptive_cache` never invalidates).
7. **Placeholders & README drift**:
   - `Detections.show()` is `pass`; `Detections.to_json_with_metrics()` is identical to `to_json()`.
   - `README.md` shows non-existent methods/args: `filter_by_text_level`, `filter_by_text_language`, `filter_by_confidence(min_confidence=...)`, `filter_by_position(max_x=...)`, `crossings.add_line(..., direction=...)`, `crossings.get_counts()`, and uses `cv2.imread(...)` (BGR).

### Performance Hotspots (Remaining)
1. **Filters deep-copy raster masks on every chain step** (`filters.py`): Every filter calls `detection.copy()`, copying full-frame mask arrays per step instead of sharing (`share_masks=True`).
2. **`Zone` doesn't use `shapely.prepared.prep(polygon)`** for repeated zone containment tests.
3. **Python-loop O(N²) IoU in `filters.py` and `slicer.py`**: `remove_duplicates`, `filter_overlapping`, and `SlicedInference.merge_predictions` compute pairwise IoU in Python loops instead of vectorized `box_iou_batch` (which already exists in `tracker/utils/iou.py`).
4. **`SlicedInference.predict`** runs one slice at a time with no batch callback support.

---

## 5. Major Capability Gaps (vs. Supervision & Next-Gen Vision Needs)

*(Nothing here is decided until explicitly approved by the maintainer/user.)*

- **Embeddings & Representation Layer**: No `Embedding` / `Embeddings` container or `Detection.embedding` field; no cosine similarity / top-k retrieval / clustering / prototype zero-shot classification / BoT-SORT ReID appearance matching (without adding torch as a core dep).
- **OCR & Document Vision**: `Detection.text` exists, plus `from_easyocr` and `from_florence2` — but no Unicode text rendering (Pillow/FreeType), no OCR converters (PaddleOCR, Surya, RapidOCR, Tesseract, DocTR, VLM JSON), no text filters (`filter_by_text`), no reading-order sorting / line grouping / paragraph merging, no table/layout hierarchy.
- **Oriented Bounding Boxes (OBB)**: `segments` can hold 4 corners, but no first-class OBB utilities (rotated IoU, rotated NMS, `from_ultralytics` OBB, `from_mayaku` `rboxes`, oriented box drawing).
- **Metrics & Evaluation**: No mAP, confusion matrix, F1/Precision/Recall, IoU matrix utilities, or tracking metrics (HOTA/MOTA/IDF1) — a huge pillar of `supervision` (`sv.metrics`).
- **Dataset I/O & Format Conversion**: No COCO / YOLO / Pascal VOC / Roboflow dataset loaders, splitters, mergers, or exporters (another core pillar of `supervision`: `sv.DetectionDataset`).
- **Visualization Polish**: No color-by-track-ID / color-by-index lookup (`ColorLookup.TRACK` equivalent), no trace/trail annotator (stubbed), no heatmap annotator (stubbed), no corner-box / halo / rich-Unicode label / collision-avoiding label layout, no image grid/collage (`plot_images_grid`).
- **Container Ergonomics**: `Detections` lacks `__init__(detections=...)`, slicing returning `Detections`, `+` / `merge()`, `filter(predicate)`, boolean/index selection, `class_agnostic` NMS, vectorized array views (`.xyxy`, `.confidence`, `.class_id`, `.tracker_id` properties or similar).
- **Converters**: Missing `from_transformers` (HuggingFace DETR/RT-DETR/OWL-ViT/GroundingDINO/SegFormer/Mask2Former), `from_mmdet`, `from_onnx` / generic VLM parsers (Qwen-VL, PaliGemma, Gemini, Molmo normalized coords), PaddleOCR / RapidOCR / Tesseract.
- **Live Video / Stream Production Readiness**: `CameraStream` has no drop-stale-frame reader thread or auto-reconnect policy (noted as deferred in `media.py:726`).
