# PixelFlow Codebase Memory & Architecture Map

Maintainer reference for fast orientation without rescanning the repository.
Last verified against `main` (1002 passed / 2 skipped in ~2.1s via `.venv/bin/python -m pytest -q --no-cov`).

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
   - `Detection.segments` is always a list of polygon parts `[[[x, y], ...], ...]` or `None`; a single polygon assigned to it is wrapped as one part. Code that walks segments iterates parts.
4. **Pixel-corner polygon convention** (`pixelflow/masks.py`):
   - Pixel `(row i, col j)` spans `x in [j, j+1]`, `y in [i, i+1]`. `mask_to_polygon` traces pixel corners and pins extreme vertices so polygon bbox == mask bbox.
5. **Lazy `tracker` import** (`pixelflow/__init__.py`):
   - `pf.tracker` loads via PEP 562 `__getattr__` to avoid paying ~436 ms `scipy` import cost for callers that don't track. Keep `scipy` imports strictly inside `pixelflow/tracker/`.
6. **Media contract** (`pixelflow/media.py`):
   - "Size is discovered, rate is declared." Sources (`VideoReader`, `CameraStream`) share `width`, `height`, `fps`, `frames`, `duration`, `is_live`, `read()`, `__iter__`. `VideoWriter(path, like=source)` carries rate, discovers size on first frame.
   - Uniform exceptions: `FileNotFoundError`, `IsADirectoryError`, `ValueError` (bad data/codec/rate), `TypeError`, `OSError`. Never `RuntimeError`.
7. **Serialization round-trip** (`pixelflow/serialization.py`):
   - `from_dict` uses `inspect.signature(cls)` (`constructor_fields`) + `own()` container copying. Adding a param to `__init__` and `to_dict()` keeps serialization in sync automatically.
8. **Contract-only docstrings**:
   - Public functions, methods, and classes use 1–4 lines max: line 1 is an imperative summary; lines 2–4 only state non-obvious side effects (`in place`), units/conventions (`>1 brightens`, `XYXY`), or subtle defaults/errors.
   - No `Example:`/`Examples:`, `Notes:`, `See Also:`, or boilerplate `Args:`/`Returns:`/`Raises:` blocks in code — rich examples and explanations live in `docs/`.
   - Private helpers (`_foo`), trivial dunders, and obvious `@property`s have no docstrings; module docstrings are 0–1 line (only when stating an architectural boundary like `media.py`). Use `Literal[...]` type hints to document accepted string options.

---

## 3. Module Map (`pixelflow/`)

| Module / Package | Owns | Key Symbols & Notes |
|---|---|---|
| `__init__.py` | Top-level exports + PEP 562 lazy `tracker` | Re-exports `detections.__all__`, `classifications.__all__`, `annotate`, `transform`, `colors`, media classes/fns, `mask_to_polygon`, `Zones`, `Crossings`, `SlicedInference`, `auto_slice_size`, `Buffer`, `smooth`, `TimeTracker`. |
| `detections/detections.py` | `KeyPoint`, `Detection`, `Detections` | Object-oriented (list of `Detection` objects) with iterable init, slicing returning `Detections`, `+` / `merge()`, `filter(predicate)`, `translate(dx, dy, canvas_shape=None)`, `copy(share_masks=...)`, `to_json(indent=4)`, vectorized `.xyxy` / `.confidences` / `.class_ids` / `.tracker_ids`. Dynamically attaches all filter functions from `filters.py`. |
| `detections/converters.py` | Model → `Detections` adapters | `from_arrays` (core array entry, accepts `tracker_ids` and optional `scores`), `from_ultralytics` (det/seg/pose/OBB, delegates to `from_arrays`, raises on multi-image lists), `from_detectron2`, `from_mayaku`, `from_florence2`, `from_transformers` (pipeline & post_process), `from_sam`, `from_efficienttam`, `from_supervision` (delegates to `from_arrays`), `from_rfdetr`, `from_falcon_perception`, `from_easyocr`. |
| `detections/filters.py` | 15 chainable methods on `Detections` | `filter_by_confidence`, `filter_by_class_id`, `filter_by_class_name`, `remap_class_ids`, `filter_by_size`, `filter_by_dimensions`, `filter_by_aspect_ratio`, `filter_by_zones`, `filter_by_position`, `filter_by_relative_size`, `filter_by_tracking_duration`, `filter_by_first_seen_time`, `filter_tracked_objects`, `remove_duplicates` (`class_agnostic`), `filter_overlapping`. All share raster masks (`share_masks=True`) and use vectorized `box_iou_batch`. |
| `datasets/` | `pf.datasets`: `detect`, `read`, `write` (`link=` hardlinks images), `Dataset`, `Item` (`name=` sets the written file name), `DatasetError` | One module per format (`coco.py`, `yolo.py`, `voc.py`, `folders.py`); `core.py` holds the types and shared helpers. Read: COCO, YOLO (box/polygon/OBB/pose), VOC, class folders. Write: COCO, YOLO. `yaml` is imported inside `yolo.py` only. Errors name file + line/annotation id. |
| `classifications/` | `Classification`, `Classifications`, converters | `from_scores`, `from_ultralytics_classification`. `top1`, `top_k(n)`, `filter_by_confidence`, `to_json(indent=4)`, slicing returns `Classifications`. |
| `arrays.py` | Shared tensor/list → numpy & IoU helpers | `to_numpy()` (detaches torch tensors, passes `None` through), pure-NumPy `box_iou_batch`, `box_ios_batch` (used by `filters.py` and `slicer.py` without loading `scipy`). |
| `labels.py` | Shared class/keypoint name resolution | `get_label_info`, `build_name_index`. Supports `List[str]`, `Dict[int, str]`, `List[dict]` (`id`, `name`, `keypoints`). Never invents names. |
| `validators.py` | Shared precision & geometry validation | `round_coord`, `validate_bbox`, `validate_polygon` (one polygon), `validate_segments` (list of parts), `round_to_decimal`. |
| `serialization.py` | Shared `from_dict` machinery | `constructor_fields`, `own`. |
| `masks.py` | Mask geometry & shifting | `mask_to_polygon` (largest region), `trace_regions` (every region, largest first), `merge_rasters`, `decode_rle` (COCO RLE, no pycocotools; used by `datasets/coco.py` and `from_falcon_perception`), `simplify_polygon` (OpenCV), `shift_masks` (handles negative offsets & clipping). |
| `media.py` | Image/video/camera I/O & display | `VideoReader` (`stride`, `start`, `rate`, `read_frame`, `timestamps`, `frame_number`, `frame_time`), `CameraStream`, `VideoWriter`, `read_image`, `save_image`, `encode_image`, `read_video`, `display_image`, `display_video`, `close_display`, `to_pil`, `from_pil`. |
| `colors.py` | Color palettes & assignment | `DEFAULT_PALETTE`, `VIBRANT_PALETTE`, `PASTEL_PALETTE`, `PALETTES`, `_get_color_for_prediction(..., color_by='class'|'track'|'instance', index=0)`, `_color_for_id` (golden-ratio HSV via CRC32). |
| `annotators/` | Functional in-place drawing (`pf.annotate.*`) | Exported: `AVAILABLE_FONTS`, `anchors`, `box`, `classification`, `contour_rings`, `filled_box`, `glow`, `heatmap`, `label`, `mask`, `keypoint`, `keypoint_skeleton`, `blur`, `pixelate`, `oval`, `polygon`, `spotlight`, `trail`, `zones`, `crossing`, `crossings` (`**kwargs` forwarded). All detection annotators accept `color_by`. Shared cached TrueType Unicode sprite & ROI pill engine in `_text.py` (7 bundled SIL OFL 1.1 fonts in `fonts/` + custom `.ttf`/`.otf` + `'hershey'`); shared quarter-res bloom & contour helpers in `_effects.py`. Shared helpers in `utils.py`. |
| `tracker/` | 5 MOT trackers ported from `roboflow/trackers` | `ByteTrack`, `SORT`, `OCSORT`, `BoTSORT` (with CMC, no ReID), `CBIoU`, plus IoU variants & state estimators. `BaseTracker` handles `Detections` ↔ numpy adapter, timestamps, `tracked_objects`, `share_masks=True`. Provenance in `tracker/UPSTREAM.md`. |
| `strategies.py` | Box anchor & Shapely region tests | 9 point strategies (`POINT_STRATEGIES`) + 5 box/area strategies (`any_corner`, `all_corners`, `overlap`, `contains`, `percentage`); accepts `prepared_region` for fast Shapely prepared checks. Used by `zones.py`, `crossings.py`, `annotators/anchors.py`. |
| `zones.py` | `Zone`, `Zones` | Polygon zones using Shapely (`shapely.prepared.prep` cached per zone). Tracks `current_count`, `total_entered`, `_tracked_ids`. Updates `det.zones`, `det.zone_names` in place. |
| `crossings.py` | `Crossing`, `Crossings` | Line-crossing counting with side history, `boundary_margin`, `debounce_time`, `minimum_distance`, per-class counts. Updates `det.line_crossings`. |
| `heatmap.py` | `Heatmap` | Fixed-memory `1/4`-res `float32` spatial impulse accumulator (`decay`, `half_life`, `fps`) for multi-hour rolling or cumulative heatmaps; passed to `pf.annotate.heatmap(..., accumulator=...)` or rendered directly. |
| `timer.py` | `TimeTracker` | Tracks `first_seen_time`, `total_time`, zone entry times, crossing times (frame-based with `fps` or wall-clock). |
| `buffer.py` | `Buffer` | Rolling temporal frame+results buffer (`update` returns `(None, None)` while filling, `flush()` drains tail, `get_temporal_context()`). |
| `smoother.py` | `smooth(buffer, temporal_weight_decay)` | Temporal box/confidence smoothing + linear gap interpolation (moves masks/segments/keypoints via `_translate_detection`). |
| `slicer.py` | `SlicedInference`, `auto_slice_size` | Tiled inference with IoU/IoS suppression and NMS/NMM merging. Uses `_translate_detection`. |
| `transforms/` | `image.py`, `detections.py`, `inverse.py` | Image geometric + enhancement ops (`resize`, `rotate`, `flip_*`, `crop`, `clahe`, `to_grayscale`, `auto_contrast`, `gamma_correction`); detection-aware transforms (`rotate_detections`, `flip_*`, `crop_detections`, `crop_around_detections`, `add_padding`); LIFO `inverse_transforms` via `metadata['transforms']`. |

### Internal Cross-Module Coupling Points
- `annotators/utils.py::_get_adaptive_params` caches by `(H, W)` using `utils.ADAPTIVE_SCALE_MULTIPLIER`.
- `colors.py::_get_color_for_prediction` is used by nearly all annotators (`box`, `label`, `mask`, `polygon`, `filled_box`, `oval`, `anchors`, `keypoint`, `keypoint_skeleton`, `classification`).

---

## 4. Verified Bugs, Technical Debt & Sharp Edges

### Correctness Bugs & Technical Debt (Remaining)
- None known (Unicode typography resolved in Stage 1.5A via `_text.py`).

### Performance Hotspots (Remaining)
1. **`SlicedInference.predict`** runs one slice at a time with no batch callback support.

---

## 5. Major Capability Gaps (vs. Supervision & Next-Gen Vision Needs)

*(Nothing here is decided until explicitly approved by the maintainer/user.)*

- **Embeddings & Representation Layer**: No `Embedding` / `Embeddings` container or `Detection.embedding` field; no cosine similarity / top-k retrieval / clustering / prototype zero-shot classification / BoT-SORT ReID appearance matching (without adding torch as a core dep).
- **OCR & Document Vision**: `Detection.text` exists, plus `from_easyocr` and `from_florence2` — but no Unicode text rendering (Pillow/FreeType), no OCR converters (PaddleOCR, Surya, RapidOCR, Tesseract, DocTR, VLM JSON), no text filters (`filter_by_text`), no reading-order sorting / line grouping / paragraph merging, no table/layout hierarchy.
- **Oriented Bounding Boxes (OBB)**: `segments` can hold 4 corners, but no first-class OBB utilities (rotated IoU, rotated NMS, `from_ultralytics` OBB, `from_mayaku` `rboxes`, oriented box drawing).
- **Metrics & Evaluation**: No mAP, confusion matrix, F1/Precision/Recall, IoU matrix utilities, or tracking metrics (HOTA/MOTA/IDF1) — a huge pillar of `supervision` (`sv.metrics`).
- **Dataset I/O & Format Conversion**: No COCO / YOLO / Pascal VOC / Roboflow dataset loaders, splitters, mergers, or exporters (another core pillar of `supervision`: `sv.DetectionDataset`).
- **Visualization Polish**: No trace/trail annotator, no heatmap annotator, no corner-box / halo / rich-Unicode label / collision-avoiding label layout, no image grid/collage (`plot_images_grid`), no composable themes/templates (Phase 1.5).
- **Converters**: Missing `from_mmdet`, `from_onnx` / generic VLM parsers (Qwen-VL, PaliGemma, Gemini, Molmo normalized coords), PaddleOCR / RapidOCR / Tesseract.
- **Live Video / Stream Production Readiness**: `CameraStream` has no drop-stale-frame reader thread or auto-reconnect policy (noted as deferred in `media.py:726`).
