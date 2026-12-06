# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.13.0] - 2026-12-06

`pf.datasets.write` can name each image and hardlink it instead of copying, so images kept
under hashed names export under their real names without doubling disk use.

### Added

- **`pf.datasets.Item` takes a `name`, the file name `pf.datasets.write` gives the image.** Images kept under other names, such as a hash in a media store, can now be exported under their real names. Without a `name`, the image keeps its own file name, as before.
- **`pf.datasets.write(..., link=True)` hardlinks the images instead of copying them.** An export next to the source then takes no extra disk space. Where a link cannot be made, such as on another disk, the image is copied.

## [0.12.1] - 2026-12-06

`pf.datasets.detect` tells a labelled dataset from a plain folder of images before anything is
read.

### Added

- **`pf.datasets.detect(path)` returns the format of the dataset at `path`, or `None` when nothing there looks like a dataset.** An app importing whatever a user drops can now tell "no labels here", which is normal for a folder of photos, from "these labels are broken", which `pf.datasets.read` reports as a `DatasetError`. `detect` raises only when the path does not exist or matches more than one format.

## [0.12.0] - 2026-12-06

PixelFlow now reads and writes labelled datasets: `pf.datasets` opens COCO, YOLO, Pascal VOC
and class-folder datasets as `Detections`, and writes COCO and YOLO. To keep every part of a
labelled object, `Detection.segments` is now always a list of polygons, which is a breaking
change for code that read it as a single polygon. The release also adds new effects
(`glow`, `trail`, `spotlight`, `contour_rings`, `heatmap`), TrueType labels, and
`filter_by_class_name`, and `pf.from_falcon_perception` no longer needs pycocotools.

### Changed

- **Breaking: `Detection.segments` is now always a list of polygon parts, `[[[x, y], ...], ...]`, even when an object has one part.** An object split in two by occlusion, or stored as several polygons in COCO, keeps every part instead of only one. Code that read `det.segments` as one polygon now reads `det.segments[0]`, which is the largest part after `masks_to_segments()`. Setting a single polygon still works: `[[x, y], ...]` is wrapped as one part, so JSON saved by earlier versions loads unchanged. `masks_to_segments()` traces every separate region of a mask, largest first, `pf.annotate.polygon`, `glow`, `spotlight` and `contour_rings` draw every part, and transforms move every part. `pf.mask_to_polygon` still returns the largest region as one polygon. `pf.from_florence2` segmentation results now keep their polygon parts in `segments` only, and leave `masks` empty: before, `masks` held a second copy of the parts because `segments` could not.
- **PyYAML is now a dependency**, used to read the `data.yaml` of YOLO datasets. It is imported only when a YOLO dataset is read or written, so `import pixelflow` is no slower.

### Added

- **`pf.datasets` reads and writes labelled datasets on disk as `Detections` and `Classifications`.** `pf.datasets.read(path)` detects COCO JSON, YOLO (boxes, polygons, oriented boxes and pose), Pascal VOC XML and class folders, and returns a `Dataset` with `classes`, `keypoint_names`, `skeleton` and `items`. Each item holds an image path, its width and height, its split (`"train"`, `"val"`, `"test"` or `None`) and its labels. `pf.datasets.write(dataset, path, format="coco" | "yolo")` writes the labels and copies the images. Errors are `pf.datasets.DatasetError`, which names the file, the line or annotation id and what is wrong, for example `labels/img_12.txt line 3: class 7 but data.yaml has 5 names (class must be 0..4)`.
- **`KeyPoint.visible` records whether a labelled keypoint is visible (`True`), occluded (`False`) or unknown (`None`)**, so COCO and YOLO pose labels keep the difference between visible and occluded landmarks. It survives transforms, `copy()` and JSON.

- **`Detections.filter_by_class_name(class_names, case_sensitive=False, exclude=False)` filters detections by `class_name`**, case-insensitive by default, so closed-vocabulary and open-vocabulary models alike can be filtered by name without looking up numeric class IDs. `filter_by_class_id` stays strictly for `class_id` and now also accepts `exclude=True`. `remap_class_ids` accepts an optional `to_name` to assign a new `class_name` instead of clearing it to `None`.
- **`pf.from_transformers` now converts Hugging Face Transformers outputs**, supporting both `pipeline("object-detection" | "zero-shot-object-detection" | "image-segmentation")` lists and `processor.post_process_object_detection` / `post_process_grounded_object_detection` dicts (DETR, RT-DETR, OWL-ViT, GroundingDINO).
- **`Detections` container ergonomics:** `Detections(items)` accepts an iterable of `Detection` objects, `a + b` and `Detections.merge(collections)` combine collections, `detections.filter(predicate)` runs arbitrary per-detection filters, `.xyxy` / `.confidences` / `.class_ids` / `.tracker_ids` expose vectorized NumPy arrays, `copy(share_masks=True)` avoids duplicating raster masks, `remove_duplicates(..., class_agnostic=False)` deduplicates per class, and `to_json(indent=None)` outputs compact JSON on both `Detections` and `Classifications`.
- **Annotator coloring and crossings polish:** all detection annotators now accept `color_by="class" | "track" | "instance"`, `pf.annotate.label` accepts `colors`, `palette`, `color_by` and canonical `"left_center"` / `"right_center"` positions, `pf.annotate.crossing` is exported publicly, and `pf.annotate.crossings(image, mgr, **kwargs)` forwards styling options to `crossing()`.
- **`Detection.translate(dx, dy, canvas_shape=None)` and `Detections.translate(dx, dy, canvas_shape=None)` shift boxes, keypoints, segments and masks in place**, promoting the shared internal translation helper to a public method.
- **`pf.from_arrays` now accepts `tracker_ids` and optional `scores`**, and `from_ultralytics` and `from_supervision` delegate directly to it.
- **TrueType Unicode typography, rounded/frosted pills, and smart label placement:** text annotators (`label`, `classification`, `zones`, `crossing`, `keypoint`) now render via a cached Pillow TrueType sprite engine with seven bundled SIL OFL 1.1 fonts (`pf.annotate.AVAILABLE_FONTS`: `"sans"`, `"mono"`, `"condensed"`, `"cyber"`, `"playful"`, `"pixel"`, `"comic"`), custom `.ttf`/`.otf` path support, and `"hershey"` fallback. `pf.annotate.label` also adds `font`, `font_size`, `border_radius`, `bg_opacity`, `blur_bg` (frosted glass), `smart_position` (non-overlapping placement), and luminance auto-contrast when `text_color=None`.
- **`pf.annotate.glow` draws fast quarter-resolution additive neon bloom around masks, polygons, or boxes**, using a dual-pass tight+wide blur composited strictly inside the active region with an optional luminous core filament and `merge` support to smoothly fuse nearby same-class glows.
- **`pf.annotate.trail` draws stateless fading, tapering motion trails for tracked objects** from a `pf.Buffer` or any oldest-to-newest sequence of `Detections`, with trajectory smoothing, optional outer glow, and per-track ROI compositing.
- **`pf.annotate.spotlight` dims, desaturates, or blurs the background while keeping detections sharp**, supporting masks, polygons, boxes, outward `padding`, and fast SIMD soft `feather` transitions.
- **`pf.annotate.contour_rings` draws stateless padded concentric rotating dashed contours around masks, polygons, or boxes**, advancing automatically from `det.total_time` or `t`, with independent per-ring speeds/dashes, track-birth `reveal`, optional `glow`, and same-class ring `merge`.
- **`pf.annotate.heatmap` and `pf.Heatmap` draw fast quarter-resolution spatial density heatmaps** from a single `Detections`, a `pf.Buffer`/history sequence, or a fixed-memory `pf.Heatmap(half_life=..., fps=...)` accumulator for multi-hour streams, with cached RGB colormaps (plus custom RGB stops) and zero-at-cold transparency.

### Fixed

- **`pf.from_falcon_perception` decodes RLE masks without pycocotools.** Falcon Perception results with masks used to raise `ImportError` unless pycocotools was installed, a dependency pixelflow never listed and one that builds from C source. PixelFlow now decodes COCO RLE itself, compressed strings included, with the same decoder `pf.datasets` uses for COCO crowd masks.
- **`from_ultralytics` now raises `ValueError` on multi-image lists** instead of silently dropping every image after the first (matching `from_ultralytics_classification` and `from_transformers`).
- **`pf.annotate.keypoint_skeleton` warns when detections carry only unnamed keypoints**, rather than silently drawing nothing when `labels` with keypoint names were omitted.
- **`TimeTracker.update` warns once after 10 frames if no detection ever carries a `tracker_id`**, matching `Crossings` so missing tracking is caught early without warning during tracker warmup.

- **`colors.py` palettes are now true RGB**, matching their color names. `DEFAULT_PALETTE` and parts of `VIBRANT_PALETTE` and `PASTEL_PALETTE` still held BGR tuples from OpenCV, so "Vivid Orange" drew blue and "Strong Blue" drew orange.
- **`Detection.copy()` deep-copies `metadata`**, so branching transform pipelines no longer share and corrupt `metadata["transforms"]`.
- **`Detections[start:stop]` returns a `Detections` collection instead of a plain `list`**, matching `Classifications` so slices chain with filters and annotators.
- **`from_ultralytics` now converts oriented bounding box (`result.obb`) models** (keeping the four rotated corners in `segments` and the hull in `bbox`) and no longer retains raw `result.masks` on the returned `Detections` (which kept GPU mask tensors alive).
- **`from_supervision` and `from_rfdetr` now read `data["class_name"]` and `tracker_id`**, and leave `class_name` as `None` instead of fabricating `str(class_id)` when no names are supplied.
- **`SlicedInference` NMM box merging preserves every detection field** (including `inference_id`, `tracker_id`, `labels`, `zones` and timing) without sharing mutable lists or metadata.
- **`Crossing.minimum_distance` now checks movement on an object's first crossing too** (it previously only recorded positions once a crossing triggered), and `Crossings.update` resets `detection.line_crossings` per call so repeated calls do not duplicate events.
- **`pf.annotate.label` keeps labels inside the image bounds** (a `top_left` label on a box at `y = 0` is no longer clipped off the top) and scales text stroke thickness with image size.
- **`pf.annotate.filled_box` and `zones` now blend inside each shape's bounding rectangle** instead of copying the full frame for every box or zone, and `filled_box` is listed in `pixelflow.annotators.__all__`.
- **Point-only zone strategies skip allocating a Shapely `box` per detection**, avoiding unnecessary geometry work on every frame.
- **`TimeTracker` now tracks continuous zone dwell time, stops growing `total_time` after an object disappears, and reports `since_line_crossing` on frames after a crossing.** Leaving a zone resets that zone's timer on re-entry; `get_tracker_stats(id)["total_time"]` measures up to the object's last sighting rather than the current frame; `get_detailed_stats` reports elapsed time since recorded crossings even after `detection.line_crossings` clears on later frames.
- **Filter chains share raster masks, `remove_duplicates` / `filter_overlapping` / `SlicedInference` use vectorized NumPy IoU, and `Zone` caches a Shapely prepared polygon.** `SlicedInference` also preserves distinct overlapping OCR detections when `class_id` is `None` and `text` differs.
- **Dense-mask and label annotators now use bbox-scoped fast paths:** `glow`, `spotlight`, and `mask` crop full-frame binary masks to each detection's bounding box (falling back to the mask's own bounds when the box is missing or too small), `mask` blends each cluster of overlapping masks once inside its own rectangle, opaque sharp labels fill their background with a single OpenCV rectangle, and opaque rounded labels blend only their four corner patches instead of the whole label.

### Removed

- **Removed dead `Detections.show()`, `Detections.to_json_with_metrics()`, and unused `Detection.labels`.** `show()` was a no-op, `to_json_with_metrics()` was identical to `to_json()`, and `labels` was unused across converters, filters and annotators (`metadata` holds custom per-detection attributes).
- **Removed `pf.annotate.fps_counter`, `pf.annotate.grid_overlay`, the broken `pf.annotate.ADAPTIVE_SCALE_MULTIPLIER` re-export, and five empty annotator stub files** (`dot`, `heatmap`, `motion_dots`, `motion_trails`, `scale_bar`). `fps_counter` used process-global state with an unused `detections` parameter; `grid_overlay` was a niche prototype; `ADAPTIVE_SCALE_MULTIPLIER` was a value copy that had no effect.
- **Removed `pf.transform.normalize`, `standardize`, `rotate_to_align`, and `update_bbox_from_keypoints`.** `normalize` and `standardize` produced `float32` arrays outside PixelFlow's `uint8` RGB contract (model preprocessing belongs to the model wrapper), and `rotate_to_align` / `update_bbox_from_keypoints` were single-project keypoint helpers.

## [0.11.0] - 2026-11-21

The docs come with the package, so coding agents can read the docs of the installed version
offline.

### Added

- **The docs pages now ship inside the package**, in `pixelflow/docs/` next to the code, with
  `llms.txt` listing every page and what it covers. Coding agents working in your project can
  read the docs of the version you have installed, without the internet. The images stay on
  the website, so the install grows by about 200 KB.

## [0.10.0] - 2026-11-20

Videos can be read at a set number of frames a second, spaced evenly even in phone videos whose
frame rate changes, and every frame you get says which frame of the file it is and when it was taken.

### Added

- **`VideoReader(rate=2)` reads 2 frames a second, picked by the frames' own times.** It
  returns the first frame of every half second. `stride` takes every Nth frame instead, so in a
  video whose frame rate changes as it plays (common from phones) it takes more frames from the
  fast parts. `fps` is the rate, so a writer made with `like=` plays at the right speed.
  `read_video` takes `rate` too. It cannot be combined with `stride`.
- **`VideoReader.frame_number` and `frame_time` say which frame was just returned**: its number
  in the file, counting from 0, and its time in milliseconds. They work with `stride`, `rate`,
  `start` and `read_frame`, so a result can be drawn back on the original frame, read again, or
  passed to a tracker as its `timestamp`.

## [0.9.0] - 2026-11-20

Transparent images can be saved: `save_image` and `encode_image` write RGBA cut-outs to PNG,
WebP and TIFF, and refuse formats that would lose the transparency.

### Added

- **`save_image` and `encode_image` write RGBA images and keep their transparency**, for
  example a cut-out from background removal. An HxWx4 `uint8` array is taken as RGBA and
  written to `.png`, `.webp`, `.tif` or `.tiff`. For a format without transparency, such as
  `.jpg` or `.bmp`, they raise a `ValueError` instead of dropping the alpha or choosing a
  background colour. RGB images encode to the same bytes as before. `read_image` still returns
  RGB.

## [0.8.0] - 2026-11-20

PixelFlow is now licensed under Apache 2.0 and ships five multi-object trackers ported from
roboflow/trackers, replacing `ByteTracker`. `VideoReader.read_frame` reads an exact frame from
phone videos too. Many fixes: smoothing, masks, transforms, `Buffer`, zones and crossings, and
the Mayaku and Ultralytics converters.

### Added

- **`VideoReader.read_frame(n)` returns exactly frame *n*, even when the frame rate changes
  during the video.** `seek()` converts a frame number to a time using the average frame rate,
  so in such videos (common from phones) it can land on another frame. `read_frame` counts every
  frame from 0, whatever `stride` is, and iteration continues after it. The first call for frame
  *n* decodes up to *n* to learn the frame times; later calls are a seek and a few decodes.
  `VideoReader.timestamps()` returns every frame's time in milliseconds.

### Changed

- **License: PixelFlow is now licensed under the Apache License 2.0** (was MIT), the license
  of the tracker code ported from roboflow/trackers, so the whole package has one license.
  `NOTICE` credits that code. Releases up to 0.7.0 remain available under MIT.

- **New trackers: `pf.tracker.ByteTrack` and `pf.tracker.SORT`, ported from
  [roboflow/trackers](https://github.com/roboflow/trackers) (Apache-2.0).** They replace
  `pf.tracker.ByteTracker`. The port takes and returns PixelFlow `Detections` and gives
  the same tracker IDs as upstream on the MOT17 validation detections. `update` now
  returns a copy in the input's order and leaves the input unchanged; unconfirmed
  detections have `tracker_id = None`; IDs start at 1. Both accept an optional
  `timestamp` for variable frame rates, and `tracked_objects` lists every live track
  with its predicted box. ByteTrack's defaults change: a new track needs a confidence of
  0.7 (was 0.25) and 2 frames (was 3). Provenance and changes:
  `pixelflow/tracker/UPSTREAM.md`.
- **More trackers from roboflow/trackers: `pf.tracker.OCSORT`, `pf.tracker.BoTSORT` and
  `pf.tracker.CBIoU`.** OC-SORT recovers tracks after occlusions. BoT-SORT compensates camera
  motion: pass the RGB frame as `update(detections, frame=frame)`, or a known 2x3 transform as
  `cmc_transform=`. C-BIoU matches with buffered (enlarged) boxes, for fast or irregular motion.
  All give the same tracker IDs as upstream on MOT17. Upstream's optional ReID (appearance)
  matching for BoT-SORT is not ported. Unlike upstream, `frame_rate=None` (a video that reports
  no rate) counts as 30, and BoT-SORT warns once when camera motion compensation is on but
  `update` gets no frame.

### Fixed

- **`smooth` keeps what it is given.** It returns every detection of the frame, in order
  (untracked ones were dropped when others were tracked), keeps `labels`, `line_crossings`,
  `total_time` and `first_seen_time`, and always returns a new `Detections` (at the edges it
  returned the buffer's own). A filled-in box is placed by distance, not at the midpoint, and
  its masks, outline, keypoints and metadata come with it. An even buffer now smooths too; it
  returned every frame unsmoothed.
- **`shift_masks` cuts a raster mask at the canvas edges** instead of failing (or wrapping) for
  a negative offset or a mask that runs off the canvas, and rounds a fractional offset.
- **`TimeTracker` sets `first_seen_time` on every frame, in seconds.** It was set only on an
  object's first frame, so `filter_by_first_seen_time` dropped every object on later frames,
  and it held a frame number (with `fps`) or a `datetime`. It is now seconds from the start of
  the video with `fps`, or a Unix timestamp without; `get_tracker_stats` gives the same, and
  the `first_seen`, `zone_times` and `line_cross_times` attributes now hold seconds too.
- **Zones and crossing lines get distinct default colors.** The color was picked from
  `hash(id) * 0.618 % 1`, which is always 0 for numbers that large, so every zone and line was
  the same red. Integer ids now step through the hues; named ids use a stable checksum.
- **`Crossing` refuses anchors it cannot test.** A list of anchors, or a zone test such as
  `"overlap"`, silently tested the box center. `triggering_anchor` (and the `strategy` override
  of `Crossings.update`) must now be one of the nine box points, or it raises `ValueError`.
- **`Crossings` no longer warns during a tracker's first frames.** It warned "No detections have
  tracker_id" on every frame without ids, which includes the first frames of every correct loop.
  It now warns once per line, if no detection has had an id after 10 frames.
- **`pf.annotate.mask` is about 15x faster on video.** It drew and blended each mask over
  the whole frame (about 7 ms per mask at 1080p); it now works inside each mask's bounding
  rectangle. Output is pixel-identical, overlapping masks included.
- **`from_mayaku` reads what a Mayaku predictor returns today**: a `Detections` with
  `boxes`, `scores`, `labels`, `masks` and `keypoints`.
- **`from_ultralytics` on `model.track()` results reports the real confidence and class.**
  Tracking puts the track id before the confidence and class in `boxes.data`, and the
  converter read fixed columns, so every tracked detection had its track id as its
  confidence (1.0, 2.0, ...) and a class taken from the confidence. It now reads
  `boxes.xyxy`, `boxes.conf` and `boxes.cls`.
- **`inverse_transforms` undoes rotations.** It rebuilt the rotation for the wrong canvas,
  so a box rotated 30° came back hundreds of pixels away. It now applies the inverse of the
  matrix `rotate_detections` recorded to boxes, keypoints, outlines and masks. Raster masks
  are now warped with nearest-neighbour interpolation in both directions.
- **`inverse_transforms` undoes `add_padding` exactly.** The padding was recomputed from the
  padded box, so boxes came back smaller ([100, 200, 300, 400] padded by 0.1 came back as
  [104, 204, 296, 396]). `add_padding` now records the padding in pixels; older history
  without it is left padded, with a warning.
- **Round trips through `rotate_detections` and `crop_detections` give the original boxes
  back.** Both record the box before and after; when the box is unchanged at inversion, the
  original is restored instead of the larger envelope (rotation) or the cut box (crop).
  `inverse_transforms` after a crop also puts raster masks back at the original image size.
- **`crop_detections` cuts boxes at the crop's edge** instead of leaving coordinates outside
  the cropped image (a box from x = -600 to 34). A crop area past the image is clipped first,
  so boxes no longer shift by the part that was outside. Keypoints outside the crop are kept,
  so their positions in the list stay the same. A box that only touches the crop is dropped.
- **`Buffer` returns every frame.** The first `delay` frames were never returned and the last
  `delay` stayed in the buffer, so 5 frames of every video were lost with `frames=5`.
  `update` now returns `(None, None)` while nothing is ready, instead of a black frame and
  empty `Detections` that ended up in output videos, and returns frame 0 as soon as its
  future frames have arrived. The new `Buffer.flush()` yields the frames left at the end.
  Loops that tested `buffer.is_full` should test `frame is None`. `smooth` follows the frame
  the buffer returned and smooths it only with a full window; frames near the start and end
  are returned unsmoothed.
- **`SlicedInference` moves masks, outlines and keypoints to image coordinates**, not only
  boxes; raster masks are placed on an image-sized canvas. A `detector_func` that returns
  something other than `Detections` raises `TypeError`; it was silently treated as no
  detections. `ios_threshold` is now applied as given (it had no effect below 0.9); its
  default is 0.9, which keeps the previous results. An overlap of 1.0 no longer hangs
  `generate_slices`. `min_slice_area_ratio` never had an effect: passing it warns, and it
  will be removed.
- **`from_pil` returns RGB `uint8` HxWx3 for every PIL mode**: RGBA gave four channels and
  grayscale two dimensions. An alpha channel is dropped with a warning, as in `read_image`.
- **Docstrings:** `gamma_correction` said values below 1 brighten; the code brightens above
  1, and the docstring now says so. The transform docstrings no longer say detections are
  modified in place (a copy is returned) and no longer read images with `cv2.imread`, which
  gives BGR.

### Removed

- **`mode` of `Crossing` and `Crossings.add_crossing`.** It was meant for lists of anchors, which
  never worked, and was never read.
- **`pf.tracker.ByteTracker`**, with `STrack`, `TrackState`, `KalmanFilter`, `matching` and
  `get_metrics()`. Use `pf.tracker.ByteTrack`; its parameters are `track_activation_threshold`,
  `lost_track_buffer`, `frame_rate`, `minimum_consecutive_frames`, `minimum_iou_threshold`
  and `high_conf_det_threshold`. A new track needs a confidence of at least both
  `track_activation_threshold` and `high_conf_det_threshold`.
- **`from_datamarkin`.** The Datamarkin API converter is gone, along with its tests and
  its rows in the README and documentation guide. Code that called it should build
  `Detection` objects directly, or use `Detections.from_dict` if the data is already in
  pixelflow's own format.

## [0.7.0] - 2026-11-12

Results can be read back. `to_dict()` and `to_json()` have always written a result
out, but nothing read one in: a caller had to know which keys a `Detection` takes and
decode each mask by hand, and every project that stored results kept its own copy of
that list. A field added here then went missing there without anyone noticing.

### Added

- **`Detections.from_dict(items)` and `Detections.from_json(text)`**, with
  `Detection.from_dict` and `KeyPoint.from_dict` underneath. The inverse of `to_dict()`
  and `to_json()`: masks are decoded back to arrays with the pixels, dtype and shape they
  were written with, keypoints become `KeyPoint` objects, and every other field is
  restored.

  Unknown keys are ignored and missing keys take the constructor's defaults, so a
  dictionary written by another pixelflow version still reads. The field list is taken
  from the constructor itself, and a test holds `to_dict()` to the same set, so the two
  directions cannot drift apart.

  Values go through the same validation as any new detection, and a collection is built
  through `add_detection`: a row with no valid `bbox`, or a NaN confidence, is dropped
  as it would be from a converter. Nothing `to_dict()` writes is affected. A mask in a
  format `decode_mask` does not know raises instead of being dropped.

  The restored result shares nothing with the dictionary it came from. `to_dict()` hands
  out `metadata`, `zones` and the other containers by reference, so they are copied on
  the way back in.

- **`Classifications.from_dict(items)` and `Classifications.from_json(text)`**, with
  `Classification.from_dict` underneath, under the same rules. `to_dict()` writes the
  rows only, so the collection's own `inference_id` and `metadata` are not restored.

## [0.6.0] - 2026-11-12

Raster masks can now become polygons. Every segmentation model answers in pixels, and
until now only the Ultralytics converter filled `segments`, by passing through polygons
Ultralytics had computed itself. Any other source left `segments` empty, so its results
could not be drawn as outlines or stored without the raster.

### Added

- **`pf.mask_to_polygon(mask, tolerance=1.5)`.** One raster in, one polygon out, in the
  shape `Detection.segments` holds. It traces the outer boundary of the largest
  4-connected region - holes and smaller islands are dropped, because `segments` is a
  single outline - and simplifies it with Douglas-Peucker.

  Vertices sit on pixel corners: a mask covering columns 10..19 spans x = 10 to x = 20.
  `cv2.findContours` alone traces pixel centres, which shrinks every object by half a
  pixel per side and gives a one-pixel-wide line zero area. The outermost vertex on each
  side is never simplified away, so the box around the polygon equals the box around the
  mask at any tolerance, and a filled rectangle returns exactly its four corners.

  The default tolerance is 1.5 because the pixel staircase on a slanted edge is itself
  about a pixel of noise: at 1.0 an 800 px object keeps ~240 points, at 1.5 it keeps ~50.

- **`Detections.masks_to_segments(tolerance=1.5, keep_masks=True)`** and the same method
  on `Detection`. Fills `segments` from each detection's raster and returns `self` for
  chaining. Rasters stay in `masks` unless `keep_masks=False`. Detections with no raster,
  or an empty one, are left unchanged. Existing `segments` are replaced where a raster is
  present, which is also how Ultralytics' approximate polygons are brought onto the
  pixel-corner convention.

### Changed

- **`simplify_polygon` runs on OpenCV instead of Shapely, and lives in
  `pixelflow.masks`** (was `pixelflow.validators`). It returns `[[x, y], ...]`
  rounded to two decimals and not closed, where it used to return tuples with the first
  point repeated at the end. `preserve_topology` is still accepted and now ignored.
  This reaches `Detection.simplify_masks()` and `Detections.simplify()`, which call it.
  Shapely remains a dependency: zones are built on it.

### Removed

- **Python 3.9 support.** It reached end-of-life in October 2025 and GitHub's current
  runner image no longer provides it, so it can no longer be tested. `requires-python`
  is now `>=3.10`; pip on 3.9 keeps resolving to 0.5.0.

### Fixed

- **`Detection.simplify_masks()` on a raster mask.** Its docstring promised rasters were
  left unchanged, but every mask was handed to the polygon simplifier. Rasters now pass
  through untouched.

## [0.5.0] - 2026-08-27

Media I/O is rebuilt around one idea: **size is discovered, rate is declared.** A
processing loop is allowed to change a frame's size -- resizing is the caller's
business, and so is resizing their detections to match -- so a sink takes its size
from the frames it is given. A loop cannot change the frame *rate*, so that has to
cross from source to sink, and it is now the only thing that does.

### Removed

- **`width=` on `VideoReader`, `CameraStream`, `VideoWriter`, `read_image` and
  `read_video`.** Resizing on the way through made a reader's own `.width` report the
  post-resize number while the true size hid in `_raw_width`, so anything asking how
  big a video was got the wrong answer; it also put the original frames permanently
  out of reach. It existed only because `pf.transform` had no `resize`. It does now.
  The parameter survives as a sentinel that raises with the replacement line, because
  a bare `TypeError` says what broke but not what to write instead.

  Migration: `pf.transform.resize(frame, width=640)` inside the loop.

- **`len(reader)`.** `len()` promises an indexable, re-iterable sequence whose length
  is exact. A decode-forward stream is none of those, and several container formats
  derive their frame count from duration x rate, so `len(list(reader))` could differ
  from `len(reader)`. Calling it now raises with an explanation rather than returning
  a number that might be wrong. Use `.frames` for a progress total.

- **`reader.frame_count`** is now **`reader.frames`**, named as the estimate it always
  was. The old name raises pointing at the new one.

- **`__del__` on the reader, stream and writer.** It ran at interpreter shutdown when
  `cv2` may already have been torn down. The context managers are the real path, and
  OpenCV releases its own captures.

### Added

- **`pf.transform.resize(image, *, width=..., height=...)`.** Exactly one axis;
  the other follows from the aspect ratio, so the function can change an image's size
  but never its shape. Both are keyword-only: the readers took a `width=` for the whole
  of 0.4, and a call that kept working while silently changing which axis it meant
  would be worse than one that stops. Interpolation is chosen, not offered --
  `INTER_AREA` shrinking, `INTER_LINEAR` growing -- because a caller has no way to know
  which is right. Returns the input array untouched when it already matches.

- **`stride=` on `VideoReader` and `CameraStream`.** Yields every Nth frame, skipping
  the rest with `grab()` rather than `read()`: inter-frame coding means a skipped frame
  still has to be walked, but it does not have to be retrieved or colour-converted.
  Measured at 1.43x on 720p at `stride=5`.

- **`VideoWriter(path, like=source)`.** Takes the frame rate from a source. This is the
  one value that must cross the reader/writer join and the one that is easy to get
  wrong: reading every 5th frame of a 25 fps file is a 5 fps sequence, and a writer
  handed 25 produces a file that plays five times too fast. `like=` carries the
  corrected rate, so that file is unconstructible rather than merely catchable.

- **`read_image` accepts encoded bytes and arrays, not only paths.** `str`/`Path`
  decodes a file; `bytes`/`bytearray`/`memoryview` decodes a buffer, which is how an
  HTTP upload, an S3 object or a database blob actually arrives; an `np.ndarray` is
  checked and returned unchanged. Channel order is established at decode and
  invisible afterwards, so there has to be exactly one decoder -- otherwise every
  caller with bytes writes `cv2.imdecode` themselves and has to remember the
  BGR-to-RGB step, which is the mistake this function exists to make unmakeable.

  Both decode paths use `IMREAD_COLOR`, deliberately and in step: `IMREAD_UNCHANGED`
  ignores EXIF orientation, so the same file would come back rotated differently
  depending on whether you passed the path or its bytes. A test asserts the two
  agree, because nothing else would notice if they stopped.

  An array is the one input whose channel order cannot be verified -- shape, dtype
  and channel count are checked, but RGB versus BGR is not recoverable from pixels.
  It is therefore *trusted*, and the docstring says so: an array from `cv2.imread`
  is BGR, and the fix is to pass the path instead.

  A URL is still not a source. Reading a file must not make a network request; see
  the 0.4.0 note on `pf.assets`.

- **`pf.encode_image(image, ".png") -> bytes`**, the mirror of `read_image`'s buffer
  branch. Accepting bytes in with nothing to hand bytes out is the asymmetry that
  makes every HTTP handler hand-roll `cv2.imencode` -- along with the RGB-to-BGR
  step that goes with it, which is the one that gets forgotten. An unsupported
  format raises `ValueError` rather than leaking a raw `cv2.error`.

  **`save_image` now encodes through it** rather than calling `cv2.imwrite` itself.
  A function whose docstring says there must be one encoder should not sit next to a
  second one: the RGB-to-BGR conversion and the format handling now exist once, and
  `save_image` keeps only what is genuinely its own -- the parent-directory and
  missing-extension checks, which are path concerns. Its failure-to-write exception
  is consequently `OSError` rather than `RuntimeError`; the `ValueError` for a bad
  image or an unwritable format is unchanged.

- **`is_live`** on both sources, and a shared fact surface -- `width`, `height`, `fps`,
  `frames`, `duration` -- with the same names and the same meanings on each. Swapping a
  file for a camera is one line, and `is_live` is the only thing worth branching on.
  `read()` is shared too, so the `while True: frame = source.read()` webcam idiom works
  for a file; both sources run the same iteration loop rather than a copy of it.

- **`start=`** on `VideoReader`, equivalent to `seek(start)` at open.

### Changed

- **`fps` and `frames` are `None` when unknown, and both are divided by the stride.**
  OpenCV reports `0.0` for a rate it does not know, which is routine for cameras and
  common for streams; `0.0` flowed straight into a writer and produced a file that
  would not play. `None` cannot be mistaken for a number, so it forces a caller to
  have a policy. `duration` is unaffected by the stride -- striding changes how many
  frames you look at, not how much time the source covers. `frames / fps` approximates
  it rather than equalling it: `frames` rounds up to count the frames you actually
  receive, so a source whose length is not a multiple of the stride reports up to one
  stride more time than it has. `duration` is the property to ask for a length.

- **Iteration no longer rewinds.** `__iter__` used to seek to frame 0 on every call,
  which made `seek()` unobservable -- `seek(1000)` then iterating returned frame 0 --
  and is impossible for any non-seekable source. Iteration now continues from the
  current position. Replay is `reader.seek(0)`, stated rather than implied.

- **`CameraStream` takes its size from a frame decoded at open.** A device's reported
  `FRAME_WIDTH`/`HEIGHT` is frequently the driver's default rather than what it hands
  over. The probe frame is the first one yielded, not a discard. `VideoReader` keeps
  reading its size from metadata -- OpenCV applies a container's rotation flag to both
  the reported size and the decoded array, verified on a file carrying `rotation=90`
  -- but now corrects itself against the first frame actually handed out, so the facts
  can never describe an array nobody received.

- **`read_image` states what it does.** Always RGB `uint8` `HxWx3`: grayscale is
  expanded, which is lossless, and an alpha channel is dropped, which is not -- so the
  drop now warns. **EXIF orientation is applied**, matching what `VideoReader` does
  with a rotated video and what a model needs to produce upright coordinates. Worth
  knowing when debugging a coordinate mismatch: annotations made by a tool that ignores
  EXIF will not line up with this array.

- **`display_video` and `display_image` keep `width=`.** A display is the end of the
  line, so shrinking a 4K frame to fit a laptop screen cannot affect anything
  downstream. The array passed in is not modified.

### Fixed

- **`VideoWriter` no longer silently truncates a file.** `cv2.VideoWriter` drops a
  frame whose size differs from the first and reports nothing, so a run ended with a
  short file, an accurate-looking `frames_written`, and no error anywhere. Writing 10
  frames could produce 5. A mismatch now raises.

- **`VideoWriter.write` and `save_image` no longer encode non-RGB arrays as colour
  nonsense.** `cv2.cvtColor` accepts a 2D grayscale or 4-channel array for `RGB2BGR`
  and quietly returns `HxWx3`, so those were written with no complaint -- a plausible
  file full of wrong colours. Both now check for `uint8` `HxWx3` first, through one
  shared guard, because the contract belongs to the library and not to one class.

- **A bad frame rate fails at construction.** `fps` of `0`, `None`, `NaN`, `inf` or a
  negative number produced a writer that failed to open on the first `write()`, hours
  into a run, with a message that blamed the output path.

- **Undecodable image data raises `ValueError`, not `RuntimeError`.** Bytes that are
  not an image, or a file that exists but is not one, are a bad *value* rather than a
  runtime failure -- which is what lets a service turn them into a 400 without
  widening what it catches. A missing file is still `FileNotFoundError` and a
  directory is still `IsADirectoryError`.

  **`VideoReader`, `CameraStream` and `VideoWriter` were converted too**, so the rule
  holds for the whole module rather than for its image half: a file that exists and
  is not what it claims to be raises `ValueError` whether it was meant to be an image
  or a video, and one `except ValueError` covers both. `RuntimeError` no longer
  appears anywhere in `media.py`. The rule itself is written down in the module
  docstring rather than left implicit in one function's `Raises:` block.

  Two honest edges are recorded there rather than papered over. A live source that
  will not open is also `ValueError`, because `cv2.VideoCapture` reports failure as a
  bare `False` and cannot say whether the URL was wrong or the device was merely
  busy. And `CameraStream` cannot raise `FileNotFoundError` for a missing path the
  way `VideoReader` does, because its source may be a device index or a URL, so it
  has no path to resolve.

- **A malformed codec fails at construction.** A FourCC that is not four characters
  reached `cv2.VideoWriter_fourcc` at the first `write()` and surfaced as a bare
  `TypeError` about argument counts -- hours into a run, from a line that never
  mentions the codec. `VideoWriter` now checks it on the line that set it, as it
  already did for `fps`. A well-formed but unavailable codec still cannot be detected
  until the lazy open, and now says so.

- **`save_image` names the cause.** A missing parent directory raises
  `NotADirectoryError` instead of "Failed to write image", which named only the
  symptom; a missing or unwritable extension raises `ValueError` instead of leaking a
  raw `cv2.error` through a PixelFlow API.

- **`_resolve_path` chains its exceptions** with `raise ... from`.

### Tests

The suite drove a single synthetic 640x480 landscape file, which is why none of the
above could fail a test. It now covers portrait video, EXIF-rotated JPEGs, grayscale
and RGBA images, and frame-identity assertions for seeking and striding that compare
against decoded ground truth rather than authored pixel values -- mp4v is lossy, so a
frame written as solid 50 comes back as 46. `CameraStream` is driven by a file path,
which `cv2.VideoCapture` accepts wherever it accepts a device, so the whole live
contract is testable without hardware. `pixelflow/media.py` coverage: 91%.

### Not done, deliberately

- **Reconnect-on-drop and a frame-drop policy for `CameraStream`.** A live source that
  blocks when its consumer falls behind accumulates latency until the device's own
  buffer overflows, so the frames being processed are minutes old. That policy belongs
  in the stream, not the consumer -- but there is no live consumer yet to design
  against, so the seam is marked and left empty rather than guessed at.

- **A folder-of-images reader.** A dataset directory is a `for path in sorted(...)`
  that callers already know how to write, and absorbing it would drag per-frame
  provenance and non-homogeneous sizes into a contract that does not need them.

- **A `process_video(source, target, callback)` helper.** The loop is where the
  caller's program lives -- tracker state, zone counters, timers, an early `break`.
  Taking it away means every loop-level concern returns as a parameter.

## [0.4.0] - 2026-08-27

### Removed
- **`pf.assets` and the implicit download behind every file read.** `read_image` and
  `VideoReader` resolved a path by checking the disk and then, for anything not found,
  asking `dtmfiles.com` for it. A mistyped filename was therefore not an error but a
  network request -- one that could block for the full 30-second socket timeout, and one
  whose success wrote a file into the caller's working directory under `./dtmfiles/`.
  A read had a write as a side effect, and the only way to get a prompt "no such file"
  was to be offline.

  It also cost every user 30 ms of the 166 ms `import pixelflow` takes -- 18%, spent on
  `urllib.request` and `hashlib` for a convenience that existed to shorten a quick-start
  snippet. Import now measures 136 ms. The module had exactly one caller in the library,
  and that caller is gone.

  Migration: fetch the file yourself and pass a path that exists.

### Changed
- **A path that is not there says so, and says where it looked.** `FileNotFoundError` now
  carries the resolved absolute path, which is the part that reveals a wrong *relative*
  path -- the common case, and the one the old message could not distinguish from a failed
  download.
- **A directory raises `IsADirectoryError`.** Passing one previously reached `cv2.imread`,
  which returns `None`, which surfaced as "Failed to decode image" -- a decoding message
  for something that was never a decoding problem.

### Fixed
- `_resolve_path` no longer catches every `Exception` and re-raises `FileNotFoundError`
  without chaining, which discarded the reason a download failed. There is no download
  left to fail.

## [0.3.2] - 2026-08-23

### Fixed
- **`smooth()` no longer emits the same `tracker_id` twice in one frame.** A tracker missing
  from the frame being smoothed but present either side of it was claimed by both halves of the
  function: the smoothing pass, which happily works without a current-frame detection, and the
  interpolation pass, which exists precisely for that case. One object came back as two rows
  sharing an id, which breaks the one-id-one-instance-per-frame guarantee everything downstream
  keys on -- zones and crossings would have counted the object twice for exactly the frames it
  was occluded. Both halves now split on a single definition of "present in this frame", so they
  cannot disagree about who owns a tracker.
- **`smooth()` warns instead of silently dropping untracked detections.** Smoothing matches a
  detection to itself across frames, which only a `tracker_id` can establish, so detections
  without one grouped into nothing and the function returned empty. Callers who forgot to run
  the tracker lost every detection with no error and no warning. It now warns and returns the
  frame unsmoothed, matching how `crossings.update()` already reports the same mistake.

### Added
- Unit and scenario tests for `tracker` and `smoother`, the two least covered modules in the
  library (`bytetrack.py` 12%, `matching.py` 15%, `smoother.py` 73%). The tracker tests drive
  whole sequences and assert on identity rather than internals -- occlusion, crossing objects,
  re-entry, crowding, and the second association stage -- because a tracker can pass every unit
  test and still switch identities the moment two objects cross.
  One test is marked `xfail`: association is IoU-only, so once frame-to-frame displacement
  exceeds roughly 0.6x the box width the first match never happens, velocity is never learned,
  and no track is ever confirmed. That is the camera-motion-compensation gap, recorded rather
  than hidden.

## [0.3.1] - 2026-08-23

### Added
- **Continuous integration.** The suite runs on push to `main` and on every pull request across
  Python 3.9 through 3.12. The workflow installs `libgl1` before anything else: `opencv-python`
  links against libGL, which the runner image does not carry, so `import cv2` fails before a
  single test runs without it.
- **Tag-driven PyPI publishing.** Releasing is `git tag vX.Y.Z && git push --tags`. A version can
  never be re-uploaded to PyPI, so everything that could reject a release runs first -- the test
  suite, a check that the tag matches `__version__`, and `twine check` on the built artifacts.
  Upload goes through Trusted Publishing, which mints a short-lived OIDC token per run rather
  than keeping an API token in repository secrets.

### Fixed
- The README badge advertised Python 3.8 while `pyproject.toml` has required 3.9 since 0.2.0.

## [0.3.0] - 2026-08-23

### Added
- **`Classifications`, a result type alongside `Detections`.** A detection row is an independent
  instance — three rows mean three objects. A classification row is a competing hypothesis about
  one image — three rows mean three candidate answers for the same picture. Most of `Detections`
  is wrong for the second kind: `filter_by_size`, `filter_by_position`, `filter_overlapping`,
  `remove_duplicates` and `update_zones` all read geometry a classifier never produced, and
  `from_arrays` requires `boxes`, which would force a whole-image rectangle that reads to every
  downstream consumer as a localisation the model never performed.
  `Classification` carries `class_id`, `class_name`, `confidence` and `metadata`, and no geometry
  of any kind. `Classifications` implements the same container protocols as `Detections` and adds
  the two operations the type actually needs: `top1`/`top_k(n)` for ranking, and
  `filter_by_confidence(t)` for thresholding. `top1` is defined as the highest-scoring row rather
  than the first, so row order is never load-bearing.
  Confidence rounds through `round_to_decimal` in `pixelflow.validators` — the same policy
  `Detection` uses, imported rather than copied. A test pins the two together directly, because a
  private copy of that policy drifting out of step is exactly the failure this shares it to avoid.
  Unlike `Detection.confidence`, the value is not treated as `[0, 1]`: CLIP cosine similarity is
  legitimately negative and raw logits are unbounded.
- **`from_scores(scores, class_ids=None, labels=None)`.** The framework-free entry point, and the
  one every classifier can reach — a CLIP zero-shot run is a matrix multiply and a list of
  prompts, a vendored ResNet is a forward pass and a tensor, and neither has a container to name a
  converter after. `class_ids` defaults to each score's own position, which is what a full score
  vector means: `scores[i]` is the score for class `i`. Pass them explicitly for a partial vector,
  such as a top-5 slice the caller already extracted.
  Scores pass through untouched. Nothing normalises, re-softmaxes, or assumes they sum to 1,
  because both conventions are real and the arrays look identical — an ImageNet head emits a
  softmax over a fixed class list, CLIP zero-shot emits an independent similarity per prompt. Only
  the caller knows which they have, so only the caller may transform it.
- **`from_ultralytics_classification(results, labels=None, top_k=None)`.** The counterpart to
  `from_ultralytics` for `-cls` checkpoints. Every class the model scored is returned by default —
  ~1000 rows for an ImageNet head — with `top_k` as the escape hatch on per-frame paths. Passing
  more than one image's results raises rather than silently reporting only the first; the
  one-element list `model.predict()` returns for a single image is the normal case and is
  unwrapped.
- **`pf.annotate.classification(image, classifications, top_k=1, position='top_left')`.** A
  classification describes the whole image and has nowhere to anchor the way a box label does, so
  it draws as a stacked panel in a corner, each row in its own class colour. A row with no
  `class_name` falls back to its `class_id`, which is meaningful even when no vocabulary was
  supplied.
- **`pixelflow.arrays.to_numpy`.** Torch-tensor and list flattening, shared by both converter
  packages. It began as a private copy in each, on the reasoning that detaching a tensor is
  plumbing rather than policy and duplicating six lines was cheaper than coupling them. The two
  copies disagreed about `None` within two days, which is the same failure the shared rounding
  policy exists to prevent, so there is now one definition.
- **`pixelflow.labels.get_label_info`.** Class-name resolution, moved out of
  `detections/converters.py` so both result types share one rule. The three label formats a caller
  may supply — `List[str]`, `Dict[int, str]`, `List[dict]` — are the same either way, and so is the
  behaviour when a name cannot be found: the id is carried and `class_name` stays None. A name is
  never invented.

- `from_arrays` takes `texts=` and `segments=`, and `class_ids=` is now optional. Deployment
  code extracted from a research repository returns arrays rather than a framework container,
  which is what `from_arrays` exists for — but until now it could carry neither a read string
  nor a polygon, so a vendored OCR model had to build `Detections` by hand or borrow
  `from_easyocr`, a converter named after a container it does not use. `texts` fills `text`
  per detection (an empty read is kept as `""`; only None leaves the field unset), and
  `segments` fills one polygon per detection, so a text quadrilateral or an oriented box
  survives instead of being flattened into `bbox`. `class_ids` defaults to None for the models
  that locate without naming — OCR reads content, SAM segments what it was pointed at — which
  no existing caller notices, since every one of them passes it.
- `Detection.text` — the free-form string an instance carries: what an OCR engine read inside
  the box, or a region caption. It is a field rather than a `metadata` key because untyped
  metadata means every annotator, filter and consumer re-invents the key and none can rely on
  it. It is separate from `class_name` because the two answer different questions: `class_name`
  is which class out of a vocabulary the model was trained on, `text` is content the model
  produced that belongs to no vocabulary. Putting a read string in `class_name` — as
  supervision's `from_easyocr` does — makes that field mean two things, and a detection can
  legitimately have both.
- `from_easyocr(reader.readtext(...))`. The quadrilateral EasyOCR read is kept in `segments`,
  its axis-aligned hull in `bbox`, the string in `text`, and `class_id`/`class_name` stay None.
  Keeping the quad matters because real-world text is rotated: EasyOCR emits a genuine
  quadrilateral for any line off the horizontal, and collapsing it to `bbox` throws the
  orientation away. Since it lives in `segments`, transforms move all four corners and the
  polygon annotator draws it with no further work.
  Handles the shapes `readtext` actually returns: the default `(quad, text, confidence)` tuples,
  the 2-element items from `paragraph=True` (which carries no confidence, so `confidence` is
  None rather than a fabricated 0), `output_format='dict'`, and the lists the Arabic path
  produces. `detail=0` and `output_format='json'` return strings with no geometry and raise.

### Fixed
- **Breaking.** `from_florence2` no longer puts free-form strings in `class_name`.
  `<DENSE_REGION_CAPTION>` descriptions, `<CAPTION_TO_PHRASE_GROUNDING>` and
  `<REFERRING_EXPRESSION_SEGMENTATION>` phrases, and `<OCR_WITH_REGION>` reads now populate
  `text`, with `class_id` and `class_name` left None — the model picked nothing out of a
  vocabulary, so there is no class to report. `<OD>`, `<REGION_PROPOSAL>` and
  `<OPEN_VOCABULARY_DETECTION>` genuinely name a class and are unchanged, sequential
  `class_id`s included.
  The output shapes cannot tell these apart — `<OD>` and `<DENSE_REGION_CAPTION>` both return
  `{"bboxes", "labels"}` — so the routing keys off `task_prompt`, which the converter already
  required. Unrecognised tasks now default to `text`: Florence-2's region tasks emit prose by
  default, and a category name sitting in `text` is inert, where prose in `class_name` minted
  a `class_id` per unique caption and leaked into the crossings class-name map.
  Callers reading `det.class_name` from a captioning task must read `det.text` instead.
- `from_florence2` supports `<OCR_WITH_REGION>`, which previously raised. Its quadrilaterals
  are kept in `segments` with the hull in `bbox`, matching `from_easyocr`.
- `from_florence2` rejects `<REGION_TO_CATEGORY>`, `<REGION_TO_DESCRIPTION>` and
  `<REGION_TO_OCR>` with the same "text only" error as the other pure-text tasks, rather than
  the less obvious "unsupported data format".
- `label()` no longer draws the literal string `"None: 0.87"` for a detection with no
  `class_name`. It had been formatting None into the label, which anything from `from_sam` or a
  hand-built box hit. Such detections are now labelled with their confidence alone, so no
  information is lost.

### Changed
- **Breaking.** Converters and result types are top-level: `pf.from_ultralytics(...)` rather than
  `pf.detections.from_ultralytics(...)`, and `pf.Detections` rather than `pf.detections.Detections`.
  The middle segment carried no information at the call site — of course a YOLO detector produces
  detections — and it stuttered against the type it contained. The `from_` prefix stays leading so
  the whole family groups under `pf.from_<tab>`.
  Detection is the unmarked case because it genuinely is the majority: segmentation, pose, OBB,
  SAM, RF-DETR, Florence-2, EasyOCR, Detectron2 and supervision all produce `Detections`.
  Classification is the one real fork, so it is the one name that takes a suffix. `from_scores` is
  named for what it takes rather than suffixed, because it and `from_arrays` share no input shape
  at all — one requires boxes, the other has no geometry by definition.
- **Breaking.** `from_ultralytics` raises on a classification `Result` instead of returning one
  boxless `Detection` with the remaining predictions buried in `metadata['top5_*']`. That shape
  failed quietly in the place it mattered most: `label()` skips a detection with no `bbox`, so
  annotating a classification returned an unchanged image with no error. `len(result) == 1` also
  misreported a thousand hypotheses as one object. The error names
  `pf.from_ultralytics_classification`.
- Filters are no longer exported as free functions from `pixelflow.detections`. Every one of them
  is attached to `Detections` as a method, and two ways to call the same thing is one too many.
- `Detection.confidence` is documented as rounding to the shared `CONFIDENCE_DECIMALS` precision.
  It had said "4 decimal places" while the constant was 3 — a docstring disagreeing with the
  policy is how a private copy of that policy starts.
- Docstring examples across the library referenced `pf.results.from_ultralytics`, a namespace that
  had not existed for some time. They now use the flat names.
- `label()` auto-generated labels use `text` when the detection has one, falling back to
  `class_name`. `{text}` is available as a template placeholder.

## [0.2.0] - 2026-08-18

### Changed
- **Breaking.** `KeyPoint` is now `KeyPoint(x, y, id, name=None, confidence=None)`, matching how
  `Detection` carries its class as `class_id` plus `class_name` — an index that is always
  correct, and a name that may be absent. The field is `id` rather than `keypoint_id` because
  a KeyPoint has no other id to disambiguate it from. `id` is the landmark's index in the model's keypoint
  vocabulary, always present and always correct; `name` is metadata and is `None` when nothing
  supplied it.
- **Breaking.** `KeyPoint.visibility` is removed. It was `score > 0` (or `> 0.5` in
  `from_ultralytics`) — a threshold applied on the caller's behalf that collapsed 0.01 and 0.99
  to the same `True` and discarded the score. The model's score is now carried through as
  `confidence`, and `keypoint()` / `keypoint_skeleton()` take `min_confidence` so the threshold
  is chosen where the rendering decision is actually made.
- `KeyPoint.to_dict()` now emits `id`, `name` and `confidence` in place of `visibility`.

### Removed
- **Breaking.** `COCO_LABELS` and the `pixelflow.classes` module. A detection container has no
  business knowing one dataset's vocabulary: which id space a model emits is a property of the
  model, and what id 73 is called is a property of the weights. Bundling COCO's names is what
  made the mislabelling above possible — the constant was there, so it got used as a fallback.
  Callers pass their model's own class names.

### Fixed
- Keypoint names are no longer guessed. `from_arrays`, `from_detectron2`, `from_mayaku`,
  `from_ultralytics` and `from_datamarkin` all fell back to COCO's 17 human-pose names whenever
  the caller supplied no labels, so a 21-point hand model reported `nose`, `left_eye`,
  `left_shoulder`, then `keypoint_17` onward. Wrong, and authoritative-looking enough that
  nobody would check it. The `_COCO_KEYPOINT_NAMES` fallback is deleted rather than guarded, so
  it cannot come back.
- `from_datamarkin` no longer turns a missing keypoint name into `""`.

### Added
- `from_arrays(boxes, scores, class_ids, masks, keypoints, labels)` — the framework-free
  converter. Every other converter is named after some framework's output container; deployment
  code extracted from a research repository has no such container, because removing it is the
  point. Accepts numpy or torch.

## [0.1.2] - 2024-12-22

### Added
- Pose estimation support in `from_ultralytics` converter - now extracts all 17 COCO keypoints with visibility detection
- Classification model support in `from_ultralytics` converter - returns top-1 prediction with top-5 in metadata
- `COCO_KEYPOINT_NAMES` constant for standard pose keypoint labels

### Fixed
- `from_ultralytics` now correctly extracts keypoints from YOLO pose models (previously always returned `None`)
- `from_ultralytics` now handles classification models that have `probs` instead of `boxes` (previously returned empty results)

## [0.1.1] - 2024-09-22

### Added
- Enhanced package configuration with comprehensive metadata
- Improved README with detailed usage examples and documentation
- Added build system configuration in pyproject.toml
- Comprehensive .gitignore for Python projects
- Keywords and classifiers for better PyPI discoverability
- Project URLs for homepage, repository, issues, and documentation

### Changed
- Updated project description to be more comprehensive
- Enhanced pyproject.toml with modern Python packaging standards
- Improved README structure with quick start guide and examples
- Better organized documentation links and contributing guidelines

### Fixed
- Version consistency across all package files
- Build artifacts cleanup and proper .gitignore configuration
- Package metadata completeness for PyPI publishing

## [0.1.0] - 2024-09-22

### Added
- Initial release of PixelFlow computer vision library
- Core detection and results data structures (`Prediction`, `Results`, `KeyPoint`)
- Framework adapters for Detectron2, Ultralytics, and Datamarkin API
- Low-level drawing primitives using OpenCV (`draw.py`)
- High-level annotation functions (`annotate.py`)
- Video processing with lazy frame loading (`video.py`)
- Zone-based filtering system (`zones.py`)
- Data validation and polygon utilities (`validators.py`)
- Color management system (`colors.py`)
- Object tracking capabilities (`tracker/`)
- Python 3.9+ compatibility
- MIT license

### Features
- Flexible annotation tools (box, mask, keypoint, heatmap, blur, pixelate, motion trails)
- Efficient video processing with memory optimization
- Multi-framework support (Detectron2, YOLO, Ultralytics)
- High-performance OpenCV-based rendering
- Modular architecture with focused, single-purpose modules
- Zone-based spatial filtering for targeted analysis