# Contour Rings

<!--
summary: Draw padded concentric rotating dashed contour rings around masks, polygons or boxes with pf.annotate.contour_rings.
label: Contour Rings
keywords: pixelflow, contour rings, dashed outline, animated rings, mask rings, orbit, annotate contour_rings
-->

`pf.annotate.contour_rings` draws one or more padded concentric dashed rings around each
detected object. Rings stay stateless on both single images and video: phase advances
automatically from each detection's `total_time` (set by [TimeTracker](/docs/tracking/time-in-view.md)),
or from an explicit `t` in seconds.

```python
import pixelflow as pf
from mayaku import from_pretrained

predictor = from_pretrained("mayaku-n-seg")
tracker = pf.tracker.ByteTrack(frame_rate=30.0)
timer = pf.TimeTracker(fps=30.0)

with pf.VideoReader("street.mp4") as video, pf.VideoWriter("rings.mp4", like=video) as writer:
    for frame in video:
        detections = pf.from_mayaku(predictor(frame[:, :, ::-1]), labels=predictor.class_names)
        detections.masks_to_segments()
        detections = tracker.update(detections)
        timer.update(detections)
        pf.annotate.contour_rings(frame, detections, rings=5, padding=8, merge=True, glow=12)
        writer.write(frame)
```

Pass an integer `rings` (for example `rings=5`) for auto-staggered counter-rotating rings
where inner rings spin faster and outer rings soften in width and opacity. For full control,
pass a list of ring dicts:

```python
custom = [
    {"offset": 7,  "dashes": 5, "duty": 0.62, "speed": +0.55, "thickness": 3, "opacity": 1.0},
    {"offset": 14, "dashes": 5, "duty": 0.50, "speed": -0.35, "thickness": 2, "opacity": 0.8},
    {"offset": 21, "dashes": 6, "duty": 0.40, "speed": +0.20, "thickness": 2, "opacity": 0.6},
]
pf.annotate.contour_rings(frame, detections, rings=custom, merge=True, reveal=0.4)
```

With `merge=True`, touching rings of the same class cascade-merge into shared outer contours
at each ring's offset (so outer rings fuse first as two people approach, while different
classes stay separate). Pass a pixel distance like `merge=20` to bridge nearby gaps too.

## Parameters

| Parameter | Default | |
|-----------|---------|---|
| `image` | | RGB image, drawn on in place |
| `detections` | | the `Detections` to surround |
| `rings` | `3` | integer ring count or list of dicts (`offset`, `dashes`, `duty`, `speed`, `phase`, `thickness`, `opacity`, `color`) |
| `padding` | `8` | innermost ring distance outside the contour in pixels |
| `spacing` | `6` | pixels between consecutive rings when `rings` is an `int` |
| `dashes` | `6` | base dash count per ring (`0` draws a solid ring) |
| `duty` | `0.55` | drawn fraction of each dash period in `(0.0, 1.0]` |
| `speed` | `0.25` | base rotation speed in turns per second (`+` clockwise, `-` counter-clockwise) |
| `t` | `None` | explicit animation time in seconds (`None` uses `det.total_time`, else `0.0`) |
| `thickness` | from the image size | base stroke width in pixels |
| `shape` | `"auto"` | `"auto"`, `"box"`, `"polygon"` or `"mask"` |
| `simplify` | `2.0` | Douglas-Peucker polygon simplification tolerance in pixels before offsetting |
| `reveal` | `0.0` | ease-out expansion duration in seconds when a tracked object enters |
| `merge` | `False` | `True` (union touching same-class rings) or pixel bridge distance |
| `glow` | `0` | optional outer bloom radius in pixels (`0` disables glow) |
| `glow_intensity` | `0.8` | additive bloom strength when `glow > 0` |
| `colors` | `None` | custom list of RGB colors |
| `palette` | `"default"` | `"default"`, `"vibrant"` or `"pastel"` (ignored if `colors` is set) |
| `color_by` | `"class"` | `"class"`, `"track"` or `"instance"` |
