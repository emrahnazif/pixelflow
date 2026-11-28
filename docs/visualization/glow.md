# Glow

<!--
summary: Draw a fast quarter-resolution additive neon glow around masks, polygons or boxes with pf.annotate.glow.
label: Glow
keywords: pixelflow, glow, neon, bloom, outline, annotate glow
-->

`pf.annotate.glow` draws an additive outer neon glow around each detected object, with an
optional bright core stroke on top.

```python
import pixelflow as pf
from mayaku import from_pretrained

predictor = from_pretrained("mayaku-n-seg")
result = predictor("street.jpg")
detections = pf.from_mayaku(result, labels=predictor.class_names)
detections = detections.filter_by_confidence(0.5)
detections.masks_to_segments()

image = pf.read_image("street.jpg")
image = pf.annotate.glow(image, detections, radius=20, intensity=1.0)
pf.save_image("street-glow.jpg", image)
```

With `shape="auto"` (the default), each detection glows around its `segments` outline if
present, otherwise its `masks`, otherwise its `bbox`. Pass `shape="box"`, `"polygon"` or
`"mask"` to force one geometry across every detection.

Bloom is computed on a quarter-resolution canvas (tight inner halo plus wide outer halo) and
additively blended strictly inside the active non-zero bounding box, avoiding overlap seams
and keeping full-frame video rendering fast on CPU.

Set `merge=True` (or a pixel distance such as `merge=28`) to fuse nearby detections of the
same class into a single continuous metaball outline with smooth color bridging as their
glows approach; detections of different classes always stay distinct.

## Parameters

| Parameter | Default | |
|-----------|---------|---|
| `image` | | RGB image, drawn on in place |
| `detections` | | the `Detections` to outline |
| `shape` | `"auto"` | `"auto"`, `"box"`, `"polygon"` or `"mask"` |
| `radius` | `18` | bloom spread in pixels (`0` disables blur) |
| `intensity` | `0.9` | additive bloom strength |
| `thickness` | from the image size | core stroke width in pixels |
| `core` | `True` | draw a crisp colored stroke and bright inner filament over the bloom |
| `merge` | `False` | `True` (uses `radius`) or pixel distance to merge nearby same-class glows |
| `colors` | `None` | custom list of RGB colors |
| `palette` | `"default"` | `"default"`, `"vibrant"` or `"pastel"` (ignored if `colors` is set) |
| `color_by` | `"class"` | `"class"`, `"track"` or `"instance"` |
