# Heatmap

<!--
summary: Draw a spatial density heatmap from one frame, a rolling history or a long-running pf.Heatmap accumulator with pf.annotate.heatmap.
label: Heatmap
keywords: pixelflow, heatmap, density map, crowd heatmap, traffic heatmap, annotate heatmap, pf.Heatmap
-->

`pf.annotate.heatmap` overlays a color-mapped density heatmap onto an image in place. Cold
areas below `threshold` stay completely transparent so the background video stays untinted.

## Single image or short rolling history

Pass a single `Detections` for one-frame density, or a [Buffer](/docs/utilities/buffer.md) /
`collections.deque` of recent frames for a stateless rolling heatmap:

```python
from collections import deque
import pixelflow as pf
from mayaku import from_pretrained

predictor = from_pretrained("mayaku-n-det")
history = deque(maxlen=120)

with pf.VideoReader("street.mp4") as video, pf.VideoWriter("heat.mp4", like=video) as writer:
    for frame in video:
        detections = pf.from_mayaku(predictor(frame[:, :, ::-1]), labels=predictor.class_names)
        history.append(detections)
        pf.annotate.heatmap(frame, history, decay=0.985, colormap="turbo")
        writer.write(frame)
```

## Long-running (30-minute to multi-hour) streams

For multi-minute or multi-hour streams, pass a fixed-memory `pf.Heatmap` via `accumulator=`.
It keeps a constant quarter-resolution `float32` grid (~230 KB at 720p) with zero blur drift
over hours, and supports human-readable `half_life` in seconds (or `decay=1.0` for all-time
accumulation):

```python
heat = pf.Heatmap(half_life=1800, fps=30)  # 30-minute rolling half-life

with pf.VideoReader("street.mp4") as video, pf.VideoWriter("heat.mp4", like=video) as writer:
    for frame in video:
        detections = pf.from_mayaku(predictor(frame[:, :, ::-1]), labels=predictor.class_names)
        pf.annotate.heatmap(frame, detections, accumulator=heat, colormap="inferno")
        writer.write(frame)
```

To accumulate headless over hours and draw once onto a reference background photo, call
`heat.update(detections, frame)` in the loop and finish with
`pf.annotate.heatmap(reference_image, heat)`.

## Parameters

### `pf.annotate.heatmap`

| Parameter | Default | |
|-----------|---------|---|
| `image` | | RGB image, drawn on in place |
| `detections` | | `Detections`, `pf.Buffer`, sequence of `Detections`, or a `pf.Heatmap` |
| `position` | `"bottom_center"` | box anchor point (`"center"`, `"bottom_center"`, …) |
| `radius` | `32` | Gaussian spread in full-resolution pixels |
| `decay` | `0.98` | per-frame falloff across a `history` sequence (`1.0` = equal weight) |
| `colormap` | `"turbo"` | `"turbo"`, `"inferno"`, `"magma"`, `"plasma"`, `"viridis"`, `"hot"`, `"jet"`, or a sequence of RGB stops |
| `opacity` | `0.65` | peak opacity at hottest spots in `[0.0, 1.0]` |
| `threshold` | `0.05` | normalized heat below this stays transparent |
| `gamma` | `0.7` | dynamic-range exponent (`< 1` lifts warm secondary regions) |
| `vmax` | `None` | optional fixed normalization ceiling (`None` auto-scales to current peak) |
| `max_length` | `None` | cap how many recent frames of `detections` history to use |
| `accumulator` | `None` | optional `pf.Heatmap` to update and render in one call |

### `pf.Heatmap`

| Parameter | Default | |
|-----------|---------|---|
| `size` | `None` | optional `(width, height)` (auto-discovered from first frame if omitted) |
| `position` | `"bottom_center"` | box anchor point |
| `decay` | `1.0` | per-frame retention multiplier (`1.0` = cumulative all-time heat) |
| `half_life` | `None` | rolling half-life in seconds (mutually exclusive with non-default `decay`) |
| `fps` | `30.0` | frame rate used to convert `half_life` into per-frame decay |
| `scale` | auto (`0.25`) | internal grid scale in `(0.0, 1.0]` |
