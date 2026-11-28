# Trail

<!--
summary: Draw fading, tapering motion trails for tracked objects from a Buffer or recent Detections with pf.annotate.trail.
label: Trail
keywords: pixelflow, trail, motion trail, trajectory, tracking path, annotate trail
-->

`pf.annotate.trail` draws smooth, fading, tapering trajectories behind tracked objects.
It is stateless: pass a [Buffer](/docs/utilities/buffer.md) or a `collections.deque` of recent
tracked `Detections` frames (oldest to newest).

```python
from collections import deque
import pixelflow as pf
from mayaku import from_pretrained

predictor = from_pretrained("mayaku-n-det")
tracker = pf.tracker.ByteTrack(frame_rate=30.0)
history = deque(maxlen=30)

with pf.VideoReader("street.mp4") as video, pf.VideoWriter("trails.mp4", like=video) as writer:
    for frame in video:
        detections = pf.from_mayaku(predictor(frame[:, :, ::-1]), labels=predictor.class_names)
        detections = tracker.update(detections)
        history.append(detections)
        pf.annotate.trail(frame, history, glow=10)
        pf.annotate.box(frame, detections, color_by="track")
        writer.write(frame)
```

Detections without a `tracker_id` are skipped. With `active_only=True` (the default), trails
disappear as soon as a track leaves the latest frame; set `active_only=False` to keep fading
tails for recently exited tracks.

## Parameters

| Parameter | Default | |
|-----------|---------|---|
| `image` | | RGB image, drawn on in place |
| `history` | | a `pf.Buffer` or oldest-to-newest sequence of `Detections` |
| `position` | `"bottom_center"` | box anchor point (`"center"`, `"bottom_center"`, `"top_left"`, …) |
| `thickness` | from the image size | maximum trail width at the head in pixels |
| `taper` | `True` | narrow the trail toward its older tail |
| `fade` | `True` | fade opacity toward the older tail |
| `opacity` | `0.9` | maximum opacity at the trail head in `[0.0, 1.0]` |
| `glow` | `0` | optional outer bloom radius in pixels (`0` disables glow) |
| `glow_intensity` | `0.85` | additive glow strength when `glow > 0` |
| `smooth` | `True` | lightly smooth points to remove frame-to-frame box jitter |
| `active_only` | `True` | draw only tracks present in the newest frame |
| `max_length` | `None` | cap how many recent frames of `history` to use |
| `colors` | `None` | custom list of RGB colors |
| `palette` | `"default"` | `"default"`, `"vibrant"` or `"pastel"` (ignored if `colors` is set) |
| `color_by` | `"track"` | `"class"`, `"track"` or `"instance"` |
