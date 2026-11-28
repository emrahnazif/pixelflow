"""Media I/O and display; sole RGB↔BGR codec boundary in PixelFlow (all public arrays are RGB uint8 HxWx3)."""

import io
import math
import warnings
from pathlib import Path
from typing import Union, Optional, Iterator
import cv2
import numpy as np
from PIL import Image

from .transforms.image import resize


class DisplayExit(Exception):
    """Raised when the quit key is pressed during display."""
    pass


__all__ = [
    "DisplayExit",
    "VideoReader",
    "CameraStream",
    "VideoWriter",
    "read_image",
    "read_video",
    "encode_image",
    "display_video",
    "display_image",
    "save_image",
    "close_display",
    "to_pil",
    "from_pil",
]


class _Unset:
    def __repr__(self):
        return "<unset>"


_UNSET = _Unset()

# `width=` used to resize on the way through every reader, writer and image load. It
# is gone: it made the reader's own `.width` describe something other than the file,
# put the original frames out of reach, and existed only because `pf.transform` had
# no `resize`. It now does. The parameter survives as a sentinel purely so the error
# names the replacement -- a bare TypeError says what broke but not what to write.
_WIDTH_REMOVED = (
    "{cls} no longer resizes. Reading and resizing are two jobs, and combining them "
    "made .width describe something other than the source. Compose instead:\n\n"
    "    frame = pf.transform.resize(frame, width=640)\n"
)


def _reject_width(width, cls: str) -> None:
    if width is not _UNSET:
        raise TypeError(_WIDTH_REMOVED.format(cls=cls))


def _resolve_path(source: str) -> Path:
    path = Path(source)
    if path.is_dir():
        raise IsADirectoryError(f"Expected a file, got a directory: {path}")
    if not path.exists():
        raise FileNotFoundError(
            f"No such file: {source!r} (resolved to {path.resolve()})"
        )
    return path


# Only these can carry an alpha channel; JPEG cannot, so the header probe in
# read_image is skipped for it -- which is most of any real dataset.
_ALPHA_CAPABLE = frozenset({".png", ".gif", ".webp", ".tif", ".tiff", ".jp2"})

# Formats that keep an RGBA image's alpha when written. OpenCV writes a 4-channel array
# to JPEG or BMP too, dropping the alpha without a word, so RGBA goes only to these.
_ALPHA_WRITABLE = frozenset({".png", ".webp", ".tif", ".tiff"})


def _require_rgb(image, what: str = "frame", alpha: bool = False) -> None:
    if alpha:
        expected, channels = "an RGB uint8 HxWx3 or RGBA HxWx4", (3, 4)
    else:
        expected, channels = "an RGB uint8 HxWx3", (3,)
    if not isinstance(image, np.ndarray):
        raise ValueError(f"expected {expected} {what}, got {type(image).__name__}")
    if image.ndim != 3 or image.shape[2] not in channels or image.dtype != np.uint8:
        raise ValueError(
            f"expected {expected} {what}, got shape {image.shape} dtype {image.dtype}"
        )


def _has_alpha(image: Image.Image) -> bool:
    return image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )


def _warn_alpha_dropped(label: str = "", stacklevel: int = 3) -> None:
    warnings.warn(
        f"{label}alpha channel dropped. PixelFlow images are RGB uint8 HxWx3; "
        f"transparent areas keep the colour stored beneath them.",
        stacklevel=stacklevel,
    )


def _warn_if_alpha_dropped(handle, label: str = "") -> None:
    try:
        with Image.open(handle) as probe:
            had_alpha = _has_alpha(probe)
    except Exception:
        return
    if had_alpha:
        _warn_alpha_dropped(label, stacklevel=4)


# Frames are always more than half a millisecond apart, so a decoded time within this of a
# known frame time is that frame.
_FRAME_TIME_SLACK_MS = 0.5


def _valid_fps(value) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return value


class _FrameSource:
    # Declared here, not only in each subclass's __init__, so that the surface a
    # source must provide is visible in one place and a partial subclass answers
    # None rather than raising from inside a property.
    _cap: Optional[cv2.VideoCapture] = None
    _stride: int = 1
    _width: Optional[int] = None
    _height: Optional[int] = None
    _source_fps: Optional[float] = None
    _source_frames: Optional[int] = None
    _pending: Optional[np.ndarray] = None
    is_live: bool = False

    # -- facts ---------------------------------------------------------------

    @property
    def width(self) -> Optional[int]:
        return self._width

    @property
    def height(self) -> Optional[int]:
        return self._height

    @property
    def fps(self) -> Optional[float]:
        """Yielded frame rate (already divided by `stride`), or `None` if unknown."""
        if self._source_fps is None:
            return None
        return self._source_fps / self._stride

    @property
    def frames(self) -> Optional[int]:
        """Estimated number of frames this source will yield (divided by `stride`), or `None`."""
        if self._source_frames is None:
            return None
        return math.ceil(self._source_frames / self._stride)

    @property
    def duration(self) -> Optional[float]:
        """Source length in seconds (unaffected by `stride`), or `None` if unknown."""
        if self._source_fps is None or self._source_frames is None:
            return None
        return self._source_frames / self._source_fps

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    # -- reading -------------------------------------------------------------

    def _retrieve_rgb(self) -> Optional[np.ndarray]:
        ok, frame = self._cap.retrieve()
        if not ok:
            return None
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _hand_out(self, frame: np.ndarray) -> np.ndarray:
        self._height, self._width = frame.shape[:2]
        return frame

    def read(self) -> Optional[np.ndarray]:
        """Read a single RGB frame, ignoring `stride`, or return `None` at end-of-source."""
        if self._pending is not None:
            frame, self._pending = self._pending, None
            return frame
        if self._cap is None or not self._grab():
            return None
        frame = self._retrieve_rgb()
        return None if frame is None else self._hand_out(frame)

    def _grab(self) -> bool:
        return self._cap.grab()

    def _keeper(self):
        return lambda index: index % self._stride == 0

    def __iter__(self) -> Iterator[np.ndarray]:
        """Yield RGB frames from the current position until end-of-source without rewinding."""
        index = 0
        keep = self._keeper()

        # A source that decoded a frame in order to learn its own size hands that
        # frame out here rather than discarding it. Dropping it would silently skip
        # a frame, and for a single-shot capture it is the only one there is.
        if self._pending is not None:
            frame, self._pending = self._pending, None
            yield self._hand_out(frame)
            index = 1

        while self._cap is not None:
            if not self._grab():
                break
            if keep(index):
                frame = self._retrieve_rgb()
                if frame is None:
                    break
                yield self._hand_out(frame)
            index += 1

    # -- removed surface, kept only to explain itself -------------------------

    def __len__(self):
        raise TypeError(
            f"{type(self).__name__} has no len(): the frame count is an estimate, "
            f"not a length. Use .frames for a progress total, and iterate to count."
        )

    def __getattr__(self, name):
        if name == "frame_count":
            raise AttributeError(
                f"{type(self).__name__}.frame_count is now .frames, named as the "
                f"estimate it always was. It is divided by the stride."
            )
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    # -- cleanup -------------------------------------------------------------

    def close(self) -> None:
        """Release the underlying capture."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class VideoReader(_FrameSource):
    """Iterate over a video file as RGB uint8 frames, optionally strided (`stride`) or time-sampled (`rate` fps).

    After each yielded frame, `frame_number` (0-based in the file) and `frame_time` (ms) identify it.
    """

    def __init__(self, source: str, *, stride: int = 1, start: int = 0,
                 rate: Optional[float] = None, width=_UNSET):
        _reject_width(width, "VideoReader")
        if stride < 1:
            raise ValueError(f"stride must be at least 1, got {stride}")
        self._rate = None if rate is None else _valid_fps(rate)
        if rate is not None and self._rate is None:
            raise ValueError(f"rate must be a positive number of frames a second, got {rate!r}")
        if rate is not None and stride != 1:
            raise ValueError("give stride or rate, not both: each says which frames to read")

        path = _resolve_path(source)
        self._source = str(path)
        self._stride = stride

        self._cap = cv2.VideoCapture(self._source)
        if not self._cap.isOpened():
            raise ValueError(
                f"Could not open video file: {source} exists but is not a video "
                f"OpenCV can decode."
            )

        # Container metadata, read once. Nothing here is ever consulted per frame.
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._source_fps = _valid_fps(self._cap.get(cv2.CAP_PROP_FPS))
        count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._source_frames = count if count > 0 else None
        fourcc = int(self._cap.get(cv2.CAP_PROP_FOURCC))
        self._codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])

        # Frame times learned by read_frame, in ms; they grow only as far as it is asked.
        self._times: list[float] = []
        # The number of the next frame a grab decodes, and the time of the last one: see _grab.
        self._next = 0
        self._grabbed_time: Optional[float] = None
        self._frame_number: Optional[int] = None
        self._frame_time: Optional[float] = None

        if start:
            self.seek(start)

    @property
    def fps(self) -> Optional[float]:
        """Yielded frame rate (divided by `stride`, or capped `rate`), or `None` if unknown."""
        if self._rate is None:
            return super().fps
        return self._rate if self._source_fps is None else min(self._rate, self._source_fps)

    @property
    def frames(self) -> Optional[int]:
        if self._rate is None or self.duration is None:
            return super().frames
        return min(self._source_frames, math.ceil(self.duration * self._rate))

    @property
    def frame_number(self) -> Optional[int]:
        """0-based index in the file of the last returned frame, or `None` before the first."""
        return self._frame_number

    @property
    def frame_time(self) -> Optional[float]:
        """Timestamp in milliseconds of the last returned frame, or `None` before the first."""
        return self._frame_time

    @property
    def codec(self) -> str:
        return self._codec

    def seek(self, frame_number: int) -> None:
        """Seek to `frame_number` (approximate on VFR videos; use `read_frame` for exact lookup)."""
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        self._next = frame_number

    def _grab(self) -> bool:
        if not self._cap.grab():
            return False
        self._next += 1
        self._grabbed_time = self._cap.get(cv2.CAP_PROP_POS_MSEC)
        return True

    def _hand_out(self, frame: np.ndarray) -> np.ndarray:
        self._frame_number, self._frame_time = self._next - 1, self._grabbed_time
        return super()._hand_out(frame)

    def _keeper(self):
        if self._rate is None:
            return super()._keeper()
        first, last = None, -1

        def keep(index: int) -> bool:
            nonlocal first, last
            time = self._grabbed_time
            if first is None:
                first = time
            # The slack keeps a frame exactly on a boundary in the stretch it starts.
            stretch = int((time - first + _FRAME_TIME_SLACK_MS) * self._rate / 1000)
            if stretch <= last:
                return False
            last = stretch
            return True

        return keep

    def timestamps(self) -> list[float]:
        """Return every frame's timestamp in milliseconds without moving this reader's position."""
        capture = cv2.VideoCapture(self._source)
        try:
            times = []
            while capture.grab():
                times.append(capture.get(cv2.CAP_PROP_POS_MSEC))
        finally:
            capture.release()
        self._times = times
        return list(times)

    def read_frame(self, number: int) -> np.ndarray:
        """Return exact 0-based frame `number` as RGB (accurate on VFR videos); raises `IndexError` if missing."""
        times = self._times
        if number < 0:
            raise IndexError(f"no frame {number}: frames are counted from 0")
        if number < len(times):
            found = self._seek_to_frame(number)
        else:
            # Frame times not known this far yet: learn them on the way, on this capture.
            if times:
                found = self._seek_to_frame(len(times) - 1)
            else:
                self.seek(0)
                found = self._grab()
                if found:
                    times.append(self._grabbed_time)
            while found and len(times) <= number:
                found = self._grab()
                if found:
                    times.append(self._grabbed_time)
        if not found:
            raise IndexError(f"no frame {number}: the video has {len(times)} frames")
        frame = self._retrieve_rgb()
        if frame is None:
            raise IndexError(f"frame {number} can't be decoded")
        return self._hand_out(frame)

    def _seek_to_frame(self, number: int) -> bool:
        target = self._times[number]
        back = 1000.0  # ms: one second covers the gap between keyframes in most files
        while True:
            from_start = target - back <= 0
            if from_start:
                self.seek(0)
            else:
                self._cap.set(cv2.CAP_PROP_POS_MSEC, target - back)
            if not self._grab():
                return False
            if from_start or self._grabbed_time <= target + _FRAME_TIME_SLACK_MS:
                break
            back *= 2
        while self._grabbed_time < target - _FRAME_TIME_SLACK_MS:
            if not self._grab():
                return False
        self._next = number + 1  # positioned by time, so the count is set, not trusted
        return True

    def __repr__(self):
        rate = "unknown fps" if self.fps is None else f"{self.fps:.2f}fps"
        count = "unknown length" if self.frames is None else f"{self.frames} frames"
        if self._rate is not None:
            sampling = f", rate={self._rate:g}"
        else:
            sampling = "" if self._stride == 1 else f", stride={self._stride}"
        return (f"VideoReader({self._source!r}, {self.width}x{self.height}, "
                f"{rate}, {count}{sampling})")


class CameraStream(_FrameSource):
    """Live webcam (int index) or stream URL yielding RGB uint8 frames (`is_live=True`, `frames=None`)."""

    is_live = True

    def __init__(self, source: Union[int, str], *, stride: int = 1, width=_UNSET):
        _reject_width(width, "CameraStream")
        if stride < 1:
            raise ValueError(f"stride must be at least 1, got {stride}")

        self._source = source
        self._stride = stride

        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise ValueError(
                f"Could not open camera/stream: {source!r}. The device or URL is "
                f"wrong, or it is already in use."
            )

        # A device's reported FRAME_WIDTH/HEIGHT is frequently the driver's default
        # rather than what it will hand over, so the only trustworthy source of the
        # size is a frame. One is decoded here and dropped: a camera is warming up at
        # this point anyway, and it buys facts that are complete and correct before
        # the first frame reaches the caller.
        ok, probe = self._cap.read()
        if ok:
            # Held, not discarded: the base loop hands a pending frame out first, so
            # learning the size costs no frame. _hand_out records it as fact there.
            self._pending = cv2.cvtColor(probe, cv2.COLOR_BGR2RGB)
            self._height, self._width = self._pending.shape[:2]
        else:
            self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or None
            self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None

        self._source_fps = _valid_fps(self._cap.get(cv2.CAP_PROP_FPS))
        self._source_frames = None  # a stream has no length, so duration is None too

        # Deferred, and marked rather than forgotten: a live source that blocks when
        # the consumer falls behind accumulates latency until the device's own buffer
        # overflows, so the frames being processed are minutes old. The policy for
        # that -- and reconnecting after a drop -- belongs on this class, not in the
        # consumer. Neither is implemented; there is no live consumer to design
        # against yet, and iteration is the base class's until there is.

    def __repr__(self):
        rate = "unknown fps" if self.fps is None else f"{self.fps:.2f}fps"
        return f"CameraStream({self._source!r}, {self.width}x{self.height}, {rate})"


class VideoWriter:
    """Write RGB uint8 HxWx3 frames to a video file; requires exactly one of `fps` or `like`.

    Frame resolution is inferred from the first frame written; subsequent frames must match.
    """

    def __init__(self, output_path: str, fps=_UNSET, codec: str = "mp4v", *,
                 like=None, width=_UNSET):
        _reject_width(width, "VideoWriter")

        if like is not None:
            if fps is not _UNSET:
                raise ValueError(
                    "VideoWriter() takes exactly one of fps= or like=; "
                    "like= already supplies the frame rate"
                )
            source_fps = getattr(like, "fps", _UNSET)
            if source_fps is _UNSET:
                raise TypeError(
                    f"like= expects a source with an .fps attribute, "
                    f"got {type(like).__name__}"
                )
            if source_fps is None:
                raise ValueError(
                    f"{type(like).__name__} reports no frame rate, so there is "
                    f"nothing to copy -- this is normal for cameras and streams. "
                    f"Pass fps= explicitly to state the rate you want."
                )
            fps = source_fps
        elif fps is _UNSET:
            raise ValueError(
                "VideoWriter() requires a frame rate: pass fps=, or like=<source> "
                "to take it from a reader"
            )

        # A rate that is zero, negative, NaN or infinite produces a file that will
        # not play. Rejecting it here rather than at the first write means the run
        # that would have wasted an hour fails on the line that was wrong.
        rate = _valid_fps(fps)
        if rate is None:
            raise ValueError(
                f"fps must be a positive finite number, got {fps!r}"
            )

        if not isinstance(codec, str) or len(codec) != 4:
            raise ValueError(
                f"codec must be a four-character FourCC string, got {codec!r}. "
                f"Try 'mp4v' or 'avc1'."
            )

        self._output_path = output_path
        self._fps = rate
        self._codec = codec
        self._writer: Optional[cv2.VideoWriter] = None
        self._size: Optional[tuple] = None
        self._frames_written = 0

    # -- properties ----------------------------------------------------------

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frames_written(self) -> int:
        return self._frames_written

    @property
    def is_opened(self) -> bool:
        return self._writer is not None and self._writer.isOpened()

    # -- write ---------------------------------------------------------------

    def write(self, frame: np.ndarray) -> None:
        """Write one RGB uint8 HxWx3 frame; raises `ValueError` on wrong format or mismatched size."""
        _require_rgb(frame)
        height, width = frame.shape[:2]

        if self._writer is None:
            # Opened lazily because the only thing that knows the frame size is a
            # frame, and the loop above may have changed it.
            self._size = (width, height)
            fourcc = cv2.VideoWriter_fourcc(*self._codec)
            self._writer = cv2.VideoWriter(
                self._output_path, fourcc, self._fps, self._size
            )
            if not self._writer.isOpened():
                self._writer = None
                # Almost always the codec: a FourCC this OpenCV build cannot
                # encode. Named as a bad value so it joins the same except clause
                # as every other "what you passed will not work" in this module.
                raise ValueError(
                    f"Failed to open video writer for {self._output_path} "
                    f"(codec={self._codec!r}, fps={self._fps}, "
                    f"size={width}x{height}). The codec is most likely not "
                    f"available in this OpenCV build."
                )
        elif (width, height) != self._size:
            # cv2.VideoWriter drops a mismatched frame and reports nothing, so the
            # run ends with a short file and no error anywhere.
            raise ValueError(
                f"frame is {width}x{height} but {self._output_path!r} was opened at "
                f"{self._size[0]}x{self._size[1]}; every frame in a video file must "
                f"be the same size. Resize before writing, or open a second writer."
            )

        self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self._frames_written += 1

    # -- cleanup -------------------------------------------------------------

    def close(self) -> None:
        """Finalize and release the video file."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return (f"VideoWriter({self._output_path!r}, "
                f"fps={self._fps}, frames={self._frames_written})")


# ---------------------------------------------------------------------------
# Reading and writing single images
# ---------------------------------------------------------------------------

def read_video(source: str, *, stride: int = 1, start: int = 0,
               rate: Optional[float] = None, width=_UNSET) -> "VideoReader":
    """Open a video file and return a `VideoReader`."""
    _reject_width(width, "read_video")
    return VideoReader(source, stride=stride, start=start, rate=rate)


def read_image(source, width=_UNSET) -> np.ndarray:
    """Decode a path, encoded bytes buffer, or validated RGB array into an RGB uint8 HxWx3 array.

    Applies EXIF orientation; expands grayscale to 3 channels and drops alpha with a warning.
    """
    _reject_width(width, "read_image")

    # Already pixels. Nothing to decode, so the contract can only be checked, and
    # channel order is the one part of it that a check cannot reach.
    if isinstance(source, np.ndarray):
        _require_rgb(source, "image")
        return source

    # An encoded buffer: an upload, an S3 object, a blob. IMREAD_COLOR, not
    # IMREAD_UNCHANGED -- the latter silently ignores EXIF orientation, which would
    # hand back a sideways array for any phone photo and make this branch disagree
    # with the path branch about the very same file.
    if isinstance(source, (bytes, bytearray, memoryview)):
        buffer = np.frombuffer(source, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
        if image is None:
            raise ValueError(
                f"Could not decode image from {len(source)} bytes: the data is not "
                f"an image in a format OpenCV reads."
            )
        # No extension to gate on, so the probe always runs. It is a header parse,
        # measured at ~21us flat regardless of payload size.
        _warn_if_alpha_dropped(io.BytesIO(source))
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if not isinstance(source, (str, Path)):
        raise TypeError(
            f"read_image() takes a path, an encoded buffer, or an RGB array; "
            f"got {type(source).__name__}"
        )

    path = _resolve_path(source)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(
            f"Could not decode image: {source} exists but is not an image in a "
            f"format OpenCV reads."
        )
    # A path carries its format in its name, so JPEG -- most of any real dataset --
    # skips the probe entirely.
    if path.suffix.lower() in _ALPHA_CAPABLE:
        _warn_if_alpha_dropped(path, f"{source}: ")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _to_bgr(image, suffix: str) -> np.ndarray:
    _require_rgb(image, "image", alpha=True)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if suffix.lower() not in _ALPHA_WRITABLE:
        formats = ", ".join(sorted(_ALPHA_WRITABLE))
        raise ValueError(
            f"Cannot encode an RGBA image as {suffix!r}: the format has no transparency. "
            f"Use one of {formats}, or drop the alpha with image[:, :, :3]."
        )
    return cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)


def _imencode(bgr: np.ndarray, suffix: str) -> bytes:
    try:
        success, buffer = cv2.imencode(suffix, bgr)
    except cv2.error as error:
        raise ValueError(
            f"Cannot encode {suffix!r}: OpenCV does not support that format"
        ) from error
    if not success:
        raise ValueError(f"Failed to encode image as {suffix!r}")
    return buffer.tobytes()


def encode_image(image: np.ndarray, extension: str = ".png") -> bytes:
    """Encode an RGB (HxWx3) or RGBA (HxWx4) uint8 array to bytes.

    RGBA requires a transparency-capable format (`.png`, `.webp`, `.tif`, `.tiff`).
    """
    suffix = extension if extension.startswith(".") else f".{extension}"
    return _imencode(_to_bgr(image, suffix), suffix)


def save_image(path: str, image: np.ndarray) -> None:
    """Write an RGB (HxWx3) or RGBA (HxWx4) uint8 array to `path` (format from file extension).

    RGBA requires `.png`, `.webp`, `.tif`, or `.tiff`.
    """
    # Checked first, so a bad image is reported before a bad path, as it always was.
    _require_rgb(image, "image", alpha=True)
    target = Path(path)

    # cv2.imwrite returns False for a missing directory and raises cv2.error for an
    # unknown extension. Both used to surface as "Failed to write image", which
    # names the symptom and never the cause.
    parent = target.parent
    if not parent.exists():
        raise NotADirectoryError(
            f"Cannot write {path!r}: directory {parent.resolve()} does not exist"
        )
    if not target.suffix:
        raise ValueError(
            f"Cannot write {path!r}: no file extension, so there is no way to know "
            f"what format to encode. Try '{target.name}.jpg' or '{target.name}.png'."
        )

    # Encoding goes through the same steps as encode_image rather than cv2.imwrite,
    # so that the colour conversion and the checks exist once.
    bgr = _to_bgr(image, target.suffix)
    try:
        payload = _imencode(bgr, target.suffix)
    except ValueError as error:
        raise ValueError(
            f"Cannot write {path!r}: OpenCV cannot encode '{target.suffix}' files"
        ) from error
    target.write_bytes(payload)


# ---------------------------------------------------------------------------
# Display functions
# ---------------------------------------------------------------------------

def _show(image: np.ndarray, window_name: str, width: Optional[int]) -> None:
    if width is not None:
        image = resize(image, width=width)
    cv2.imshow(window_name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def display_video(frame: np.ndarray, window_name: str = "PixelFlow",
                  wait_key: int = 1, width: Optional[int] = None,
                  quit_key: Optional[int] = ord('q')) -> Optional[int]:
    """Display an RGB frame non-blockingly; return key code or `None`, raising `DisplayExit` on `quit_key`."""
    _show(frame, window_name, width)
    key = cv2.waitKey(wait_key) & 0xFF
    if key == 255:
        return None
    if quit_key is not None and key == quit_key:
        cv2.destroyWindow(window_name)
        raise DisplayExit()
    return key


def display_image(image: np.ndarray, window_name: str = "PixelFlow",
                  width: Optional[int] = None) -> int:
    """Display an RGB image until any key is pressed, then close the window and return the key code."""
    _show(image, window_name, width)
    key = cv2.waitKey(0) & 0xFF
    cv2.destroyWindow(window_name)
    return key


def close_display() -> None:
    """Close all OpenCV display windows."""
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Format conversion helpers
# ---------------------------------------------------------------------------

def to_pil(image: np.ndarray) -> Image.Image:
    """Convert an RGB NumPy array to a PIL Image."""
    return Image.fromarray(image)


def from_pil(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image of any mode to an RGB uint8 HxWx3 array (dropping alpha with a warning)."""
    if image.mode == "RGB":
        return np.array(image)
    if _has_alpha(image):
        _warn_alpha_dropped(stacklevel=3)
    return np.array(image.convert("RGB"))
