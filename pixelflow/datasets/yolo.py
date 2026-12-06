"""YOLO: `data.yaml` names the classes, and `labels/*.txt` hold one normalised object per line.

A line is `class cx cy w h` (box), `class x1 y1 x2 y2 ...` (polygon, including 4-corner
oriented boxes), or `class cx cy w h` followed by keypoints when `data.yaml` has `kpt_shape`.
"""

from pathlib import Path
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pixelflow.detections import Detection, Detections, KeyPoint

from pixelflow.validators import points_bbox

from .core import (SPLIT_NAMES, Dataset, DatasetError, Item, copy_image, image_size,
                   keypoint_count, keypoint_from_flag, labelled_detection, list_images,
                   output_names, split_from_parts, visibility_flag)

YAML_NAME = "data.yaml"
NAME_FILES = ("classes.txt", "obj.names")
# Normalised coordinates a little outside 0..1 are rounding noise; further out they are pixels.
TOLERANCE = 0.01


def find_config(directory: Path) -> Optional[Path]:
    """The dataset's YAML (or a darknet-style names file) in `directory`, if there is one."""
    if (directory / YAML_NAME).is_file():
        return directory / YAML_NAME
    yamls = sorted(directory.glob("*.yaml")) + sorted(directory.glob("*.yml"))
    if len(yamls) == 1:
        return yamls[0]
    for name in NAME_FILES:
        if (directory / name).is_file():
            return directory / name
    return None


def read(path: Path) -> Dataset:
    config = path if path.is_file() else find_config(path)
    if config is None:
        raise DatasetError(f"{path}: no data.yaml found (a YOLO dataset names its classes there)")

    if config.suffix.lower() in (".yaml", ".yml"):
        data = _load_yaml(config)
        classes = _names(config, data)
        kpt_shape, keypoint_names = _keypoints(config, data)
        images = _split_images(config, data)
    else:
        classes = [line.strip() for line in config.read_text(encoding="utf-8").splitlines() if line.strip()]
        kpt_shape = keypoint_names = None
        images = [(p, split_from_parts(p, config.parent)) for p in list_images(config.parent)]

    items = []
    for image, split in images:
        width, height = image_size(image)
        labels = _read_labels(_label_path(image), width, height, classes, kpt_shape, keypoint_names)
        items.append(Item(image, width, height, split, labels))
    return Dataset(items, classes, keypoint_names, None, format="yolo")


def _load_yaml(file: Path) -> dict:
    import yaml  # only YOLO needs it, so importing pixelflow does not pay for it

    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except yaml.MarkedYAMLError as error:
        line = error.problem_mark.line + 1 if error.problem_mark else "?"
        raise DatasetError(f"{file} line {line}: not valid YAML ({error.problem})") from None
    except yaml.YAMLError as error:
        raise DatasetError(f"{file}: not valid YAML ({error})") from None
    if not isinstance(data, dict):
        raise DatasetError(f"{file}: expected a mapping with 'names', got {type(data).__name__}")
    return data


def _names(file: Path, data: dict) -> List[str]:
    names = data.get("names")
    if isinstance(names, dict):
        try:
            ordered = {int(k): str(v) for k, v in names.items()}
        except (TypeError, ValueError):
            raise DatasetError(f"{file}: 'names' keys must be class numbers 0, 1, 2, ...") from None
        if sorted(ordered) != list(range(len(ordered))):
            raise DatasetError(
                f"{file}: 'names' must number classes 0..{len(ordered) - 1} without gaps, "
                f"got {sorted(ordered)}")
        names = [ordered[i] for i in range(len(ordered))]
    elif isinstance(names, list):
        names = [str(name) for name in names]
    else:
        raise DatasetError(f"{file}: 'names' must be a list or a mapping of class number to name")
    if "nc" in data and data["nc"] != len(names):
        raise DatasetError(f"{file}: nc is {data['nc']} but 'names' lists {len(names)} classes")
    return names


def _keypoints(file: Path, data: dict):
    shape = data.get("kpt_shape")
    if shape is None:
        return None, None
    if not (isinstance(shape, list) and len(shape) == 2 and shape[1] in (2, 3)):
        raise DatasetError(f"{file}: kpt_shape must be [keypoints, 2 or 3], got {shape!r}")
    count = int(shape[0])

    names = data.get("kpt_names")
    if isinstance(names, dict):  # Ultralytics keys keypoint names by class
        names = next(iter(names.values()), None) if names else None
    if names is not None:
        names = [str(n) for n in names]
        if len(names) != count:
            raise DatasetError(f"{file}: kpt_names lists {len(names)} names, but kpt_shape has {count}")
    return (count, int(shape[1])), names


def _split_images(config: Path, data: dict) -> List[Tuple[Path, Optional[str]]]:
    here = config.parent
    root = here
    if data.get("path"):
        stated = Path(str(data["path"]))
        stated = stated if stated.is_absolute() else here / stated
        root = stated if stated.is_dir() else here

    keys = [key for key in ("train", "val", "test") if data.get(key)]
    if not keys:
        folder = root / "images" if (root / "images").is_dir() else root
        return [(p, split_from_parts(p, folder)) for p in list_images(folder)]

    seen, images = set(), []
    for key in keys:
        entries = data[key] if isinstance(data[key], list) else [data[key]]
        for entry in entries:
            for image in _entry_images(config, key, str(entry), root):
                if image not in seen:  # an image listed by two splits belongs to the first
                    seen.add(image)
                    images.append((image, SPLIT_NAMES[key]))
    return images


def _entry_images(config: Path, key: str, entry: str, root: Path) -> List[Path]:
    if Path(entry).is_absolute():
        candidates = [Path(entry)]
    else:
        candidates = [root / entry, config.parent / entry]
        if ".." in Path(entry).parts:
            # Exports often say "../train/images" while shipping train/images beside the YAML.
            stripped = Path(*[part for part in Path(entry).parts if part != ".."])
            candidates += [root / stripped, config.parent / stripped]
    for target in candidates:
        if target.is_dir():
            return list_images(target)
        if target.is_file() and target.suffix.lower() == ".txt":
            # Resolve the folder once; normpath per line is a string operation, resolve() a stat per part.
            base = target.parent.resolve()
            return [Path(os.path.normpath(base / line.strip()))
                    for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    looked = ", ".join(str(c) for c in candidates)
    raise DatasetError(f"{config}: {key}: '{entry}' was not found (looked in {looked})")


def _label_path(image: Path) -> Path:
    parts = list(image.parts)
    # The label mirrors the image under the nearest "images" folder; without one it sits beside it.
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")


def _read_labels(file: Path, width: int, height: int, classes: List[str],
                 kpt_shape: Optional[Tuple[int, int]], keypoint_names) -> Detections:
    detections = Detections()
    if not file.is_file():
        return detections  # an image with no label file has no objects
    for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{file} line {number}"
        detections.add_detection(
            _parse_line(where, line.split(), width, height, classes, kpt_shape, keypoint_names))
    return detections


def _parse_line(where, tokens, width, height, classes, kpt_shape, keypoint_names) -> Detection:
    try:
        values = [float(t) for t in tokens]
    except ValueError:
        raise DatasetError(f"{where}: expected numbers, got {' '.join(tokens)!r}") from None
    class_id = values[0]
    if class_id != int(class_id) or not 0 <= class_id < len(classes):
        raise DatasetError(
            f"{where}: class {tokens[0]} but data.yaml has {len(classes)} names "
            f"(class must be 0..{len(classes) - 1})")
    class_id = int(class_id)
    coords = values[1:]
    positions = coords
    if kpt_shape is not None and kpt_shape[1] == 3:  # every third keypoint number is a flag, not a position
        positions = coords[:4] + [v for i, v in enumerate(coords[4:]) if i % 3 != 2]
    if any(not -TOLERANCE <= v <= 1 + TOLERANCE for v in positions):
        raise DatasetError(f"{where}: coordinates must be normalised to 0..1, got {' '.join(tokens[1:])}")

    segments = keypoints = None
    if kpt_shape is not None:
        count, dims = kpt_shape
        if len(coords) != 4 + count * dims:
            raise DatasetError(
                f"{where}: has {len(coords)} numbers after the class, but kpt_shape "
                f"[{count}, {dims}] needs 4 + {count * dims} = {4 + count * dims}")
        bbox = _box(coords[:4], width, height)
        keypoints = []
        for k in range(count):
            point = coords[4 + k * dims:4 + (k + 1) * dims]
            x, y = point[0] * width, point[1] * height
            if dims == 3:
                keypoint = keypoint_from_flag(x, y, point[2], k, keypoint_names)
            elif point[0] == 0 and point[1] == 0:  # without a visibility flag, 0 0 means missing
                keypoint = None
            else:
                keypoint = KeyPoint(x, y, id=k, name=keypoint_names[k] if keypoint_names else None)
            if keypoint is not None:
                keypoints.append(keypoint)
    elif len(coords) == 4:
        bbox = _box(coords, width, height)
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        points = np.asarray(coords, dtype=float).reshape(-1, 2) * (width, height)
        segments = [points]
        bbox = points_bbox(points)
    else:
        raise DatasetError(
            f"{where}: has {len(coords)} numbers after the class; expected 4 (cx cy w h) or an "
            "even count of at least 6 (polygon x1 y1 x2 y2 ...)")

    return labelled_detection(where, bbox=bbox, segments=segments, keypoints=keypoints or None,
                              class_id=class_id, class_name=classes[class_id])


def _box(coords, width, height) -> List[float]:
    cx, cy, w, h = coords
    return [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height]


# --- writing ---------------------------------------------------------------------------

def write(dataset: Dataset, path: Path, link: bool = False) -> None:
    import yaml

    keypoints = keypoint_count(dataset)

    names = output_names(dataset.items)
    for item, name in zip(dataset.items, names):
        sub = Path(item.split) if item.split else Path()
        copy_image(item, path / "images" / sub / name, link)
        label = path / "labels" / sub / Path(name).with_suffix(".txt")
        label.parent.mkdir(parents=True, exist_ok=True)
        lines = [_line(d, item.width, item.height, keypoints) for d in item.labels]
        label.write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    config: Dict[str, object] = {}
    # No `path` key: Ultralytics then resolves the splits from the YAML's own folder.
    for split in ("train", "val", "test"):
        if any(item.split == split for item in dataset.items):
            config[split] = f"images/{split}"
    config["nc"] = len(dataset.classes)
    config["names"] = dict(enumerate(dataset.classes))
    if keypoints:
        config["kpt_shape"] = [keypoints, 3]
        if dataset.keypoint_names:
            config["kpt_names"] = {i: list(dataset.keypoint_names) for i in range(len(dataset.classes))}
    path.mkdir(parents=True, exist_ok=True)
    (path / YAML_NAME).write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                                  encoding="utf-8")


def _number(value: float) -> str:
    # 8 decimals keeps a 2-decimal pixel coordinate exact through normalisation.
    text = f"{value:.8f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _line(detection: Detection, width: int, height: int, keypoints: int) -> str:
    x1, y1, x2, y2 = detection.bbox
    box = [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]
    if keypoints:
        values = box + [0.0] * (3 * keypoints)
        for kp in detection.keypoints or []:
            values[4 + 3 * kp.id:7 + 3 * kp.id] = [kp.x / width, kp.y / height, visibility_flag(kp)]
    elif detection.segments:
        values = [c for x, y in _join_parts(detection.segments) for c in (x / width, y / height)]
    else:
        values = box
    return " ".join([str(detection.class_id)] + [_number(v) for v in values])


def _join_parts(parts: Sequence) -> np.ndarray:
    """Join polygon parts into one outline, the way YOLO stores a split object.

    Each part is entered and left through its point nearest the outline so far, which
    adds a zero-width bridge: the filled shape is unchanged.
    """
    joined = np.asarray(parts[0], dtype=float)
    for part in parts[1:]:
        b = np.asarray(part, dtype=float)
        # Squared distances as |a|^2 - 2ab + |b|^2: an (N, M) matrix, with no (N, M, 2) temporary.
        distances = (joined ** 2).sum(axis=1)[:, None] - 2 * joined @ b.T + (b ** 2).sum(axis=1)
        i, j = np.unravel_index(int(np.argmin(distances)), distances.shape)
        loop = np.concatenate([np.roll(b, -j, axis=0), b[j:j + 1]])
        joined = np.concatenate([joined[:i + 1], loop, joined[i:]])
    return joined
