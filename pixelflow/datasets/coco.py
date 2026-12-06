"""COCO JSON: one file per split holding images, categories and annotations."""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from pixelflow.detections import Detection, Detections
from pixelflow.masks import decode_rle, encode_rle, merge_rasters, trace_regions
from pixelflow.validators import points_bbox

from .core import (SPLIT_NAMES, Dataset, DatasetError, Item, copy_image, keypoint_count,
                   keypoint_from_flag, labelled_detection, output_names, visibility_flag)

ANNOTATION_FILE = "_annotations.coco.json"


def find_files(directory: Path) -> List[Path]:
    """COCO candidates: JSON files in `directory` or up to two folders below it."""
    return sorted(p for pattern in ("*.json", "*/*.json", "*/*/*.json")
                  for p in directory.glob(pattern) if p.is_file())


def read(path: Path) -> Dataset:
    files = [path] if path.is_file() else find_files(path)
    if not files:
        raise DatasetError(f"{path}: no COCO .json annotation file found")

    items: List[Item] = []
    classes = keypoint_names = skeleton = None
    categories_from = None
    for file in files:
        data = _load(file)
        file_classes, file_keypoints, file_skeleton, category_index = _categories(file, data)
        if classes is None:
            classes, keypoint_names, skeleton, categories_from = (
                file_classes, file_keypoints, file_skeleton, file)
        elif file_classes != classes:
            raise DatasetError(
                f"{file}: categories {file_classes} differ from {categories_from}'s {classes}; "
                "every split of one dataset needs the same categories")
        items.extend(_items(file, data, classes, category_index, keypoint_names))

    return Dataset(items, classes, keypoint_names, skeleton, format="coco")


def _load(file: Path) -> dict:
    try:
        with open(file, encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as error:
        raise DatasetError(f"{file} line {error.lineno}: not valid JSON ({error.msg})") from None
    if not isinstance(data, dict) or not isinstance(data.get("images"), list) \
            or not isinstance(data.get("categories"), list):
        raise DatasetError(
            f"{file}: not a COCO dataset file (it needs 'images' and 'categories' lists)")
    return data


def _categories(file: Path, data: dict):
    try:
        categories = sorted(data["categories"], key=lambda c: c["id"])
        classes = [str(c["name"]) for c in categories]
    except (KeyError, TypeError):
        raise DatasetError(f"{file}: every category needs an 'id' and a 'name'") from None
    # COCO ids are arbitrary (1..90 with gaps); a pixelflow class_id is a position in classes.
    category_index = {c["id"]: i for i, c in enumerate(categories)}

    keypoint_names = skeleton = None
    for category in categories:
        if category.get("keypoints"):
            keypoint_names = [str(name) for name in category["keypoints"]]
            # COCO skeletons count keypoints from 1.
            skeleton = [(int(a) - 1, int(b) - 1) for a, b in category.get("skeleton") or []] or None
            break
    return classes, keypoint_names, skeleton, category_index


def _split(file: Path) -> Optional[str]:
    if file.parent.name.lower() in SPLIT_NAMES:
        return SPLIT_NAMES[file.parent.name.lower()]
    match = re.search(r"(train|validation|valid|val|test)", file.stem.lower())
    return SPLIT_NAMES[match.group(1)] if match else None


def _image_root(file: Path, data: dict, split: Optional[str]) -> Path:
    """Find the folder that `file_name` is relative to: COCO itself does not say."""
    here, parent = file.parent, file.parent.parent
    candidates = [here, parent, parent / "images"]
    stem = re.sub(r"^(instances|person_keypoints|captions|image_info)_", "", file.stem)
    candidates += [parent / stem, parent / "images" / stem]
    if split:
        candidates += [parent / split, parent / "images" / split]
    sample = [img.get("file_name") for img in data["images"][:5] if isinstance(img, dict)]
    for root in candidates:
        if any(name and (root / name).is_file() for name in sample):
            return root
    return here


def _items(file, data, classes, category_index, keypoint_names) -> List[Item]:
    split = _split(file)
    root = _image_root(file, data, split)

    items: Dict[object, Item] = {}
    for image in data["images"]:
        try:
            image_id, name = image["id"], image["file_name"]
            width, height = int(image["width"]), int(image["height"])
        except (KeyError, TypeError, ValueError):
            raise DatasetError(
                f"{file}: image {image.get('id', '?') if isinstance(image, dict) else image!r} "
                "needs 'id', 'file_name', 'width' and 'height'") from None
        items[image_id] = Item(root / name, width, height, split, Detections())

    for index, annotation in enumerate(data.get("annotations") or []):
        where = f"{file}: annotation {annotation.get('id', f'#{index}')}"
        item = items.get(annotation.get("image_id"))
        if item is None:
            raise DatasetError(f"{where}: image_id {annotation.get('image_id')!r} is not in 'images'")
        class_id = category_index.get(annotation.get("category_id"))
        if class_id is None:
            raise DatasetError(
                f"{where}: category_id {annotation.get('category_id')!r} is not in 'categories'")
        detection = _detection(where, annotation, keypoint_names)
        detection.class_id, detection.class_name = class_id, classes[class_id]
        item.labels.add_detection(detection)

    return list(items.values())


def _detection(where, annotation, keypoint_names) -> Detection:
    segments = masks = keypoints = None

    segmentation = annotation.get("segmentation")
    if isinstance(segmentation, list) and segmentation:
        segments = []
        for part, flat in enumerate(segmentation):
            if not isinstance(flat, list) or len(flat) < 6 or len(flat) % 2:
                raise DatasetError(
                    f"{where}: segmentation part {part} needs an even count of at least 6 "
                    f"numbers (x1, y1, x2, y2, ...), got {len(flat) if isinstance(flat, list) else flat!r}")
            # One flat conversion is several times cheaper than building nested [x, y] pairs.
            try:
                segments.append(np.asarray(flat, dtype=float).reshape(-1, 2))
            except (TypeError, ValueError):
                raise DatasetError(f"{where}: segmentation part {part} must hold numbers") from None
    elif isinstance(segmentation, dict):
        masks = [_decode_rle(where, segmentation)]

    flat = annotation.get("keypoints")
    if flat:
        if len(flat) % 3 or (keypoint_names and len(flat) != 3 * len(keypoint_names)):
            expected = f"3 x {len(keypoint_names)}" if keypoint_names else "a multiple of 3"
            raise DatasetError(f"{where}: has {len(flat)} keypoint numbers, expected {expected}")
        keypoints = [kp for k in range(len(flat) // 3)
                     if (kp := keypoint_from_flag(*flat[3 * k:3 * k + 3], k, keypoint_names))]

    box = annotation.get("bbox")
    if box is not None:
        try:
            x, y, w, h = (float(v) for v in box)
        except (TypeError, ValueError):
            raise DatasetError(f"{where}: bbox must be [x, y, width, height], got {box!r}") from None
        bbox = [x, y, x + w, y + h]
    elif segments:
        bbox = points_bbox(np.concatenate(segments))
    else:
        raise DatasetError(f"{where}: has neither a bbox nor a polygon segmentation")

    return labelled_detection(where, box, bbox=bbox, segments=segments, masks=masks,
                              keypoints=keypoints or None,
                              metadata={"iscrowd": True} if annotation.get("iscrowd") else None)


def _decode_rle(where, rle) -> np.ndarray:
    try:
        return decode_rle(rle)
    except ValueError as error:
        raise DatasetError(f"{where}: {error}") from None


def _area(points) -> float:
    pts = np.asarray(points, dtype=float)
    x, y = pts[:, 0], pts[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2.0


# --- writing ---------------------------------------------------------------------------

def write(dataset: Dataset, path: Path, link: bool = False) -> None:
    if keypoint_count(dataset) and not dataset.keypoint_names:
        raise DatasetError("objects have keypoints, but COCO names every keypoint: "
                           "set dataset.keypoint_names")
    names = output_names(dataset.items)
    by_split: Dict[Optional[str], list] = {}
    for item, name in zip(dataset.items, names):
        by_split.setdefault(item.split, []).append((item, name))

    categories = []
    for i, name in enumerate(dataset.classes):
        category = {"id": i + 1, "name": name, "supercategory": "none"}
        if dataset.keypoint_names:
            category["keypoints"] = list(dataset.keypoint_names)
            category["skeleton"] = [[a + 1, b + 1] for a, b in dataset.skeleton or []]
        categories.append(category)

    for split, entries in by_split.items():
        folder = path / split if split else path
        images, annotations = [], []
        for image_id, (item, name) in enumerate(entries, start=1):
            copy_image(item, folder / name, link)
            images.append({"id": image_id, "file_name": name,
                           "width": item.width, "height": item.height})
            for detection in item.labels:
                annotations.append(_annotation(len(annotations) + 1, image_id, detection,
                                               item, dataset.keypoint_names))
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / ANNOTATION_FILE, "w", encoding="utf-8") as handle:
            json.dump({"images": images, "categories": categories, "annotations": annotations},
                      handle)


def _annotation(annotation_id, image_id, detection, item, keypoint_names) -> dict:
    x1, y1, x2, y2 = detection.bbox
    crowd = bool((detection.metadata or {}).get("iscrowd"))
    mask = merge_rasters(detection.masks, (item.height, item.width))

    annotation = {"id": annotation_id, "image_id": image_id, "category_id": detection.class_id + 1,
                  "bbox": [x1, y1, round(x2 - x1, 2), round(y2 - y1, 2)], "iscrowd": int(crowd)}

    if crowd and mask is not None:
        annotation["segmentation"] = encode_rle(mask)
        annotation["area"] = float(mask.sum())
    else:
        parts = detection.segments
        if not parts and mask is not None:
            parts = trace_regions(mask)
        annotation["segmentation"] = [[c for point in part for c in point] for part in parts or []]
        annotation["area"] = (round(sum(_area(part) for part in parts), 2) if parts
                              else round((x2 - x1) * (y2 - y1), 2))

    if keypoint_names:
        flat = [0] * (3 * len(keypoint_names))
        for kp in detection.keypoints or []:
            if kp.id >= 0:
                flat[3 * kp.id:3 * kp.id + 3] = [kp.x, kp.y, visibility_flag(kp)]
        annotation["keypoints"] = flat
        annotation["num_keypoints"] = sum(1 for v in flat[2::3] if v)
    return annotation
