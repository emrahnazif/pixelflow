"""Reading and writing labelled datasets: COCO, YOLO, Pascal VOC and class folders."""

import json

import numpy as np
import pytest
from PIL import Image

import pixelflow as pf
import pixelflow.masks
from pixelflow.datasets import Dataset, DatasetError, Item
from tests.helpers import rle_to_string

KEYPOINTS = ["nose", "left_eye", "right_eye"]


def make_image(path, width=200, height=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height)).save(path)
    return path


def geometry(dataset):
    """Everything a round trip must keep, per image file name, in a comparable form."""
    out = {}
    for item in dataset.items:
        out[(item.split, item.image.name)] = (item.width, item.height, [
            (d.class_id, d.class_name, d.bbox, d.segments,
             [(k.id, k.x, k.y, k.name, k.visible) for k in d.keypoints or []])
            for d in item.labels
        ])
    return out


@pytest.fixture
def coco_dir(tmp_path):
    """A Roboflow-style COCO export: train/_annotations.coco.json beside its images."""
    root = tmp_path / "coco"
    make_image(root / "train" / "a.jpg")
    make_image(root / "train" / "b.jpg")
    make_image(root / "valid" / "c.jpg")
    categories = [  # ids with a gap, out of order: class_id is the position by id
        {"id": 7, "name": "dog", "keypoints": KEYPOINTS, "skeleton": [[1, 2], [1, 3]]},
        {"id": 3, "name": "cat", "keypoints": KEYPOINTS, "skeleton": [[1, 2], [1, 3]]},
    ]
    train = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100},
                   {"id": 2, "file_name": "b.jpg", "width": 200, "height": 100}],
        "categories": categories,
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 7, "bbox": [10, 10, 50, 40], "iscrowd": 0,
             "segmentation": [[10, 10, 30, 10, 30, 30], [40, 20, 60, 20, 60, 50, 40, 50]],
             "keypoints": [12, 14, 2, 20.5, 15.25, 1, 0, 0, 0]},
            {"id": 11, "image_id": 1, "category_id": 3, "bbox": [100, 20, 30.5, 20], "iscrowd": 0,
             "segmentation": [], "keypoints": [0, 0, 0, 0, 0, 0, 0, 0, 0]},
        ],
    }
    valid = {"images": [{"id": 1, "file_name": "c.jpg", "width": 200, "height": 100}],
             "categories": categories, "annotations": []}
    (root / "train" / "_annotations.coco.json").write_text(json.dumps(train))
    (root / "valid" / "_annotations.coco.json").write_text(json.dumps(valid))
    return root


@pytest.fixture
def yolo_dir(tmp_path):
    root = tmp_path / "yolo"
    make_image(root / "images" / "train" / "a.jpg")
    make_image(root / "images" / "val" / "b.png", 100, 50)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "labels" / "train" / "a.txt").write_text(
        "0 0.5 0.5 0.2 0.4\n"
        "\n"
        "1 0.1 0.1 0.3 0.1 0.3 0.5 0.1 0.5\n")  # a 4-corner polygon, as OBB datasets write
    # b.png has no label file: an image with no objects
    (root / "data.yaml").write_text(
        "train: images/train\nval: images/val\nnc: 2\nnames:\n  0: car\n  1: sign\n")
    return root


class TestCoco:
    def test_reads_classes_splits_and_geometry(self, coco_dir):
        ds = pf.datasets.read(coco_dir)

        assert ds.format == "coco"
        assert ds.classes == ["cat", "dog"]  # ordered by category id 3, 7
        assert ds.keypoint_names == KEYPOINTS
        assert ds.skeleton == [(0, 1), (0, 2)]
        assert [(i.image.name, i.split) for i in ds.items] == [
            ("a.jpg", "train"), ("b.jpg", "train"), ("c.jpg", "val")]
        assert ds.items[0].image == coco_dir / "train" / "a.jpg"

        dog, cat = ds.items[0].labels
        assert (dog.class_id, dog.class_name, dog.bbox) == (1, "dog", [10.0, 10.0, 60.0, 50.0])
        assert (cat.class_id, cat.class_name, cat.bbox) == (0, "cat", [100.0, 20.0, 130.5, 40.0])
        assert dog.confidence is None
        assert dog.segments == [[[10.0, 10.0], [30.0, 10.0], [30.0, 30.0]],
                                [[40.0, 20.0], [60.0, 20.0], [60.0, 50.0], [40.0, 50.0]]]
        assert cat.segments is None
        # v=0 is "not labelled" and is left out; v=1 is occluded, v=2 visible.
        assert [(k.id, k.name, k.x, k.y, k.visible) for k in dog.keypoints] == [
            (0, "nose", 12.0, 14.0, True), (1, "left_eye", 20.5, 15.25, False)]
        assert cat.keypoints is None

    def test_reads_a_single_file(self, coco_dir):
        ds = pf.datasets.read(coco_dir / "train" / "_annotations.coco.json")
        assert len(ds) == 2
        assert ds.items[0].split == "train"

    def test_official_layout_finds_images_beside_annotations(self, tmp_path):
        make_image(tmp_path / "val2017" / "x.jpg")
        (tmp_path / "annotations").mkdir()
        (tmp_path / "annotations" / "instances_val2017.json").write_text(json.dumps({
            "images": [{"id": 1, "file_name": "x.jpg", "width": 200, "height": 100}],
            "categories": [{"id": 1, "name": "person"}], "annotations": []}))

        ds = pf.datasets.read(tmp_path)

        assert ds.items[0].image == tmp_path / "val2017" / "x.jpg"
        assert ds.items[0].split == "val"

    @pytest.mark.parametrize("compressed", [False, True])
    def test_crowd_rle_becomes_a_raster_mask(self, tmp_path, compressed):
        mask = np.zeros((6, 8), dtype=bool)
        mask[1:4, 2:7] = True
        counts = pixelflow.masks.encode_rle(mask)["counts"]
        make_image(tmp_path / "x.jpg", 8, 6)
        (tmp_path / "a.json").write_text(json.dumps({
            "images": [{"id": 1, "file_name": "x.jpg", "width": 8, "height": 6}],
            "categories": [{"id": 1, "name": "people"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [2, 1, 5, 3],
                             "iscrowd": 1, "segmentation": {
                                 "size": [6, 8],
                                 "counts": rle_to_string(counts) if compressed else counts}}]}))

        detection = pf.datasets.read(tmp_path / "a.json").items[0].labels[0]

        assert np.array_equal(detection.masks[0], mask)
        assert detection.metadata == {"iscrowd": True}

    def test_round_trip(self, coco_dir, tmp_path):
        original = pf.datasets.read(coco_dir)

        pf.datasets.write(original, tmp_path / "out", format="coco")
        again = pf.datasets.read(tmp_path / "out")

        assert again.classes == original.classes
        assert again.keypoint_names == original.keypoint_names
        assert again.skeleton == original.skeleton
        assert geometry(again) == geometry(original)
        assert (tmp_path / "out" / "train" / "a.jpg").is_file()

    def test_crowd_mask_round_trip(self, tmp_path):
        mask = np.zeros((6, 8), dtype=bool)
        mask[0:3, 0:2] = True  # starts on the first pixel: counts must open with 0
        image = make_image(tmp_path / "src" / "x.jpg", 8, 6)
        det = pf.Detection(bbox=[0, 0, 2, 3], masks=[mask], class_id=0, metadata={"iscrowd": True})
        pf.datasets.write(Dataset([Item(image, 8, 6, None, pf.Detections([det]))], ["crowd"]),
                          tmp_path / "out", format="coco")

        back = pf.datasets.read(tmp_path / "out").items[0].labels[0]

        assert np.array_equal(back.masks[0], mask)

    def test_raster_masks_are_written_as_polygons(self, tmp_path):
        mask = np.zeros((100, 200), dtype=bool)
        mask[10:20, 10:30] = True
        mask[50:60, 100:150] = True
        image = make_image(tmp_path / "src" / "x.jpg")
        det = pf.Detection(bbox=[10, 10, 150, 60], masks=[mask], class_id=0)
        pf.datasets.write(Dataset([Item(image, 200, 100, None, pf.Detections([det]))], ["blob"]),
                          tmp_path / "out", format="coco")

        back = pf.datasets.read(tmp_path / "out").items[0].labels[0]

        assert len(back.segments) == 2

    @pytest.mark.parametrize("annotation, message", [
        ({"image_id": 9, "category_id": 1, "bbox": [0, 0, 5, 5]}, "annotation 5: image_id 9 is not in 'images'"),
        ({"image_id": 1, "category_id": 4, "bbox": [0, 0, 5, 5]}, "annotation 5: category_id 4 is not in 'categories'"),
        ({"image_id": 1, "category_id": 1, "bbox": [0, 0, 0, 5]}, "annotation 5: box [0, 0, 0, 5] has no area"),
        ({"image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5], "segmentation": [[1, 2, 3, 4, 5]]},
         "annotation 5: segmentation part 0 needs an even count of at least 6"),
        ({"image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5], "keypoints": [1, 2, 2]},
         "annotation 5: has 3 keypoint numbers, expected 3 x 2"),
    ])
    def test_errors_name_the_file_and_annotation(self, tmp_path, annotation, message):
        file = tmp_path / "a.json"
        file.write_text(json.dumps({
            "images": [{"id": 1, "file_name": "x.jpg", "width": 10, "height": 10}],
            "categories": [{"id": 1, "name": "a", "keypoints": ["p", "q"]}],
            "annotations": [dict(annotation, id=5)]}))

        with pytest.raises(DatasetError) as error:
            pf.datasets.read(file)

        assert str(error.value) == f"{file}: {message}" or str(error.value).startswith(f"{file}: {message}")

    def test_invalid_json_names_the_line(self, tmp_path):
        file = tmp_path / "a.json"
        file.write_text('{\n"images": [,]\n}')
        with pytest.raises(DatasetError, match=r"a\.json line 2: not valid JSON"):
            pf.datasets.read(file)

    def test_keypoints_without_names_cannot_be_written(self, tmp_path):
        image = make_image(tmp_path / "x.jpg")
        det = pf.Detection(bbox=[0, 0, 5, 5], class_id=0, keypoints=[pf.KeyPoint(1, 1, id=0)])
        with pytest.raises(DatasetError, match="keypoint_names"):
            pf.datasets.write(Dataset([Item(image, 200, 100, None, pf.Detections([det]))], ["a"]),
                              tmp_path / "out", format="coco")


class TestYolo:
    def test_reads_boxes_polygons_and_splits(self, yolo_dir):
        ds = pf.datasets.read(yolo_dir)

        assert ds.format == "yolo"
        assert ds.classes == ["car", "sign"]
        a, b = ds.items
        assert (a.image, a.split, a.width, a.height) == (yolo_dir / "images/train/a.jpg", "train", 200, 100)
        assert (b.split, b.width, b.height, len(b.labels)) == ("val", 100, 50, 0)
        car, sign = a.labels
        assert (car.class_id, car.class_name, car.bbox, car.segments) == (0, "car", [80.0, 30.0, 120.0, 70.0], None)
        assert sign.segments == [[[20.0, 10.0], [60.0, 10.0], [60.0, 50.0], [20.0, 50.0]]]
        assert sign.bbox == [20.0, 10.0, 60.0, 50.0]

    def test_pose(self, tmp_path):
        make_image(tmp_path / "images" / "a.jpg")
        (tmp_path / "labels").mkdir()
        (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.5 0.5 0.25 0.5 2 0.3 0.6 1 0 0 0\n")
        (tmp_path / "data.yaml").write_text(
            "names: [person]\nkpt_shape: [3, 3]\nkpt_names:\n  0: [nose, left_eye, right_eye]\n")

        ds = pf.datasets.read(tmp_path)

        assert ds.keypoint_names == KEYPOINTS
        assert ds.items[0].split is None
        kps = ds.items[0].labels[0].keypoints
        assert [(k.id, k.name, k.x, k.y, k.visible) for k in kps] == [
            (0, "nose", 50.0, 50.0, True), (1, "left_eye", 60.0, 60.0, False)]

    def test_roboflow_parent_paths_resolve_beside_the_yaml(self, tmp_path):
        make_image(tmp_path / "train" / "images" / "a.jpg")
        (tmp_path / "data.yaml").write_text("train: ../train/images\nnames: [a]\n")

        ds = pf.datasets.read(tmp_path / "data.yaml")

        assert ds.items[0].image == tmp_path / "train" / "images" / "a.jpg"
        assert ds.items[0].split == "train"

    def test_round_trip(self, yolo_dir, tmp_path):
        original = pf.datasets.read(yolo_dir)

        pf.datasets.write(original, tmp_path / "out", format="yolo")
        again = pf.datasets.read(tmp_path / "out")

        assert again.classes == original.classes
        assert geometry(again) == geometry(original)

    def test_coco_to_yolo_keeps_boxes_keypoints_and_visibility(self, coco_dir, tmp_path):
        coco = pf.datasets.read(coco_dir)

        pf.datasets.write(coco, tmp_path / "out", format="yolo")
        yolo = pf.datasets.read(tmp_path / "out")

        assert yolo.classes == coco.classes
        assert yolo.keypoint_names == coco.keypoint_names
        for before, after in zip(coco.items, yolo.items):
            assert [d.bbox for d in after.labels] == [d.bbox for d in before.labels]
            assert [[(k.id, k.x, k.y, k.visible) for k in d.keypoints or []] for d in after.labels] == \
                   [[(k.id, k.x, k.y, k.visible) for k in d.keypoints or []] for d in before.labels]

    def test_multi_part_polygon_is_joined_into_one_outline(self, tmp_path):
        image = make_image(tmp_path / "src" / "x.jpg")
        parts = [[[10, 10], [30, 10], [30, 30]], [[50, 50], [70, 50], [70, 70]]]
        det = pf.Detection(bbox=[10, 10, 70, 70], segments=parts, class_id=0)
        pf.datasets.write(Dataset([Item(image, 200, 100, None, pf.Detections([det]))], ["a"]),
                          tmp_path / "out", format="yolo")

        back = pf.datasets.read(tmp_path / "out").items[0].labels[0]

        assert len(back.segments) == 1  # YOLO stores one outline per object
        points = {tuple(p) for p in back.segments[0]}
        assert points == {tuple(map(float, p)) for part in parts for p in part}
        assert back.bbox == [10.0, 10.0, 70.0, 70.0]

    @pytest.mark.parametrize("line, message", [
        ("7 0.5 0.5 0.1 0.1", "line 1: class 7 but data.yaml has 2 names (class must be 0..1)"),
        ("0 0.5 0.5 0.1", "line 1: has 3 numbers after the class"),
        ("0 50 50 10 10", "line 1: coordinates must be normalised to 0..1"),
        ("0 0.5 x 0.1 0.1", "line 1: expected numbers"),
        ("0 0.5 0.5 0 0.1", "line 1: box has no area"),
    ])
    def test_errors_name_the_file_and_line(self, yolo_dir, line, message):
        label = yolo_dir / "labels" / "train" / "a.txt"
        label.write_text(line + "\n")

        with pytest.raises(DatasetError) as error:
            pf.datasets.read(yolo_dir)

        assert str(error.value).startswith(f"{label} {message}")

    def test_missing_split_folder_says_where_it_looked(self, tmp_path):
        (tmp_path / "data.yaml").write_text("train: images/train\nnames: [a]\n")
        with pytest.raises(DatasetError, match=r"data\.yaml: train: 'images/train' was not found"):
            pf.datasets.read(tmp_path)

    def test_names_must_match_nc(self, tmp_path):
        (tmp_path / "data.yaml").write_text("nc: 3\nnames: [a, b]\n")
        with pytest.raises(DatasetError, match="nc is 3 but 'names' lists 2 classes"):
            pf.datasets.read(tmp_path)

    def test_invalid_yaml_names_the_line(self, tmp_path):
        (tmp_path / "data.yaml").write_text("names: [a, b]\ntrain: [unclosed\n")
        with pytest.raises(DatasetError, match=r"data\.yaml line \d+: not valid YAML"):
            pf.datasets.read(tmp_path)


class TestVoc:
    def test_reads_boxes_and_image_sets(self, tmp_path):
        make_image(tmp_path / "JPEGImages" / "a.jpg")
        (tmp_path / "Annotations").mkdir()
        (tmp_path / "Annotations" / "a.xml").write_text(
            "<annotation><filename>a.jpg</filename><size><width>200</width><height>100</height></size>"
            "<object><name>dog</name><difficult>1</difficult>"
            "<bndbox><xmin>10</xmin><ymin>20</ymin><xmax>50.5</xmax><ymax>60</ymax></bndbox></object>"
            "<object><name>cat</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>3</xmax><ymax>4</ymax></bndbox></object>"
            "</annotation>")
        (tmp_path / "ImageSets" / "Main").mkdir(parents=True)
        (tmp_path / "ImageSets" / "Main" / "val.txt").write_text("a\n")

        ds = pf.datasets.read(tmp_path)

        assert ds.format == "voc"
        assert ds.classes == ["cat", "dog"]
        item = ds.items[0]
        assert (item.image, item.split, item.width, item.height) == (
            tmp_path / "JPEGImages" / "a.jpg", "val", 200, 100)
        dog, cat = item.labels
        assert (dog.class_id, dog.bbox, dog.metadata) == (1, [10.0, 20.0, 50.5, 60.0], {"difficult": True})
        assert (cat.class_id, cat.metadata) == (0, None)

    def test_errors_name_the_file_and_object(self, tmp_path):
        file = tmp_path / "a.xml"
        file.write_text("<annotation><filename>a.jpg</filename><size><width>9</width><height>9</height></size>"
                        "<object><name>dog</name><bndbox><xmin>1</xmin></bndbox></object></annotation>")
        with pytest.raises(DatasetError, match=r"a\.xml: object 1 \(dog\): <bndbox> needs numeric"):
            pf.datasets.read(tmp_path)


class TestFolders:
    def test_reads_split_class_folders_as_classifications(self, tmp_path):
        make_image(tmp_path / "train" / "dog" / "1.jpg", 30, 20)
        make_image(tmp_path / "train" / "cat" / "2.jpg")
        make_image(tmp_path / "val" / "cat" / "3.jpg")

        ds = pf.datasets.read(tmp_path)

        assert ds.format == "folders"
        assert ds.classes == ["cat", "dog"]
        assert [(i.image.name, i.split, i.labels[0].class_name, i.labels[0].class_id) for i in ds.items] == [
            ("2.jpg", "train", "cat", 0), ("1.jpg", "train", "dog", 1), ("3.jpg", "val", "cat", 0)]
        assert (ds.items[1].width, ds.items[1].height) == (30, 20)
        assert isinstance(ds.items[0].labels, pf.Classifications)

    def test_flat_class_folders_have_no_split(self, tmp_path):
        make_image(tmp_path / "dog" / "1.jpg")
        assert pf.datasets.read(tmp_path, format="folders").items[0].split is None

    def test_classifications_cannot_be_written_as_detections(self, tmp_path):
        make_image(tmp_path / "in" / "dog" / "1.jpg")
        ds = pf.datasets.read(tmp_path / "in")
        with pytest.raises(DatasetError, match="labels are Classifications, but YOLO stores Detections"):
            pf.datasets.write(ds, tmp_path / "out", format="yolo")


class TestReadWrite:
    def test_format_is_detected_and_can_be_forced(self, coco_dir, yolo_dir):
        assert pf.datasets.read(coco_dir).format == "coco"
        assert pf.datasets.read(yolo_dir, format="yolo").format == "yolo"

    def test_unknown_format_is_refused(self, coco_dir, tmp_path):
        with pytest.raises(ValueError, match="format must be one of"):
            pf.datasets.read(coco_dir, format="labelme")
        with pytest.raises(ValueError, match="format must be one of"):
            pf.datasets.write(pf.datasets.read(coco_dir), tmp_path / "out", format="voc")

    def test_detect_names_the_format_without_reading(self, coco_dir, yolo_dir, tmp_path):
        make_image(tmp_path / "flowers" / "rose" / "1.jpg")
        assert pf.datasets.detect(coco_dir) == "coco"
        assert pf.datasets.detect(coco_dir / "train" / "_annotations.coco.json") == "coco"
        assert pf.datasets.detect(yolo_dir) == "yolo"
        assert pf.datasets.detect(yolo_dir / "data.yaml") == "yolo"
        assert pf.datasets.detect(tmp_path / "flowers") == "folders"

    def test_detect_returns_none_where_there_is_no_dataset(self, tmp_path):
        """A plain image folder is the normal case for an importer, not an error."""
        make_image(tmp_path / "photos" / "a.jpg")
        make_image(tmp_path / "split" / "train" / "a.jpg")  # images directly in split folders
        make_image(tmp_path / "split" / "val" / "b.jpg")
        (tmp_path / "package.json").write_text('{"name": "app"}')
        assert pf.datasets.detect(tmp_path / "photos") is None
        assert pf.datasets.detect(tmp_path / "split") is None
        assert pf.datasets.detect(tmp_path / "photos" / "a.jpg") is None
        assert pf.datasets.detect(tmp_path / "package.json") is None

    def test_detect_raises_only_for_ambiguity_or_a_missing_path(self, coco_dir, tmp_path):
        with pytest.raises(DatasetError, match="no such file or directory"):
            pf.datasets.detect(tmp_path / "missing")
        (coco_dir / "data.yaml").write_text("names: [a]\n")
        with pytest.raises(DatasetError, match="more than one format"):
            pf.datasets.detect(coco_dir)

    def test_a_broken_dataset_is_detected_so_read_reports_the_fault(self, tmp_path):
        """detect says what it is; read is what says what is wrong with it."""
        (tmp_path / "a.json").write_text('{"images": [}')
        assert pf.datasets.detect(tmp_path) == "coco"
        with pytest.raises(DatasetError, match="not valid JSON"):
            pf.datasets.read(tmp_path)

    def test_nothing_recognisable_is_an_error(self, tmp_path):
        (tmp_path / "notes.txt").write_text("hello")
        with pytest.raises(DatasetError, match="no dataset found"):
            pf.datasets.read(tmp_path)

    def test_two_formats_in_one_folder_ask_for_format(self, coco_dir):
        (coco_dir / "data.yaml").write_text("names: [a]\n")
        with pytest.raises(DatasetError, match=r"more than one format \(yolo, coco\); pass format="):
            pf.datasets.read(coco_dir)

    def test_write_refuses_a_non_empty_directory(self, coco_dir, tmp_path):
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "old.txt").write_text("stale")
        with pytest.raises(DatasetError, match="not an empty directory"):
            pf.datasets.write(pf.datasets.read(coco_dir), tmp_path / "out", format="coco")

    @pytest.mark.parametrize("format", ["coco", "yolo"])
    def test_class_id_outside_classes_is_refused(self, tmp_path, format):
        image = make_image(tmp_path / "x.jpg")
        det = pf.Detection(bbox=[0, 0, 5, 5], class_id=2)
        with pytest.raises(DatasetError, match=r"x\.jpg: label 0 has class_id 2, but the dataset has 1 classes"):
            pf.datasets.write(Dataset([Item(image, 200, 100, None, pf.Detections([det]))], ["a"]),
                              tmp_path / "out", format=format)

    @pytest.mark.parametrize("format", ["coco", "yolo"])
    def test_same_file_name_from_two_folders_is_kept_apart(self, tmp_path, format):
        first = make_image(tmp_path / "one" / "x.jpg")
        second = make_image(tmp_path / "two" / "x.png")
        items = [Item(first, 200, 100, "train", pf.Detections([pf.Detection(bbox=[0, 0, 5, 5], class_id=0)])),
                 Item(second, 200, 100, "train", pf.Detections())]
        pf.datasets.write(Dataset(items, ["a"]), tmp_path / "out", format=format)

        back = pf.datasets.read(tmp_path / "out")

        assert sorted(i.image.name for i in back.items) == ["x.jpg", "x_1.png"]
        assert sorted(len(i.labels) for i in back.items) == [0, 1]


class TestWriteNamesAndLinks:
    """Exports from stores that name files by hash, and exports that cost no extra disk."""

    def _hashed(self, tmp_path):
        store = tmp_path / "media" / "3f"
        first = make_image(store / "3f9a01.jpg")
        second = make_image(store / "77c2b4.jpg")
        det = pf.Detection(bbox=[1, 1, 9, 9], class_id=0)
        items = [Item(first, 200, 100, "train", pf.Detections([det]), name="IMG_0042.jpg"),
                 Item(second, 200, 100, "train", pf.Detections([det]), name="IMG_0042.jpg")]
        return Dataset(items, ["car"])

    @pytest.mark.parametrize("format", ["coco", "yolo"])
    def test_items_are_written_under_their_name(self, tmp_path, format):
        out = tmp_path / "out"
        pf.datasets.write(self._hashed(tmp_path), out, format=format)
        names = sorted(item.image.name for item in pf.datasets.read(out).items)
        assert names == ["IMG_0042.jpg", "IMG_0042_1.jpg"]  # still unique within the split

    def test_without_a_name_the_image_file_name_is_kept(self, tmp_path):
        image = make_image(tmp_path / "street.jpg")
        assert Item(image, 200, 100).name is None
        pf.datasets.write(Dataset([Item(image, 200, 100)], ["car"]), tmp_path / "out", format="yolo")
        assert (tmp_path / "out" / "images" / "street.jpg").is_file()

    @pytest.mark.parametrize("name", ["a/b.jpg", "../b.jpg", "..", "", "a\\b.jpg"])
    def test_a_name_with_folders_is_refused(self, tmp_path, name):
        with pytest.raises(ValueError, match="file name without folders"):
            Item(tmp_path / "x.jpg", 1, 1, name=name)

    @pytest.mark.parametrize("format", ["coco", "yolo"])
    def test_link_shares_the_source_bytes(self, tmp_path, format):
        dataset = self._hashed(tmp_path)
        pf.datasets.write(dataset, tmp_path / "out", format=format, link=True)
        written = {item.image.name: item.image for item in pf.datasets.read(tmp_path / "out").items}
        assert written["IMG_0042.jpg"].samefile(dataset.items[0].image)

    def test_by_default_images_are_copied(self, tmp_path):
        dataset = self._hashed(tmp_path)
        pf.datasets.write(dataset, tmp_path / "out", format="yolo")
        written = tmp_path / "out" / "images" / "train" / "IMG_0042.jpg"
        assert not written.samefile(dataset.items[0].image)

    def test_link_copies_when_a_link_cannot_be_made(self, tmp_path, monkeypatch):
        def cross_device(source, destination):
            raise OSError(18, "Invalid cross-device link")

        monkeypatch.setattr("os.link", cross_device)
        dataset = self._hashed(tmp_path)
        pf.datasets.write(dataset, tmp_path / "out", format="yolo", link=True)
        written = tmp_path / "out" / "images" / "train" / "IMG_0042.jpg"
        assert written.read_bytes() == dataset.items[0].image.read_bytes()
        assert not written.samefile(dataset.items[0].image)
