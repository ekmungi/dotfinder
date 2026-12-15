"""Tests for IdxPictures and dots_centres in data.py, on the tiny stand-in dataset that tests/synthetic.py writes."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

import data  # noqa: E402
import make_dots  # noqa: E402
from PIL import Image  # noqa: E402
from synthetic import SIDE, pixels, write_dots  # noqa: E402

CENTRES = {"train": [[], [[5, 6]], [[5, 6], [12, 20]]], "test": [[[8, 9]]]}


def test_the_dataset_folder_name_is_the_same_in_the_generator_and_in_data():
    assert data.DOTS_NAME == make_dots.DOTS_NAME == "dots"


def test_a_picture_is_a_grey_pil_image_with_its_label_as_an_int_when_there_is_no_transform(tmp_path):
    write_dots(tmp_path / "data", [0, 1, 2], [1], centres=CENTRES)
    pictures = data.load_dots_raw(tmp_path / "data", mode="store")
    picture, label = pictures[2]
    assert len(pictures) == 3 and isinstance(picture, Image.Image) and picture.mode == "L"
    assert picture.size == (SIDE, SIDE) and picture.tobytes() == pixels("train", 2)
    assert label == 2 and type(label) is int


def test_the_transform_is_applied_to_the_picture_and_the_label_stays_an_int(tmp_path):
    write_dots(tmp_path / "data", [0, 1, 2], [1], centres=CENTRES)
    train_full, _ = data.load_training_data(tmp_path / "data", mode="store")
    tensor, label = train_full[1]
    assert tuple(tensor.shape) == (1, SIDE, SIDE) and label == 1 and type(label) is int
    with pytest.raises(IndexError):
        train_full[3]


def test_the_test_part_is_read_from_the_test_files(tmp_path):
    write_dots(tmp_path / "data", [0, 1, 2], [1], centres=CENTRES)
    test = data.load_test_data(tmp_path / "data", mode="store")
    assert len(test) == 1 and test.data[0].numpy().tobytes() == pixels("test", 0)


def test_the_centres_of_a_part_come_from_the_prepared_centres_file_in_the_order_of_the_pictures(tmp_path):
    write_dots(tmp_path / "data", [0, 1, 2], [1], centres=CENTRES)
    assert data.dots_centres(tmp_path / "data", mode="store") == CENTRES["train"]
    assert data.dots_centres(tmp_path / "data", "test", mode="store") == CENTRES["test"]
    with pytest.raises(ValueError, match="parts"):
        data.dots_centres(tmp_path / "data", "validation", mode="store")


def test_a_dataset_without_a_centres_file_is_refused_with_the_missing_file(tmp_path):
    write_dots(tmp_path / "data", [0, 1, 2], [1])
    with pytest.raises(FileNotFoundError, match="centres.json"):
        data.dots_centres(tmp_path / "data", mode="store")


def test_the_true_dots_of_a_picture_come_with_the_distance_that_counts_as_right(tmp_path):
    write_dots(tmp_path / "data", [0, 1, 2], [1], centres=CENTRES)
    pictures, _ = data.load_training_data(tmp_path / "data")
    for position, centres in enumerate(CENTRES["train"]):
        told = pictures.truths(position)
        # the centres are [row, column]; an object has x, the column, and y, the row
        assert told == {"objects": [{"x": column, "y": row, "cls": "dot"} for row, column in centres], "distance": 2.0}


def test_a_dataset_without_centres_gives_no_true_dots(tmp_path):
    write_dots(tmp_path / "data", [0, 1, 2], [1])
    pictures, _ = data.load_training_data(tmp_path / "data")
    assert pictures.truths(0) is None
