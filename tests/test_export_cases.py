"""Tests of export_cases.py, the template's Inferra adapter: the first six validation pictures of each number of
dots, each with one point at every real dot centre, read from the dots training file and centres.json through data.py."""
import numpy

import export_cases
from synthetic import SIDE, pixels, write_dots


def centres_for(labels):
    """Returns one list of [row, column] centres per label, as many as the label says, spread along the diagonal."""
    return [[[5 + 4 * k, 6 + 3 * k] for k in range(label)] for label in labels]


def stand_in(tmp_path, train_labels, test_labels):
    """Writes the stand-in dataset with the centres of every picture and returns the data folder."""
    centres = {"train": centres_for(train_labels), "test": centres_for(test_labels)}
    write_dots(tmp_path / "data", train_labels, test_labels, centres=centres)
    return tmp_path / "data"


def test_six_pictures_of_each_number_of_dots_in_the_order_asked(tmp_path):
    data_dir = stand_in(tmp_path, [3] * 8 + [5], [7])
    found = list(export_cases.cases([f"train/{n}" for n in range(9)], data_dir=data_dir))
    assert [case["item"] for case in found] == [f"train/{n}" for n in range(6)] + ["train/8"]
    assert found[0]["name"] == "dots-3-train-0" and found[0]["dataset"] == "dots"
    assert found[-1]["name"] == "dots-5-train-8"


def test_each_picture_has_its_pixels_and_one_point_at_each_real_centre(tmp_path):
    data_dir = stand_in(tmp_path, [4, 2], [7])
    (case,) = list(export_cases.cases(["train/1"], data_dir=data_dir))
    assert case["pixels"].shape == (SIDE, SIDE) and case["pixels"].dtype == numpy.uint8
    assert case["pixels"].tobytes() == pixels("train", 1)
    # the centres are [row, column]; a point is (x, y, class) with x the column and y the row
    assert case["points"] == [(6, 5, "dot"), (9, 9, "dot")]
    assert export_cases.POINTS == "pixel-centre"


def test_a_picture_with_no_dots_has_no_points(tmp_path):
    data_dir = stand_in(tmp_path, [0, 1], [7])
    (case,) = list(export_cases.cases(["train/0"], data_dir=data_dir))
    assert case["points"] == [] and case["name"] == "dots-0-train-0"


def test_each_picture_is_labelled_with_its_number_of_dots(tmp_path):
    data_dir = stand_in(tmp_path, [0, 9], [7])
    found = list(export_cases.cases(["train/0", "train/1"], data_dir=data_dir))
    assert [case["picture_labels"] for case in found] == [{"dot counting": "0"}, {"dot counting": "9"}]
    # the labels stand in the order of the class numbers that the runs save
    assert export_cases.PICTURE_LABELS == {"dot counting": [str(count) for count in range(10)]}
    assert export_cases.PAIR_DISTANCE == 2.0     # the distance within which the dot measures count a find as right


def test_an_item_of_the_test_file_is_never_given(tmp_path):
    data_dir = stand_in(tmp_path, [4, 1], [7])
    assert list(export_cases.cases(["test/0", "other"], data_dir=data_dir)) == []
