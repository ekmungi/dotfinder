"""Tests for make_dots.py: the same seed gives the same bytes, the labels are the dot counts, every centre keeps the
margin and the gap, a recorded raw/ folder is never written into, and a dot's centre is the brightest point of its blob."""
import gzip
import json
import struct

import numpy as np
import pytest

import make_dots

SIZES = (30, 20)   # a few pictures of every number of dots, in both files


def write(folder, seed=0):
    """Writes a small dataset into `folder` and returns the paths written."""
    return make_dots.write_dataset(folder, SIZES[0], SIZES[1], seed)


def read_pictures(path):
    """Returns the pictures of a gzipped IDX image file as an array of shape (pictures, side, side)."""
    content = gzip.decompress(path.read_bytes())
    marker, count, rows, columns = struct.unpack(">IIII", content[:16])
    assert marker == make_dots.IMAGE_MARKER
    return np.frombuffer(content[16:], np.uint8).reshape(count, rows, columns)


def read_labels(path):
    """Returns the labels of a gzipped IDX label file as an array."""
    content = gzip.decompress(path.read_bytes())
    marker, count = struct.unpack(">II", content[:8])
    assert marker == make_dots.LABEL_MARKER and len(content) == 8 + count
    return np.frombuffer(content[8:], np.uint8)


def test_the_same_seed_gives_byte_identical_files_and_another_seed_does_not(tmp_path):
    first, again, other = (write(tmp_path / name, seed) for name, seed in (("a", 0), ("b", 0), ("c", 1)))
    assert [p.name for p in first] == [p.name for p in again] == [*make_dots.FILES["train"], *make_dots.FILES["test"],
                                                                  make_dots.CENTRES_FILE]
    assert all(a.read_bytes() == b.read_bytes() for a, b in zip(first, again))
    assert any(a.read_bytes() != c.read_bytes() for a, c in zip(first, other))


def test_every_label_is_the_number_of_centres_and_all_ten_counts_occur(tmp_path):
    write(tmp_path)
    centres = json.loads((tmp_path / make_dots.CENTRES_FILE).read_text(encoding="utf-8"))
    for part, size in zip(("train", "test"), SIZES):
        labels = read_labels(tmp_path / make_dots.FILES[part][1])
        assert len(labels) == len(centres[part]) == size
        assert [len(found) for found in centres[part]] == labels.tolist()
        assert set(labels.tolist()) == set(range(make_dots.MAX_DOTS + 1))


def test_every_centre_keeps_the_margin_from_the_edge_and_the_gap_from_the_others(tmp_path):
    write(tmp_path)
    centres = json.loads((tmp_path / make_dots.CENTRES_FILE).read_text(encoding="utf-8"))
    for found in centres["train"] + centres["test"]:
        for row, column in found:
            assert make_dots.MARGIN <= row < make_dots.SIDE - make_dots.MARGIN
            assert make_dots.MARGIN <= column < make_dots.SIDE - make_dots.MARGIN
        for number, (row, column) in enumerate(found):
            for other_row, other_column in found[number + 1:]:
                assert max(abs(row - other_row), abs(column - other_column)) >= make_dots.GAP


def test_a_raw_folder_that_holds_a_file_is_refused_and_left_as_it_was(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "earlier.txt").write_text("recorded", encoding="utf-8")
    with pytest.raises(FileExistsError, match="never changes"):
        write(tmp_path / "raw")
    assert [p.name for p in (tmp_path / "raw").iterdir()] == ["earlier.txt"]


def test_the_command_refuses_a_non_empty_raw_folder_with_a_message_and_writes_when_it_is_empty(tmp_path, capsys):
    argv = ["--train", "10", "--test", "10", "--artifact-root", str(tmp_path)]
    assert make_dots.main(argv) == 0
    assert "Wrote 10 training-file pictures" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="was not written"):
        make_dots.main(argv)


def test_the_brightest_pixel_around_a_dot_is_its_centre_and_a_picture_with_no_dots_has_none_bright(tmp_path):
    write(tmp_path)
    centres = json.loads((tmp_path / make_dots.CENTRES_FILE).read_text(encoding="utf-8"))["train"]
    pictures = read_pictures(tmp_path / make_dots.FILES["train"][0]).astype(int)
    for picture, found in zip(pictures, centres):
        if not found:
            assert picture.max() <= make_dots.NOISE_TOP      # only background noise
            continue
        for row, column in found:
            # the brightness a dot adds is at least PEAK_RANGE[0] at its centre, far above the noise
            assert picture[row, column] >= make_dots.PEAK_RANGE[0]
            window = picture[max(0, row - 1):row + 2, max(0, column - 1):column + 2]
            assert picture[row, column] >= window.max() - make_dots.NOISE_TOP   # the centre is the top of its blob
