"""Generates the project's dataset on this computer: small grey pictures that each hold zero to nine bright dots.

The dataset is invented, so that the whole workflow can be tried without any real data. Each picture is 28 by 28
pixels with a faintly noisy dark background. A dot is a soft bright blob whose brightest pixel is its centre. A
picture's label is the number of dots it holds, and the centres are kept beside the pictures as the ground truth of
where each dot is. The pictures and labels are written in the IDX format with the file names that MNIST made common,
so data.py reads them with a few lines of standard Python and the tests can build tiny stand-ins the same way.

The same seed always gives the same files, byte for byte. The command writes a dataset once: it refuses a raw/
folder that already holds a file, because the dataset's source note records a checksum of every file.

Reads: the command line (the number of pictures in the training file and in the test file, the seed, and the
artifacts folder, which defaults to paths.artifact_root()).
Writes or returns: <artifacts>/data/dots/raw/ with train-images-idx3-ubyte.gz, train-labels-idx1-ubyte.gz,
t10k-images-idx3-ubyte.gz, t10k-labels-idx1-ubyte.gz and centres.json; prints the number of pictures written; exit
code 0 when the files were written.
Used by: a person or Claude once, before the dataset is recorded and split (`python make_dots.py`), and
tests/test_make_dots.py.
"""
import argparse
import gzip
import json
import struct
import sys

import numpy as np

import paths

DOTS_NAME = "dots"          # the dataset folder under the artifacts' data/
SIDE = 28                   # every picture is SIDE by SIDE pixels
MAX_DOTS = 9                # a picture holds 0 to MAX_DOTS dots, so there are ten classes
MARGIN = 3                  # a centre keeps this many pixels from every edge, so no dot is cut off
GAP = 4                     # two centres differ by at least this many pixels in a row or in a column
NOISE_TOP = 40              # the background is noise from 0 to this brightness
PEAK_RANGE = (100, 225)     # the brightness a dot adds at its centre is drawn from this range
IMAGE_MARKER = 0x00000803   # the first four bytes of an IDX file of bytes in three dimensions
LABEL_MARKER = 0x00000801   # the first four bytes of an IDX file of bytes in one dimension
FILES = {"train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
         "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")}
CENTRES_FILE = "centres.json"


def draw_centres(count, rng):
    """Returns `count` dot centres as (row, column) pairs that keep the margin and the gap.

    A candidate centre is drawn again until it is far enough from the centres already chosen.
    """
    centres = []
    while len(centres) < count:
        row, column = (int(value) for value in rng.integers(MARGIN, SIDE - MARGIN, 2))
        if all(max(abs(row - r), abs(column - c)) >= GAP for r, c in centres):
            centres.append((row, column))
    return centres


def draw_picture(centres, rng):
    """Returns one picture as a SIDE by SIDE array of bytes: background noise plus one soft blob per centre."""
    rows, columns = np.mgrid[0:SIDE, 0:SIDE]
    picture = rng.integers(0, NOISE_TOP + 1, (SIDE, SIDE)).astype(np.float64)
    for row, column in centres:
        # A blob falls off with the squared distance from its centre, so the centre is its brightest pixel.
        peak = int(rng.integers(PEAK_RANGE[0], PEAK_RANGE[1] + 1))
        picture += peak * np.exp(-((rows - row) ** 2 + (columns - column) ** 2) / 2.0)
    return np.clip(picture, 0, 255).astype(np.uint8)


def make_part(size, seed):
    """Returns (pictures, labels, centres) for `size` pictures drawn with `seed`.

    The classes take turns, so every number of dots from 0 to MAX_DOTS appears equally often. `pictures` has the
    shape (size, SIDE, SIDE), `labels` holds each picture's number of dots, and `centres` holds each picture's list
    of [row, column] pairs.
    """
    rng = np.random.default_rng(seed)
    pictures = np.zeros((size, SIDE, SIDE), np.uint8)
    labels = np.zeros(size, np.uint8)
    centres = []
    for number in range(size):
        count = number % (MAX_DOTS + 1)
        chosen = draw_centres(count, rng)
        pictures[number] = draw_picture(chosen, rng)
        labels[number] = count
        centres.append([list(pair) for pair in chosen])
    return pictures, labels, centres


def _write_gzip(path, content):
    """Writes `content` gzipped to `path` with no time stamp inside, so the same content gives the same bytes."""
    with open(path, "wb") as handle, gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as packed:
        packed.write(content)


def write_dataset(raw, train_size, test_size, seed):
    """Writes the four IDX files and centres.json into the folder `raw`; returns the paths written.

    The training file is drawn with `seed` and the test file with `seed + 1`, so no picture of one is drawn again
    for the other. Raises FileExistsError when `raw` already holds a file.
    """
    # 1. Refuse to write into a folder that holds files, because a recorded dataset never changes
    raw.mkdir(parents=True, exist_ok=True)
    if any(raw.iterdir()):
        raise FileExistsError(f"{raw} already holds files. A recorded dataset never changes: write a new dataset "
                              f"folder, or empty this one first.")
    written, all_centres = [], {}
    # 2. One part at a time: draw it, then write its pictures and its labels
    for offset, (part, size) in enumerate((("train", train_size), ("test", test_size))):
        pictures, labels, centres = make_part(size, seed + offset)
        image_name, label_name = FILES[part]
        _write_gzip(raw / image_name, struct.pack(">IIII", IMAGE_MARKER, size, SIDE, SIDE) + pictures.tobytes())
        _write_gzip(raw / label_name, struct.pack(">II", LABEL_MARKER, size) + labels.tobytes())
        all_centres[part] = centres
        written += [raw / image_name, raw / label_name]
    # 3. The centres of both parts in one file, as the ground truth of where each dot is
    (raw / CENTRES_FILE).write_text(json.dumps(all_centres, separators=(",", ":")), encoding="utf-8")
    return written + [raw / CENTRES_FILE]


def parse_args(argv=None):
    """Parses the command line of make_dots.py."""
    parser = argparse.ArgumentParser(description="Generate the dot pictures into the artifacts folder, once.")
    parser.add_argument("--train", type=int, default=6000, help="pictures in the training file")
    parser.add_argument("--test", type=int, default=1000, help="pictures in the test file")
    parser.add_argument("--seed", type=int, default=0, help="the seed of the draw")
    parser.add_argument("--artifact-root", default=None, help="defaults to paths.artifact_root()")
    return parser.parse_args(argv)


def main(argv=None):
    """Writes the dataset and prints what was written; returns 0. Raises SystemExit with the reason when it cannot."""
    args = parse_args(argv)
    raw = paths.raw_dir(DOTS_NAME, args.artifact_root)
    try:
        written = write_dataset(raw, args.train, args.test, args.seed)
    except (FileExistsError, OSError) as problem:
        raise SystemExit(f"The dataset was not written: {problem}") from problem
    print(f"Wrote {args.train} training-file pictures and {args.test} test-file pictures as {len(written)} files "
          f"in {raw}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
