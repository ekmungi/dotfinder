"""Data helpers: the dots item list and its parts for the split, and the dots pictures in whichever mode their note gives.

The dots are one dataset folder under the artifacts folder's data/, written once by make_dots.py. raw/ holds the four
gzipped IDX files and centres.json exactly as that script wrote them, which is what source.md records; prepare_dots
decompresses the IDX files into prepared/dots/raw and copies centres.json beside them. Nothing here downloads on its
own: the data store checks every file against the note first. The training pictures and the test pictures have
separate loaders, so the training script can load the first without any path to the second. dots_items and
choose_parts give make_split.py the item list and each item's part; a project with its own dataset replaces those two.
An item's digest is a checksum of its content: here the SHA-256 of its pixels, and for an item that is a whole file
the SHA-256 that the dataset's source.md records for the file may serve, so no file has to be read again. A
picture's label is the number of dots in it, and dots_centres gives where each dot is.

Reads: the dots dataset folder through datastore.py, the training and validation part files of a split, and the
limits and seed passed by the caller.
Writes or returns: the dots item list and its parts, the training pictures, the test pictures, the number of pictures
in a part, the dot centres of a part, and the split's training and validation parts as rows and as subsets of the
training pictures, cut to any limit; prepare_dots writes the decompressed copy into the dataset's prepared/.
Used by: make_split.py (the item list and the parts), train.py and both notebooks (the training pictures and the
split's two parts), evaluation.py (the pictures of both files), export_cases.py (the pixels and the centres), and
tests/test_data_split.py, test_train_split.py, test_data_augment.py, test_data_modes.py, test_export_cases.py and
test_evaluation.py.
"""
import gzip
import hashlib
import random
import shutil
import json
import struct

import torch
from PIL import Image
from torch.utils.data import Dataset, Subset

import augment
import datastore
import dotmatch
import paths
import rundata
import sourcenote
import splitfolder
import splitting

# The dataset folder name, the same as make_dots.DOTS_NAME; the prepared copy is <prepared>/dots/raw.
DOTS_NAME = "dots"
# The file that make_dots.py writes beside the IDX files: the centre of every dot of both parts.
CENTRES_FILE = "centres.json"
# The unpacked label file of each part; its header holds the number of pictures in that part.
LABEL_FILES = {"train": "train-labels-idx1-ubyte", "test": "t10k-labels-idx1-ubyte"}
LABEL_MARKER = 0x00000801  # the first four bytes of an IDX label file: whole numbers of one byte, in one dimension
# The unpacked image file of each part; its header holds the number of pictures, rows and columns.
IMAGE_FILES = {"train": "train-images-idx3-ubyte", "test": "t10k-images-idx3-ubyte"}
IMAGE_MARKER = 0x00000803  # the first four bytes of an IDX image file: bytes in three dimensions
# The split of the dots: the test file is the test part, fixed, and the training file is drawn into training and
# validation by these numbers of pictures, with this seed. Each picture is its own unit, because the generator does
# not say which source a picture comes from.
DOTS_COUNTS = {"training": 5000, "validation": 1000}
DOTS_SEED = 0
# The project's word for what a unit is, such as "plate" or "micrograph", which a run records for a part whose items
# all have a unit in the split. A part with an item whose unit is unknown says UNITS_UNKNOWN; every dots part does.
UNIT_KIND = "source image"
UNITS_UNKNOWN = "cannot be identified"


def prepare_dots(raw, prepared):
    """Builds the folder the loaders read, <prepared>/dots/raw, from the files in `raw`.

    A .gz file is decompressed under its own name without the suffix; any other file, such as centres.json, is copied
    as it is. Called by the data store whenever prepared/ is empty, so it is rebuilt from raw/ and never
    recorded in the source note.
    """
    target = prepared / DOTS_NAME / "raw"
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(p for p in raw.rglob("*") if p.is_file()):
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as source, open(target / path.stem, "wb") as handle:
                shutil.copyfileobj(source, handle)
        else:
            shutil.copy2(path, target / path.name)


def _dots_root(data_dir, work_dir, mode, on_colab):
    """Returns the prepared folder, the parent of dots/raw, after the data store has checked and prepared the dataset.

    The note's mode says who fills raw/: in fetch mode the data store downloads the note's links, in store mode a
    person has put the files there. `mode` is only what the caller believes; a disagreement with the note stops the
    run (datastore.ModeDisagreement), and a dataset with no note is refused. `on_colab` defaults to asking
    the machine, so a Colab run works on its own disk without being told to.
    """
    found = datastore.resolve(DOTS_NAME, mode, data_dir, work_dir or paths.work_data_dir(),
                              prepare=prepare_dots, on_colab=on_colab)
    return found.prepared


class IdxPictures(Dataset):
    """One part ("train" or "test") of the unpacked IDX files as a map-style dataset of grey pictures.

    Item n is (the picture as a PIL image in mode "L", or the transform applied to it; its label as an int), the
    same pair torchvision's own datasets give, so the training script and the notebooks need nothing else. `targets`
    holds every label as one tensor and `data` holds every picture as one uint8 tensor of shape (pictures, side, side).
    `centres` holds the true dot centres of every picture as lists of [row, column], or None without a centres.json.
    """

    def __init__(self, raw, part, transform=None):
        """Reads one part from the folder `raw`; raises ValueError naming the file when its labels and pictures disagree."""
        self.labels, self.pixels, self.size = _read_part(raw, part)
        self.side = int(self.size ** 0.5)
        self.transform = transform
        centres = raw / CENTRES_FILE
        self.centres = json.loads(centres.read_text(encoding="utf-8"))[part] if centres.is_file() else None
        self.targets = torch.tensor(list(self.labels), dtype=torch.long)
        self.data = (torch.frombuffer(bytearray(self.pixels), dtype=torch.uint8).reshape(-1, self.side, self.side)
                     if self.pixels else torch.zeros((0, self.side, self.side), dtype=torch.uint8))

    def __len__(self):
        """Returns the number of pictures in the part."""
        return len(self.labels)

    def __getitem__(self, index):
        """Returns (picture or transformed picture, label) of picture `index`; raises IndexError past the end."""
        if not 0 <= index < len(self.labels):
            raise IndexError(f"picture {index} is not in a part of {len(self.labels)} pictures")
        picture = Image.frombytes("L", (self.side, self.side), self.pixels[index * self.size:(index + 1) * self.size])
        if self.transform is not None:
            picture = self.transform(picture)
        return picture, int(self.labels[index])

    def truths(self, position):
        """Returns the true dots of picture `position` as runtruths.py reads them, or None without a centres.json.

        A dot's x is its column and its y its row. `distance` is how many pixels a find may lie from a true centre.
        """
        if self.centres is None:
            return None
        return {"objects": [{"x": column, "y": row, "cls": dotmatch.DOT_CLASS} for row, column in self.centres[position]],
                "distance": dotmatch.REACH}


def _raw_folder(data_dir, work_dir, mode, on_colab):
    """Returns the prepared folder holding the unpacked files, <prepared>/dots/raw."""
    return _dots_root(data_dir, work_dir, mode, on_colab) / DOTS_NAME / "raw"


def load_training_data(data_dir, augment_train=False, work_dir=None, mode=None, on_colab=None):
    """Returns (train_full, val_source): the training pictures, getting the files as the dataset's note says.

    val_source holds the same pictures as train_full without augmentation, so validation never sees random changes;
    split_sets takes the split's training and validation parts from them. The test pictures are not loaded here, because the
    training script must never see them.
    """
    raw = _raw_folder(data_dir, work_dir, mode, on_colab)
    return (IdxPictures(raw, "train", augment.build_transform(augment_train)),
            IdxPictures(raw, "train", augment.build_transform(False)))


def load_test_data(data_dir, work_dir=None, mode=None, on_colab=None):
    """Returns the test pictures, without augmentation; only the test script (through evaluation.py) calls this."""
    return IdxPictures(_raw_folder(data_dir, work_dir, mode, on_colab), "test", augment.build_transform(False))


def count_items(data_dir, part, work_dir=None, mode=None, on_colab=None):
    """Returns the number of pictures in the dots training or test file, "train" or "test", without opening a picture.

    The number is read from the header of the part's label file: four bytes that mark the file as labels, then the
    count as a 32-bit number. Raises ValueError for a part the dataset does not have or a file that is not a label file.
    """
    if part not in LABEL_FILES:
        raise ValueError(f"the dots dataset has the parts {sorted(LABEL_FILES)}, not {part!r}")
    path = _raw_folder(data_dir, work_dir, mode, on_colab) / LABEL_FILES[part]
    with open(path, "rb") as handle:
        marker, count = struct.unpack(">II", handle.read(8))
    if marker != LABEL_MARKER:
        raise ValueError(f"{path.name} does not start like an IDX label file")
    return count


def _idx_payload(path, marker, header_numbers):
    """Returns (the numbers of an IDX file's header after its marker, its payload bytes).

    Raises ValueError naming the file when its first four bytes are not `marker`, or when the payload is not exactly
    as long as the header says.
    """
    content = path.read_bytes()
    header_size = 4 * (1 + header_numbers)
    if len(content) < header_size or struct.unpack(">I", content[:4])[0] != marker:
        raise ValueError(f"{path.name} does not start like an IDX {'label' if marker == LABEL_MARKER else 'image'} file")
    numbers = struct.unpack(f">{header_numbers}I", content[4:header_size])
    expected = 1
    for number in numbers:
        expected *= number
    if len(content) - header_size != expected:
        raise ValueError(f"{path.name} holds {len(content) - header_size} bytes after its header, but its header "
                         f"says {expected}. Write the dataset again.")
    return numbers, content[header_size:]


def dots_items(data_dir, mode=None, work_dir=None, on_colab=None):
    """Returns the dots item list for the splitting step: one splitting.Item per picture, training file first.

    Each item's id is train/<n> or test/<n>, n counting from 0 in the file, so the id is also the picture's index in
    the IdxPictures of that file. Its unit is None, because the generator does not say which source a picture comes
    from; its classes are {"<label>": 1}, the label being the number of dots; its digest is the SHA-256 of its 784
    pixel bytes, so two pictures with the same pixels are found as exact repeats. The four files are read with
    struct, and no picture is decoded. A project whose items are whole files may use the SHA-256 that the dataset's
    source.md records for each file as its digest, so no file is read again.
    Raises ValueError naming the file when a label file and its picture file disagree on the number of pictures.
    """
    raw = _raw_folder(data_dir, work_dir, mode, on_colab)
    items = []
    for part in ("train", "test"):
        labels, pixels, size = _read_part(raw, part)
        # One item per picture, with the digest of exactly its own pixels.
        items += [splitting.Item(f"{part}/{n}", None, {str(labels[n]): 1},
                                 hashlib.sha256(pixels[n * size:(n + 1) * size]).hexdigest())
                  for n in range(len(labels))]
    return items


def _read_part(raw, part):
    """Returns (labels, pixel bytes, pixels per picture) of one part, "train" or "test", in the folder `raw`.

    The labels, then the pictures, are each checked against their own header and against each other; raises ValueError
    naming the file when they disagree on the number of pictures.
    """
    (count,), labels = _idx_payload(raw / LABEL_FILES[part], LABEL_MARKER, 1)
    (images, rows, columns), pixels = _idx_payload(raw / IMAGE_FILES[part], IMAGE_MARKER, 3)
    if images != count:
        raise ValueError(f"{IMAGE_FILES[part]} holds {images} pictures, but {LABEL_FILES[part]} holds {count} "
                         f"labels. Write the dataset again.")
    return labels, pixels, rows * columns


def dots_pixels(data_dir, part="train", mode=None, work_dir=None, on_colab=None):
    """Returns (labels, pixel bytes, side) of one dots file, getting the files as the dataset's note says.

    Picture n is pixels[n * side * side:(n + 1) * side * side], row by row, and labels[n] is its number of dots. Used
    by export_cases.py to give Inferra the validation pictures.
    """
    labels, pixels, size = _read_part(_raw_folder(data_dir, work_dir, mode, on_colab), part)
    return labels, pixels, int(size ** 0.5)


def dots_centres(data_dir, part="train", mode=None, work_dir=None, on_colab=None):
    """Returns the dot centres of one part, "train" or "test", from the prepared centres.json.

    The list holds one entry per picture, in the file's order, and each entry is a list of [row, column] pairs, empty
    for a picture with no dots. Raises ValueError for a part the dataset does not have and FileNotFoundError when the
    dataset has no centres.json.
    """
    if part not in LABEL_FILES:
        raise ValueError(f"the dots dataset has the parts {sorted(LABEL_FILES)}, not {part!r}")
    path = _raw_folder(data_dir, work_dir, mode, on_colab) / CENTRES_FILE
    return json.loads(path.read_text(encoding="utf-8"))[part]


def choose_parts(items, *, seed=DOTS_SEED, shown=frozenset(), dataset=DOTS_NAME):
    """Returns (assignment, way) for the dots items: the test file fixed as the test part.

    The items of the training file are drawn into training and validation by DOTS_COUNTS with Python's seeded
    generator, so the parts have today's sizes and not today's pictures. `shown` holds the ids of items already shown
    to a person: a shown training-file item goes to training, and a shown test item stays in the test part, marked.
    `dataset` gives the unit keys of a message. The way is "fixed". A project with its own dataset replaces this
    function and dots_items, and make_split.py calls them.
    """
    fixed = {item.id: "test" for item in items if item.id.startswith("test/")}
    assignment = splitting.around_fixed(items, fixed, dataset=dataset, seed=seed, counts=dict(DOTS_COUNTS),
                                        shown=frozenset(shown))
    return assignment, "fixed"


def unit_kind(rows):
    """Returns UNIT_KIND when a row of a part names its unit, else UNITS_UNKNOWN (see unit_keys)."""
    return UNIT_KIND if any(row.unit is not None for row in rows) else UNITS_UNKNOWN


def unit_keys(dataset, rows):
    """Returns the unit key of each of a part's rows, in order, as rundata writes them.

    A row with a unit gets the key of its unit id. When some rows name a unit and others do not, a row without one is
    a unit of its own, as the split's whole-unit check counts it, and its unit key is its item key; so a score is still
    resampled by plate. When no row names a unit, the units cannot be identified and every key is None.
    """
    if not any(row.unit is not None for row in rows):
        return (None,) * len(rows)
    return tuple(rundata.unit_key(dataset, row.unit) if row.unit is not None else rundata.item_key(dataset, row.id)
                 for row in rows)


def limited(rows, limit, seed):
    """Returns the rows of a part cut to `limit` rows by a seeded draw, kept in the file's order.

    A limit of 0, or one at or above the part's size, keeps every row, so a limit never adds a row or takes one from
    another part. Raises ValueError for a negative limit.
    """
    if limit < 0:
        raise ValueError(f"a limit of {limit} cannot be used: give 0 for the whole part, or a number of items")
    if limit == 0 or limit >= len(rows):
        return tuple(rows)
    chosen = sorted(random.Random(seed).sample(range(len(rows)), limit))
    return tuple(rows[position] for position in chosen)


def _training_file_numbers(rows, part):
    """Returns the picture numbers n of rows whose ids are train/<n>; raises ValueError with a count for any other id."""
    numbers = [int(number) for head, _, number in (row.id.partition("/") for row in rows)
               if head == "train" and number.isdigit()]
    if len(numbers) != len(rows):
        raise ValueError(f"{len(rows) - len(numbers)} items of the split's {part} part are not pictures of the "
                         f"dots training file (ids train/<n>), so this split does not fit this dataset.")
    return numbers


def split_sets(split_dir, train_full, val_source, *, train_limit=0, val_limit=0, seed=0):
    """Returns (train_set, val_set, train_rows, val_rows): the training and validation parts of a split folder.

    Only training.tsv and validation.tsv are opened, each after its checksum is checked; test.tsv never is. The
    rows are splitfolder.SplitRow objects in the file's order, and the two sets are Subsets of the training pictures
    (with random changes) and of the same pictures without them. A limit takes a seeded subset of its part for a short
    run (see `limited`). Raises splitting.SplitError when a part file was changed, and ValueError when a row is not a
    picture of the dots training file.
    """
    train_rows = limited(splitfolder.read_part(split_dir, "training"), train_limit, seed)
    val_rows = limited(splitfolder.read_part(split_dir, "validation"), val_limit, seed)
    return (Subset(train_full, _training_file_numbers(train_rows, "training")),
            Subset(val_source, _training_file_numbers(val_rows, "validation")), train_rows, val_rows)


def load_dots_raw(data_dir, work_dir=None, mode=None, on_colab=None):
    """Returns the training set as plain pictures with no transform, for showing pictures in a notebook."""
    return IdxPictures(_raw_folder(data_dir, work_dir, mode, on_colab), "train")
