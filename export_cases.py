"""The adapter that `colabtool inferra-export` runs to give the viewer Inferra the dots validation pictures.

colabtool runs this file in the project's own Python, the environment that `uv sync --extra local` makes in this
repository, so it may import data.py and the packages it needs. A dots picture has a label, its number of dots, and
the real centre of every dot, which make_dots.py keeps in centres.json, so each picture gets one point at each dot
centre, with the class "dot". Inferra lists at most 500 pictures in a project, so the adapter gives the first
PER_COUNT validation pictures of each number of dots, in the order of the item ids it is asked for. A picture with no
dots has no points. A project replaces this file with its own.

Reads: the item ids the export asks for (train/<n>), and the dots training file and its centres through data.py;
colabtool sets ARTIFACT_ROOT to the export's artifacts folder, so paths.py finds the data.
Writes or returns: one mapping per picture with item, dataset, name, points and pixels (a 28 by 28 array of bytes).
Used by: colabtool inferra-export --adapter export_cases.py, and tests/test_export_cases.py.
"""
import numpy

import data
import paths

POINTS = "pixel-centre"   # the points count from the centre of the top-left pixel, the rule of Inferra's contract
PER_COUNT = 6             # the pictures given of each number of dots: 60 in all, well under Inferra's 500


def cases(names, data_dir=None):
    """Yields one picture for each of the first PER_COUNT items of every number of dots among `names`.

    Args:
        names: the item ids the export asks for, such as "train/1000"; an item of the test file is never given.
        data_dir: the folder of the datasets, <artifacts>/data unless a test gives another.

    Each point is (x, y, "dot"), x being the dot's column and y its row, as the data's centres give them.
    """
    data_dir = data_dir or paths.data_dir()
    labels, pixels, side = data.dots_pixels(data_dir)
    centres = data.dots_centres(data_dir)
    given = {}
    for name in names:
        part, _, number = name.partition("/")
        if part != "train" or not number.isdigit():
            continue                                   # validation items come from the training file only
        index = int(number)
        count = int(labels[index])
        if given.get(count, 0) == PER_COUNT:
            continue
        given[count] = given.get(count, 0) + 1
        picture = numpy.frombuffer(pixels, dtype=numpy.uint8, count=side * side, offset=index * side * side)
        yield {"item": name, "dataset": data.DOTS_NAME, "name": f"dots-{count}-{part}-{index}",
               "points": [(column, row, "dot") for row, column in centres[index]],
               "pixels": picture.reshape(side, side)}
