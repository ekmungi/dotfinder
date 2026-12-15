"""Compares the dots a model finds with the true dots of a picture: which finds are right, and how many dots are found.

A find is a peak of the model's map with a height of at least FOUND_FROM. A find is right when it lies at most REACH
pixels from a true centre. Finds and true centres are paired one to one, so a dot that is found twice counts as one
right find and one wrong one, and the pairing forms as many pairs as possible.

Reads: a model with a method peaks(), batches of pictures, and the true centres that data.py keeps with the pictures.
Writes or returns: the finds of a batch, and for each picture a small record {"centres", "finds", "right"} that is
saved with the picture's answer. Nothing is written to disk here.
Used by: trainformat.py and evaluation.py (the saved answers of a run), models.py (the finds a viewer shows), data.py
(the true dots beside them), export_cases.py, scoring.py (the dot measures) and tests/test_dotmatch.py.
"""
import numpy as np
import torch
from torch.utils.data import Subset

DOT_CLASS = "dot"  # the class name of a dot, in the saved answers and truths and in Inferra
FOUND_FROM = 0.5   # a peak of at least this height is a find; the map's values lie between 0 and 1
REACH = 2.0        # a find this many pixels or fewer from a true centre is right: half the smallest gap of two dots


def finds(model, pictures):
    """Returns the finds of a batch: for each picture a list of [row, column, height], in reading order.

    `pictures` has the shape (batch, 1, height, width). Returns None for a model without a map of peaks, such as the
    plain baseline, because such a model says how many dots there are and not where they are.
    """
    if not hasattr(model, "peaks"):
        return None
    with torch.no_grad():  # looking for finds needs no gradients, which saves memory and time
        maps = model.peaks(pictures)[:, 0].cpu()
    found = [[] for _ in range(len(maps))]
    for picture, row, column in (maps >= FOUND_FROM).nonzero().tolist():
        found[picture].append([row, column, round(float(maps[picture, row, column]), 4)])
    return found


def pairs(found, centres):
    """Returns the number of right finds of one picture: the most pairs of a find and a true centre within REACH.

    `found` is a list of [row, column, ...] and `centres` a list of [row, column]. Each find and each centre is used
    once at most.
    """
    if not found or not centres:
        return 0
    from scipy.sparse import csr_matrix   # imported here, so reading a model's finds works without SciPy
    from scipy.sparse.csgraph import maximum_bipartite_matching

    # 1. The distance between every find and every true centre, and which of them are close enough to be a pair
    spots = np.array([find[:2] for find in found], dtype=float)
    gaps = np.sqrt(((spots[:, None] - np.array(centres, dtype=float)[None]) ** 2).sum(-1))
    # 2. The largest one-to-one pairing; a find without a partner is marked -1
    partner = maximum_bipartite_matching(csr_matrix(gaps <= REACH), perm_type="column")
    return int((partner >= 0).sum())


def record(found, centres):
    """Returns what is saved for one picture: its true centres, the model's finds and the number of right finds."""
    return {"centres": [[int(row), int(column)] for row, column in centres], "finds": found,
            "right": pairs(found, centres)}


def centres_at(pictures, positions):
    """Returns the true centres of the pictures at `positions` of a dataset, or None when it keeps no centres.

    A Subset is followed back to the dataset it was taken from, whose attribute `centres` holds one list per picture.
    """
    positions = list(positions)
    while isinstance(pictures, Subset):
        positions = [pictures.indices[position] for position in positions]
        pictures = pictures.dataset
    centres = getattr(pictures, "centres", None)
    return None if centres is None else [centres[position] for position in positions]
