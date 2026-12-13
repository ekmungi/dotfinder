"""Tests of the dot measures: the pairing of finds with true centres, the finds of a model, and the three scores.

Reads: nothing from disk except the tiny datasets that the tests write into a temporary folder.
Used by: pytest, with the rest of the suite.
"""
import json

import pytest
import torch
from torch.utils.data import Subset

import dotmatch
import models
import scoring


class SpotModel(torch.nn.Module):
    """A stand-in whose map of peaks is the picture itself, so a test decides where the finds are."""

    def peaks(self, x):
        """Returns the picture as the map of peaks."""
        return x


def row(item, truth, answer, centres, finds):
    """Returns one saved answer with its dots, as predict writes it."""
    return {"item": item, "unit": None, "groups": [], "truth": truth,
            "predictions": [{"label": answer, "confidence": 0.9}], "dots": dotmatch.record(finds, centres)}


def test_a_find_within_two_pixels_is_right_and_one_further_away_is_not():
    assert dotmatch.pairs([[5, 5, 0.9]], [[5, 7]]) == 1
    assert dotmatch.pairs([[5, 5, 0.9]], [[6, 6]]) == 1
    assert dotmatch.pairs([[5, 5, 0.9]], [[5, 8]]) == 0
    assert dotmatch.pairs([[5, 5, 0.9]], [[7, 6]]) == 0   # the distance is the square root of 5, about 2.24


def test_each_true_dot_is_found_only_once():
    assert dotmatch.pairs([[5, 5, 0.9], [5, 6, 0.8]], [[5, 5]]) == 1


def test_the_pairing_forms_as_many_pairs_as_possible():
    # The first find lies near both dots and the second near the left dot only, so pairing the first find with its
    # nearest dot, the left one, would leave the second find without a partner.
    assert dotmatch.pairs([[10, 11, 0.9], [10, 8, 0.9]], [[10, 10], [10, 13]]) == 2


def test_no_finds_or_no_dots_give_no_pairs():
    assert dotmatch.pairs([], [[5, 5]]) == 0
    assert dotmatch.pairs([[5, 5, 0.9]], []) == 0


def test_finds_are_the_peaks_of_at_least_half_height():
    pictures = torch.zeros(2, 1, 28, 28)
    pictures[0, 0, 3, 4] = 0.5
    pictures[0, 0, 9, 9] = 0.49
    pictures[0, 0, 20, 21] = 1.0
    assert dotmatch.finds(SpotModel(), pictures) == [[[3, 4, 0.5], [20, 21, 1.0]], []]


def test_a_model_without_a_map_has_no_finds():
    assert dotmatch.finds(models.build_model("mlp"), torch.zeros(1, 1, 28, 28)) is None


def test_the_scores_equal_the_numbers_worked_out_by_hand():
    # Picture a: two dots, both found. Picture b: two dots, one found and one invented, so its count is right.
    # Picture c: no dot, one invented. Together 4 dots, 5 finds, 3 of them right.
    rows = [row("a", 2, 2, [[5, 5], [10, 10]], [[5, 5, 1.0], [10, 11, 1.0]]),
            row("b", 2, 2, [[5, 5], [10, 10]], [[5, 5, 1.0], [20, 20, 1.0]]),
            row("c", 0, 1, [], [[3, 3, 1.0]])]
    found = {(r["name"], r["group"]): r for r in scoring.results(rows, role="validation", model="model", groups=[],
                                                                  unit_kind="picture", seed=0)}
    assert found[("dot_recall", "all")]["value"] == pytest.approx(3 / 4)
    assert found[("dot_precision", "all")]["value"] == pytest.approx(3 / 5)
    assert found[("dot_f1", "all")]["value"] == pytest.approx(2 * 3 / (5 + 4))
    assert found[("accuracy", "all")]["value"] == pytest.approx(2 / 3)
    assert found[("dot_f1", "all")]["items"] == 3


def test_rows_without_dots_keep_the_old_measures_only():
    rows = [{"item": "a", "unit": None, "groups": [], "truth": 1, "predictions": [{"label": 1, "confidence": 0.9}]}]
    names = {r["name"] for r in scoring.results(rows, role="validation", model="model", groups=[],
                                                unit_kind="picture", seed=0)}
    assert names == {"accuracy", "macro_f1", "recall"}


def test_the_mean_over_models_covers_the_dot_measures():
    good = [row("a", 1, 1, [[5, 5]], [[5, 5, 1.0]]), row("b", 1, 1, [[6, 6]], [[6, 6, 1.0]])]
    bad = [row("a", 1, 0, [[5, 5]], []), row("b", 1, 1, [[6, 6]], [[6, 6, 1.0]])]
    found = {r["name"]: r for r in scoring.mean_results({"one": good, "two": bad}, role="validation", groups=[],
                                                        unit_kind="picture", seed=0)}
    assert found["dot_recall"]["value"] == pytest.approx(0.75)
    assert (found["dot_recall"]["lowest"], found["dot_recall"]["highest"]) == (0.5, 1.0)


def test_centres_follow_a_subset_back_to_the_picture():
    class Pictures(torch.utils.data.Dataset):
        """Three pictures with one centre list each."""
        centres = [[[1, 1]], [[2, 2]], [[3, 3]]]

        def __len__(self):
            return 3

    assert dotmatch.centres_at(Subset(Pictures(), [2, 0]), [0, 1]) == [[[3, 3]], [[1, 1]]]
    assert dotmatch.centres_at(Pictures(), [1]) == [[[2, 2]]]


def test_a_dataset_without_centres_has_none():
    assert dotmatch.centres_at(Subset([10, 20], [1]), [0]) is None


def test_a_saved_record_can_be_written_as_json():
    saved = dotmatch.record([[3, 4, 0.5]], [(3, 4)])
    assert json.loads(json.dumps(saved)) == {"centres": [[3, 4]], "finds": [[3, 4, 0.5]], "right": 1}
