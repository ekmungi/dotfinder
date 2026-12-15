"""Tests for models.py and quicktrain.py; skipped when torch is not installed."""
import pytest

torch = pytest.importorskip("torch")

import dotmatch  # noqa: E402
import models  # noqa: E402  (imported after the torch check on purpose)
import quicktrain  # noqa: E402
import runanswers  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def test_cnn_and_mlp_produce_ten_count_scores_per_picture():
    batch = torch.zeros(4, 1, 28, 28)
    for name in models.MODEL_NAMES:
        assert models.build_model(name)(batch).shape == (4, 10)


def test_parameter_counts_match_the_docstrings():
    assert parameter_count(models.Net()) == 2_498
    assert parameter_count(models.MLP()) == 235_146


def test_the_wide_mlp_from_the_second_script_has_the_expected_size_and_output():
    import models_extra

    model = models_extra.WideMLP()
    assert parameter_count(model) == 936_330
    assert model(torch.zeros(2, 1, 28, 28)).shape == (2, 10)


def test_the_cnn_scores_are_highest_for_the_count_nearest_the_sum_of_its_peaks():
    net = models.Net()
    batch = torch.rand(3, 1, 28, 28)
    total = net.peaks(batch).sum((1, 2, 3))
    scores = net(batch)
    assert scores.shape == (3, 10)
    assert torch.equal(scores.argmax(1), total.round().clamp(0, models.CLASSES - 1).long())


def test_the_heatmap_has_the_height_and_width_of_the_input_with_values_between_0_and_1():
    net = models.Net()
    heat = net.heatmap(torch.randn(2, 1, 28, 28))
    assert heat.shape == (2, 1, 28, 28)
    assert heat.min().item() >= 0.0 and heat.max().item() <= 1.0


def test_the_heatmap_works_on_a_larger_picture_because_the_network_is_fully_convolutional():
    net = models.Net()
    assert net.heatmap(torch.zeros(1, 1, 40, 40)).shape == (1, 1, 40, 40)
    assert net.peaks(torch.zeros(1, 1, 40, 40)).shape == (1, 1, 40, 40)


def test_peaks_are_zero_wherever_the_map_value_is_not_the_largest_in_its_window():
    net = models.Net()
    batch = torch.rand(2, 1, 28, 28)
    heat, peaks = net.heatmap(batch), net.peaks(batch)
    window_max = torch.nn.functional.max_pool2d(heat, models.PEAK_WINDOW, stride=1, padding=models.PEAK_WINDOW // 2)
    assert torch.all(peaks[heat != window_max] == 0)
    assert torch.equal(peaks[heat == window_max], heat[heat == window_max])


def test_build_model_rejects_an_unknown_name():
    with pytest.raises(ValueError):
        models.build_model("transformer")


def make_dataset(size=64):
    """Two linearly separable classes in a 1x28x28 shape, so a few steps are enough to learn them."""
    torch.manual_seed(0)
    labels = torch.arange(size) % 2
    images = torch.randn(size, 1, 28, 28) * 0.1
    images[labels == 1] += 1.0
    return TensorDataset(images, labels)


def test_train_steps_lowers_the_loss_and_returns_one_loss_per_step():
    loader = DataLoader(make_dataset(), batch_size=16)
    losses = quicktrain.train_steps(models.MLP(), loader, steps=30, device="cpu")
    assert len(losses) == 30
    assert losses[-1] < losses[0]


def test_accuracy_is_high_after_training_on_separable_data():
    data = make_dataset()
    loader = DataLoader(data, batch_size=16)
    model = models.MLP()
    quicktrain.train_steps(model, loader, steps=40, device="cpu")
    assert quicktrain.accuracy(model, loader, "cpu") > 0.9


def test_subset_loader_has_the_requested_size_and_repeats_with_the_same_seed():
    data = make_dataset(64)
    first = [y.tolist() for _, y in quicktrain.subset_loader(data, 20, 5, seed=1)]
    again = [y.tolist() for _, y in quicktrain.subset_loader(data, 20, 5, seed=1)]
    assert sum(len(batch) for batch in first) == 20
    assert first == again


def test_evaluate_returns_loss_and_accuracy_and_leaves_the_model_in_train_mode():
    loader = DataLoader(make_dataset(), batch_size=16)
    model = models.MLP()
    loss, acc = quicktrain.evaluate(model, loader, "cpu")
    assert loss > 0 and 0.0 <= acc <= 1.0
    assert model.training


def test_the_narrow_window_keeps_a_dot_beside_a_wide_neighbour():
    # Two dots 4 pixels apart: the edge of the right one, 2 pixels from the left one, is a little higher than the left
    # one's own centre, so the wide window drops the left dot and the narrow window keeps it.
    heat = torch.zeros(1, 1, 28, 28)
    heat[0, 0, 10, 10], heat[0, 0, 10, 12], heat[0, 0, 10, 13], heat[0, 0, 10, 14] = 0.5, 0.75, 0.875, 1.0
    kept = {}
    for name in ("cnn", "cnn-w3"):
        net = models.build_model(name)
        net.heatmap = lambda pictures: heat
        kept[name] = [tuple(spot) for spot in net.peaks(heat)[0, 0].nonzero().tolist()]
    assert kept == {"cnn": [(10, 14)], "cnn-w3": [(10, 10), (10, 14)]}


def test_comparing_the_raw_values_finds_a_dot_once_where_the_map_is_full():
    # Two neighbouring pixels of one dot: their raw values differ, but both are so large that the map shows 1.0 for both.
    raw = torch.full((1, 1, 28, 28), -10.0)
    raw[0, 0, 10, 10], raw[0, 0, 10, 11], raw[0, 0, 20, 20] = 25.0, 20.0, 1.0
    assert torch.sigmoid(raw)[0, 0, 10, 10] == torch.sigmoid(raw)[0, 0, 10, 11] == 1.0
    kept = {}
    for name in ("cnn-w3", "cnn-w3-raw"):
        net = models.build_model(name)
        net.raw = lambda pictures: raw
        kept[name] = [tuple(spot) for spot in (net.peaks(raw)[0, 0] >= 0.5).nonzero().tolist()]
    assert kept == {"cnn-w3": [(10, 10), (10, 11), (20, 20)], "cnn-w3-raw": [(10, 10), (20, 20)]}


def test_the_raw_comparison_adds_no_weights_and_keeps_the_heights_of_the_map():
    old, new = models.build_model("cnn-w3"), models.build_model("cnn-w3-raw")
    new.load_state_dict(old.state_dict())   # fails when the two models do not hold the same weights
    pictures = torch.rand(4, 1, 28, 28)
    assert torch.equal(old.heatmap(pictures), new.heatmap(pictures))
    kept = new.peaks(pictures)
    assert torch.equal(kept[kept > 0], new.heatmap(pictures)[kept > 0])


def test_the_answers_are_the_finds_that_the_dot_measures_count():
    torch.manual_seed(0)
    network = models.build_model("cnn-w3")
    with torch.no_grad():
        network.conv3.bias.fill_(2.0)          # an untrained map far above 0.5, so that it holds peaks to find
    pictures = torch.rand(3, 1, 28, 28)
    found = dotmatch.finds(network, pictures)
    answers = runanswers.given(network, pictures)
    assert [[(o["y"], o["x"], o["score"], o["cls"]) for o in answer["objects"]] for answer in answers] == [
        [(row, column, height, "dot") for row, column, height in finds] for finds in found]
    assert sum(len(finds) for finds in found) > 0


def test_the_baseline_gives_no_answers_because_it_has_no_map():
    assert runanswers.given(models.build_model("mlp"), torch.rand(2, 1, 28, 28)) is None
