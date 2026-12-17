"""Tests of export_model.py: the kept weights are loaded, a picture is prepared as the evaluation prepares it, and the dots are
the ones the dot measures count, for every dot network and through the module that becomes the ONNX file."""
import numpy
import pytest
import torch
from PIL import Image

import augment
import dotmatch
import export_model
import models

DOT_MODELS = [name for name in models.MODEL_NAMES if name != "mlp"]


def _weights(folder, name):
    """Writes the weights of a new model whose map is high in many places, and returns the model and the file."""
    torch.manual_seed(0)
    model = models.build_model(name).eval()
    if hasattr(model, "conv3"):
        torch.nn.init.constant_(model.conv3.bias, 1.0)     # an untrained map lies near 0, where nothing counts as a dot
    torch.save(model.state_dict(), folder / "best.pt")
    return model, folder / "best.pt"


def _picture(height=28, width=28):
    """A grey picture as an RGB array of bytes, the form in which Inferra gives a picture to a model."""
    grey = numpy.random.default_rng(1).integers(0, 256, (height, width), dtype=numpy.uint8)
    return numpy.repeat(grey[..., None], 3, axis=2)


@pytest.mark.parametrize("name", DOT_MODELS)
def test_the_dots_are_the_finds_the_measures_count(tmp_path, name):
    original, file = _weights(tmp_path, name)
    image = _picture()
    (wanted,) = dotmatch.finds(original, augment.build_transform(False)(Image.fromarray(image[..., 0]))[None])
    found = export_model.detect(export_model.load(str(file), name), image)
    assert wanted and [[one["y"], one["x"], one["score"]] for one in found] == [pytest.approx(one, abs=1e-3) for one in wanted]
    assert {one["cls"] for one in found} == set(export_model.CARD["classes"])


@pytest.mark.parametrize("name", DOT_MODELS)
def test_the_module_for_the_onnx_file_gives_the_same_dots_at_another_size(tmp_path, name):
    _original, file = _weights(tmp_path, name)
    model, image = export_model.load(str(file), name), _picture(40, 52)
    values = (image.transpose(2, 0, 1)[None].astype(numpy.float32) / 255 - export_model.MEAN) / export_model.STD
    peaks = export_model.network(model)(torch.from_numpy(values.astype(numpy.float32))).detach()
    assert peaks.shape == (1, 1, 40, 52)
    places = (peaks[0, 0] >= export_model.ONNX["decode"][0]["threshold"]).nonzero().tolist()
    assert places == [[one["y"], one["x"]] for one in export_model.detect(model, image)]


def test_the_baseline_without_a_map_is_refused(tmp_path):
    _model, file = _weights(tmp_path, "mlp")
    with pytest.raises(ValueError, match="no map of dot centres"):
        export_model.load(str(file), "mlp")


def test_the_mean_and_the_spread_are_those_of_the_evaluation():
    assert (export_model.MEAN, export_model.STD) == (augment.PIXEL_MEAN, augment.PIXEL_STD)
