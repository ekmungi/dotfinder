"""Says how Dotfinder's trained model is loaded and which dots it finds in one picture, so that the viewer Inferra can run it.

`colabtool inferra-model` reads this file when it packages the model a training run kept. The dot network gives a map as high and
as wide as the picture, so both ways fit it: `--way onnx` (one network file, which Inferra runs itself) and `--way python` (this
file with models.py and dotmatch.py, which needs PyTorch where Inferra runs). The baseline "mlp" has no map and fits neither.

The dots are the finds that the dot measures count (dotmatch.finds), so Inferra shows what the score judged. The ONNX file gives
the map after the network has picked its own peaks: the models differ in the window they pick in and in the values they compare
(models.Net.peaks), and Inferra's own search for peaks, with one fixed window, would not repeat that.

Reads: the weights file it is given. Writes or returns: the model; the dots it finds in one picture.
Used by: colabtool inferra-model, the packaged model in Inferra, and tests/test_export_model.py.
"""
import torch

import dotmatch
import models

CARD = {"classes": [dotmatch.DOT_CLASS], "count_label": "Dots"}      # what Inferra shows: one kind of object, and its number
MEAN, STD = 0.1307, 0.3081       # as in augment.py, which is not imported because it needs torchvision; a test compares them
# How Inferra prepares a picture for the ONNX network and reads its map. Every value that is not a peak is already 0, so
# min_distance is 1, the smallest one, and the threshold is the height from which the dot measures count a peak.
ONNX = {"mean": [MEAN] * 3, "std": [STD] * 3,
        "decode": [{"class": dotmatch.DOT_CLASS, "channel": 0, "decoding": "centre_map", "min_distance": 1,
                    "threshold": dotmatch.FOUND_FROM}]}


class PeakMap(torch.nn.Module):
    """The map of picked peaks for a colour picture: the network reads one grey channel, and Inferra gives three equal ones."""

    def __init__(self, model):
        """Keeps the trained dot network."""
        super().__init__()
        self.model = model

    def forward(self, picture):
        """Returns the peaks (1, 1, height, width) of a prepared picture (1, 3, height, width); all other values are 0."""
        return self.model.peaks(picture[:, :1])


def load(weights, architecture, device="cpu"):
    """Returns the dot network of a run with its kept weights, ready to predict.

    Args:
        weights: the path of best.pt or final.pt, which holds the weights only.
        architecture: the model's name as the run recorded it, one of models.MODEL_NAMES; it decides how peaks are picked.
        device: "cpu" or "cuda".
    Raises:
        ValueError: for a model without a map of dots, and for an unknown name.
    """
    model = models.build_model(architecture)
    if not hasattr(model, "peaks"):
        raise ValueError(f"the model {architecture!r} gives no map of dot centres, so it has no dots to show")
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model.to(device).eval()


def network(model):
    """Returns the module that becomes the ONNX file."""
    return PeakMap(model)


def detect(model, image):
    """Returns the dots the model finds in one picture.

    Args:
        model: what load() returned.
        image: the picture as an array of bytes, height by width by 3 (red, green, blue), of any size.
    Returns:
        A list of {"x", "y", "cls", "score"}, with x and y in pixels from the centre of the top-left pixel.
    """
    grey = torch.tensor(image[..., 0], dtype=torch.float32) / 255      # the three colours of a grey picture are equal
    batch = ((grey - MEAN) / STD)[None, None].to(next(model.parameters()).device)
    return model.answers(batch)[0]["objects"]
