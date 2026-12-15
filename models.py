"""Model definitions shared by train.py and the notebook: a small network that marks dot centres, and a plain baseline.

Both models answer the same question for a picture: how many dots does it hold, from 0 to 9? The dot network answers
it by finding the dots. It turns the picture into a map of the same size, in which a value near 1 marks a dot centre,
keeps only the peaks of that map, and adds them up; the sum is its count. Training only ever tells it the right
count, and the network learns by itself where the dots are, because a peak on a dot is the only way to get the sum
right. The baseline looks at all pixels at once and has no map.

Reads: only the model name passed to build_model.
Writes or returns: a new, untrained model that maps a batch of 1x28x28 pictures to ten scores per picture, one for
each possible number of dots; the dot network also gives its map (heatmap), the peaks of it (peaks) and the dots it
found (answers).
Used by: train.py, both notebooks, models_extra.py, evaluation.py, and tests/test_models.py, test_callbacks.py,
test_checks.py, test_parity.py and test_trainer.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import dotmatch

CLASSES = 10        # a picture holds 0 to 9 dots
PEAK_WINDOW = 5     # a map value counts as a peak when it is the largest in a window of this many pixels a side
NARROW_WINDOW = 3   # the same for the model "cnn-w3": two dots 4 pixels apart never share such a window
START_SHARPNESS = 0.01  # the sharpness of an untrained dot network; see Net.sharpness
SHARPNESS_GAIN = 100.0  # how fast the sharpness changes for one step of its learned value


class Net(nn.Module):
    """The dot network: three convolution layers give a map of dot centres; the sum of its peaks is the count.

    It has about 2,500 parameters. Each value of the map depends only on the 5 by 5 pixels around it, so the same
    network works on a picture of any size.
    """

    def __init__(self, width=16, window=PEAK_WINDOW, compare_raw=False):
        """Creates the layers; `width` is the number of channels of the two hidden layers, `window` the peak window.

        With `compare_raw`, the values of a window are compared before they are squeezed into the range 0 to 1; see
        peaks(). Neither setting holds weights, so a saved model fits all of them; the model's name says which it uses.
        """
        super().__init__()
        self.window = window
        self.compare_raw = compare_raw
        self.conv1 = nn.Conv2d(1, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.conv3 = nn.Conv2d(width, 1, 1)
        nn.init.constant_(self.conv3.bias, -4.0)  # the map starts near 0 everywhere, so the first counts are small
        # How sharply the scores fall when the sum of the peaks moves away from a whole number. It is learned with the
        # rest: sharpness() starts at START_SHARPNESS, so an untrained network gives every count about the same
        # chance, and SHARPNESS_GAIN lets it grow quickly once the sums become right.
        self.sharpness_raw = nn.Parameter(torch.tensor(0.0))

    def raw(self, x):
        """Returns the map before it is squeezed into the range 0 to 1: same shape as the pictures x, any value."""
        return self.conv3(F.relu(self.conv2(F.relu(self.conv1(x)))))

    def heatmap(self, x):
        """Returns the map for a batch of pictures x of shape (batch, 1, height, width): same shape, values 0 to 1."""
        return torch.sigmoid(self.raw(x))

    def peaks(self, x):
        """Returns the map with every value that is not the largest in its window set to 0, so each dot is one peak.

        A very sure network reaches exactly 1.0 at two neighbouring pixels of one dot, and both then count as the
        largest, so the dot is found twice. With compare_raw the raw values are compared, which still differ there.
        """
        if self.compare_raw:
            compared = self.raw(x)
            heat = torch.sigmoid(compared)
        else:
            compared = heat = self.heatmap(x)
        return heat * (compared == F.max_pool2d(compared, self.window, stride=1, padding=self.window // 2))

    def forward(self, x):
        """Returns the ten count scores for a batch of pictures x of shape (batch, 1, 28, 28).

        The score of the count k is highest when the sum of the peaks equals k, and falls with the squared distance
        between the two.
        """
        total = self.peaks(x).sum((1, 2, 3))
        counts = torch.arange(CLASSES, device=x.device, dtype=total.dtype)
        return -self.sharpness() * (total[:, None] - counts[None, :]) ** 2

    def answers(self, x):
        """Returns what the network found in each picture of the batch x, as runanswers.py saves it: its dots.

        Each find has its column as x, its row as y, and the height of its peak, from 0.5 to 1, as its score. The
        finds are those that the dot measures count (dotmatch.finds), so a viewer shows what the score judged.
        """
        return [{"objects": [{"x": column, "y": row, "cls": dotmatch.DOT_CLASS, "score": height}
                             for row, column, height in found]} for found in dotmatch.finds(self, x)]

    def sharpness(self):
        """Returns how sharply the count scores fall around the sum of the peaks: a positive number, capped at 10,000."""
        return (START_SHARPNESS * torch.exp(SHARPNESS_GAIN * self.sharpness_raw)).clamp(max=1e4)


class MLP(nn.Module):
    """The baseline: three linear layers on flattened pictures; about 235 thousand parameters and no map."""

    def __init__(self, hidden=256):
        """Creates the layers; `hidden` is the width of the first layer (WideMLP in models_extra.py uses 1024)."""
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, hidden)
        self.fc2 = nn.Linear(hidden, 128)
        self.fc3 = nn.Linear(128, CLASSES)

    def forward(self, x):
        """Returns the ten count scores for a batch of pictures x, flattened to 784 values per picture."""
        x = F.relu(self.fc1(torch.flatten(x, 1)))
        return self.fc3(F.relu(self.fc2(x)))


# Names accepted by build_model and by the --model option of train.py.
MODEL_NAMES = ("cnn", "cnn-w3", "cnn-w3-raw", "mlp")


def build_model(name):
    """Returns a new model for the given name ("cnn", the dot network; "cnn-w3", the same with a peak
    window of 3 pixels; "cnn-w3-raw", that one with its peaks picked on the raw values; or "mlp", the baseline);
    raises ValueError for any other name."""
    if name == "cnn":
        return Net()
    if name == "cnn-w3":
        return Net(window=NARROW_WINDOW)
    if name == "cnn-w3-raw":
        return Net(window=NARROW_WINDOW, compare_raw=True)
    if name == "mlp":
        return MLP()
    raise ValueError(f"unknown model {name!r}; choose one of {MODEL_NAMES}")
