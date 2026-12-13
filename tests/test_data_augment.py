"""Tests for the image transforms of augment.py."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

import augment  # noqa: E402
from PIL import Image  # noqa: E402


def test_plain_transform_gives_a_normalised_tensor_and_is_deterministic():
    image = Image.new("L", (28, 28), color=255)
    transform = augment.build_transform(False)
    first, second = transform(image), transform(image)
    assert first.shape == (1, 28, 28) and torch.equal(first, second)
    assert first.max().item() == pytest.approx((1.0 - augment.PIXEL_MEAN) / augment.PIXEL_STD)


def test_the_augmenting_transform_adds_one_random_step_and_keeps_the_shape():
    assert len(augment.build_transform(True).transforms) == len(augment.build_transform(False).transforms) + 1
    assert augment.build_transform(True)(Image.new("L", (28, 28), color=255)).shape == (1, 28, 28)


def test_a_random_change_never_pushes_a_dot_out_of_the_picture():
    # A dot centre is at least 3 pixels from every edge, so test a 3 by 3 bright blob at each of the four extreme centres.
    torch.manual_seed(0)
    transform = augment.build_transform(True)
    half = (128 / 255 - augment.PIXEL_MEAN) / augment.PIXEL_STD    # the value of a mid-grey pixel after normalising
    for row, column in ((3, 3), (3, 24), (24, 3), (24, 24)):
        picture = torch.zeros(28, 28, dtype=torch.uint8)
        picture[row - 1:row + 2, column - 1:column + 2] = 255
        image = Image.fromarray(picture.numpy(), mode="L")
        for _ in range(200):
            bright = transform(image)[0] > half
            assert bright.sum() == 9                           # the whole blob is still in the picture, so the count holds
