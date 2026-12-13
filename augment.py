"""Image transforms for the dots pictures: normalisation, with an optional light random shift and rotation for training.

The change is kept small on purpose. A dot centre is at least 3 pixels from every edge of a picture, and a random
change must neither push a dot out of the picture nor change the number of dots, because that number is the label.

Reads: only the augment_train switch passed by the caller.
Writes or returns: a torchvision transform that turns a picture into a normalised tensor, augmented when asked.
Used by: data.py (for the training, validation and test sets), notebooks/01_helpers.ipynb (helper 2 shows the
augmentation) and tests/test_data_augment.py.
"""
from torchvision import transforms

# The mean and spread that the starter used to scale the pixels, kept as they are: the pictures are mostly dark with a
# few bright blobs, so they scale about as the starter's did, and the network does not depend on the exact values.
PIXEL_MEAN, PIXEL_STD = 0.1307, 0.3081
SHIFT = 0.07    # a shift of up to 7 percent of the side: at most 2 pixels in each direction on a 28 pixel picture
ROTATION = 2    # a rotation of up to 2 degrees: it moves a point at most about 0.5 pixel, even in a corner


def build_transform(augment_train=False):
    """Returns the transform pipeline; with augment_train=True it adds a random rotation up to 2 degrees and a shift up to 7 percent."""
    steps = []
    if augment_train:
        # A centre starts at least 3 pixels from the edge; a shift of at most 2 pixels plus a rotation of at most about
        # 0.5 pixel leaves every centre inside the picture, so no dot is lost and the count stays the label. The
        # starter's larger change (10 degrees and 10 percent) could push a dot out of the picture. Helper 2 of the
        # helpers notebook shows the result.
        steps.append(transforms.RandomAffine(degrees=ROTATION, translate=(SHIFT, SHIFT)))
    steps += [transforms.ToTensor(), transforms.Normalize((PIXEL_MEAN,), (PIXEL_STD,))]
    return transforms.Compose(steps)
