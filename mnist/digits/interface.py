"""Common interface for all digit classification models."""
from abc import ABC, abstractmethod

import numpy as np

IMAGE_SHAPE = (28, 28, 1)


class DigitClassificationInterface(ABC):
    """Base class for digit models.

    ``predict`` gets one 28x28x1 image and returns a digit. Each model reshapes
    the image for itself (flatten, crop, add a batch dim), so the caller
    doesn't care which one it's talking to.
    """

    @abstractmethod
    def predict(self, image: np.ndarray) -> int:
        """Return the digit (0-9) for one image of shape (28, 28, 1)."""


def check_image(image: np.ndarray) -> np.ndarray:
    """Check the shape and cast to float32."""
    image = np.asarray(image)
    if image.shape != IMAGE_SHAPE:
        raise ValueError(f"expected an image of shape {IMAGE_SHAPE}, got {image.shape}")
    return image.astype(np.float32)
