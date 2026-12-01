"""Common interface for all digit classification models."""
from abc import ABC, abstractmethod

import numpy as np

IMAGE_SHAPE = (28, 28, 1)


class DigitClassificationInterface(ABC):
    """Base class every digit model has to implement.

    A model receives a single 28x28x1 image and returns the predicted digit.
    How the image is reshaped for the underlying model (flatten, crop, add a
    batch dimension...) is the model's own business, so callers never need to
    know which algorithm is behind the interface.
    """

    @abstractmethod
    def predict(self, image: np.ndarray) -> int:
        """Return the digit (0-9) for one image of shape (28, 28, 1)."""


def check_image(image: np.ndarray) -> np.ndarray:
    """Validate the input shape and return it as a float array."""
    image = np.asarray(image)
    if image.shape != IMAGE_SHAPE:
        raise ValueError(f"expected an image of shape {IMAGE_SHAPE}, got {image.shape}")
    return image.astype(np.float32)
