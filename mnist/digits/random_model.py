"""Model that answers with a random digit."""
import numpy as np

from .interface import DigitClassificationInterface, check_image

CROP = 10


class RandomDigitClassifier(DigitClassificationInterface):
    """Returns a random digit. Its nominal input is the 10x10 center crop."""

    def __init__(self, seed: int | None = None):
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def center_crop(image: np.ndarray) -> np.ndarray:
        """Cut the 10x10 middle out of a 28x28x1 image and drop the channel axis."""
        start = (image.shape[0] - CROP) // 2
        return image[start:start + CROP, start:start + CROP, 0]

    def predict(self, image: np.ndarray) -> int:
        crop = self.center_crop(check_image(image))
        assert crop.shape == (CROP, CROP)  # the model's real input, unused otherwise
        return int(self._rng.integers(0, 10))
