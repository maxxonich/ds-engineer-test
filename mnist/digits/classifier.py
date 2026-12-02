"""DigitClassifier: picks a digit model by name."""
import importlib
from collections.abc import Callable

import numpy as np

from .interface import DigitClassificationInterface

# name -> (module, class). Imported lazily so that picking "rf" or "rand"
# doesn't require PyTorch to be installed.
_BUILTIN = {
    "cnn": ("cnn_model", "CnnDigitClassifier"),
    "rf": ("rf_model", "RandomForestDigitClassifier"),
    "rand": ("random_model", "RandomDigitClassifier"),
}
_CUSTOM: dict[str, Callable[..., DigitClassificationInterface]] = {}


def register_algorithm(name: str, factory: Callable[..., DigitClassificationInterface]) -> None:
    """Register a factory (usually a class implementing the interface) under ``name``."""
    _CUSTOM[name] = factory


class DigitClassifier:
    """Predicts a digit from a 28x28x1 image.

    ``algorithm`` is "cnn", "rf", "rand" or a name added with
    ``register_algorithm``. Extra kwargs are passed to the model, e.g.
    ``DigitClassifier("cnn", weights_path="cnn.pt")``.
    """

    def __init__(self, algorithm: str, **model_kwargs):
        self.algorithm = algorithm
        self.model = self._build(algorithm, model_kwargs)

    @staticmethod
    def _build(algorithm: str, kwargs: dict) -> DigitClassificationInterface:
        if algorithm in _CUSTOM:
            model = _CUSTOM[algorithm](**kwargs)
        elif algorithm in _BUILTIN:
            module, cls = _BUILTIN[algorithm]
            model = getattr(importlib.import_module(f".{module}", __package__), cls)(**kwargs)
        else:
            known = sorted(set(_BUILTIN) | set(_CUSTOM))
            raise ValueError(f"unknown algorithm {algorithm!r}, choose one of {known}")
        if not isinstance(model, DigitClassificationInterface):
            raise TypeError(f"{type(model).__name__} must implement DigitClassificationInterface")
        return model

    def predict(self, image: np.ndarray) -> int:
        """Return the predicted digit for an image of shape (28, 28, 1)."""
        return int(self.model.predict(image))

    def train(self, *args, **kwargs):
        raise NotImplementedError("training is not part of DigitClassifier")
