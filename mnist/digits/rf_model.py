"""Random forest digit model. Works on the flattened 784-pixel vector."""
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .interface import DigitClassificationInterface, check_image


class RandomForestDigitClassifier(DigitClassificationInterface):
    """Wraps a fitted scikit-learn forest.

    Pass either ``model`` (an already fitted estimator) or ``model_path``
    (a joblib file). Without either the forest is unfitted and ``predict``
    raises, because training is out of scope here.
    """

    def __init__(self, model: RandomForestClassifier | None = None, model_path: str | None = None):
        if model is not None and model_path is not None:
            raise ValueError("pass model or model_path, not both")
        if model_path is not None:
            model = joblib.load(model_path)
        self.model = model if model is not None else RandomForestClassifier()

    @staticmethod
    def to_vector(image: np.ndarray) -> np.ndarray:
        """28x28x1 image -> 1-d array of length 784."""
        return image.reshape(-1)

    def predict(self, image: np.ndarray) -> int:
        vector = self.to_vector(check_image(image))
        return int(self.model.predict(vector[None, :])[0])
