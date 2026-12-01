"""Convolutional network digit model (PyTorch). Input is a 28x28x1 tensor."""
import numpy as np
import torch
from torch import nn

from .interface import DigitClassificationInterface, check_image


class SmallCNN(nn.Module):
    """Two conv blocks and a linear head. Expects (batch, 1, 28, 28)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 14x14
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 7x7
        )
        self.head = nn.Linear(32 * 7 * 7, 10)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


class CnnDigitClassifier(DigitClassificationInterface):
    """Runs a :class:`SmallCNN`, optionally loading trained weights.

    ``weights_path`` is a ``state_dict`` saved with ``torch.save``. Without it
    the network keeps its random initial weights, which is fine for checking
    the plumbing but gives meaningless digits.
    """

    def __init__(self, weights_path: str | None = None, model: nn.Module | None = None):
        self.model = model if model is not None else SmallCNN()
        if weights_path is not None:
            self.model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        self.model.eval()

    @staticmethod
    def to_tensor(image: np.ndarray) -> torch.Tensor:
        """28x28x1 (HWC) image -> (1, 1, 28, 28) tensor, scaled to [0, 1] if it looks like 0-255."""
        if image.max() > 1.0:
            image = image / 255.0
        return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).contiguous()

    def predict(self, image: np.ndarray) -> int:
        x = self.to_tensor(check_image(image))
        with torch.no_grad():
            return int(self.model(x).argmax(dim=1).item())
