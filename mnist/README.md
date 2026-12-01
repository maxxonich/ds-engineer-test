# Task 3: MNIST classifier (OOP)

`DigitClassifier("cnn" | "rf" | "rand")` takes a 28x28x1 image and returns one int, whatever the algorithm.

```python
import numpy as np
from digits import DigitClassifier

img = np.zeros((28, 28, 1), dtype=np.float32)
DigitClassifier("rand", seed=0).predict(img)
DigitClassifier("cnn", weights_path="cnn.pt").predict(img)
DigitClassifier("rf", model_path="rf.joblib").predict(img)
```

## Layout

- `digits/interface.py`: `DigitClassificationInterface`, one abstract method `predict(image) -> int`.
- `digits/cnn_model.py`: `CnnDigitClassifier`, a small PyTorch CNN. Gets a (1, 1, 28, 28) tensor.
- `digits/rf_model.py`: `RandomForestDigitClassifier`, wraps a fitted scikit-learn forest. Gets a flat vector of 784 pixels.
- `digits/random_model.py`: `RandomDigitClassifier`, returns a random digit. Crops the 10x10 center of the image as its input.
- `digits/classifier.py`: `DigitClassifier`, picks the model by name.
- `tests/`: `pytest` from this folder.

Each model converts the shared 28x28x1 input to what it needs itself, so `DigitClassifier` doesn't know anything about the algorithms.

## Notes

- Training isn't implemented, as the task says. `DigitClassifier.train()` raises `NotImplementedError`. The CNN and the forest load pre-trained weights; without them the CNN has random weights and the forest raises on `predict`.
- Input must be exactly (28, 28, 1), otherwise `ValueError`.
- The CNN divides by 255 if the image has values above 1.
- To add a model, subclass `DigitClassificationInterface` and call `register_algorithm("name", MyModel)`. After that `DigitClassifier("name")` works.
- `torch` is imported only when `"cnn"` is chosen, so `rf` and `rand` work without it.

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
pytest -q
```
