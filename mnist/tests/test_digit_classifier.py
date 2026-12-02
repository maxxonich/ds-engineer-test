import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier

from digits import DigitClassificationInterface, DigitClassifier, register_algorithm


def fake_image(seed=0):
    return np.random.default_rng(seed).random((28, 28, 1), dtype=np.float32)


@pytest.fixture(scope="module")
def fitted_forest():
    # load_digits ships with scikit-learn (8x8 images), enough to get a fitted
    # forest with 784 inputs without downloading MNIST. Pad each image to 28x28.
    X, y = load_digits(return_X_y=True)
    padded = np.zeros((len(X), 28, 28))
    padded[:, :8, :8] = X.reshape(-1, 8, 8)
    return RandomForestClassifier(n_estimators=10, random_state=0).fit(padded.reshape(len(X), -1), y)


def build(name, forest):
    if name == "rf":
        return DigitClassifier("rf", model=forest)
    if name == "rand":
        return DigitClassifier("rand", seed=1)
    return DigitClassifier("cnn")


@pytest.mark.parametrize("name", ["cnn", "rf", "rand"])
def test_same_input_and_output_for_every_algorithm(name, fitted_forest):
    clf = build(name, fitted_forest)
    result = clf.predict(fake_image())
    assert isinstance(result, int)
    assert 0 <= result <= 9


@pytest.mark.parametrize("name", ["cnn", "rf", "rand"])
def test_wrong_shape_is_rejected(name, fitted_forest):
    clf = build(name, fitted_forest)
    with pytest.raises(ValueError):
        clf.predict(np.zeros((28, 28)))
    with pytest.raises(ValueError):
        clf.predict(np.zeros((10, 10, 1)))


def test_unknown_algorithm():
    with pytest.raises(ValueError, match="unknown algorithm"):
        DigitClassifier("svm")


def test_train_is_not_implemented():
    with pytest.raises(NotImplementedError):
        DigitClassifier("rand").train()


def test_cnn_is_deterministic():
    clf = DigitClassifier("cnn")
    img = fake_image(3)
    assert clf.predict(img) == clf.predict(img)


def test_cnn_loads_saved_weights(tmp_path):
    import torch

    from digits.cnn_model import SmallCNN

    net = SmallCNN()
    path = tmp_path / "w.pt"
    torch.save(net.state_dict(), path)
    img = fake_image(5)
    assert DigitClassifier("cnn", weights_path=str(path)).predict(img) == DigitClassifier("cnn", model=net).predict(img)


def test_rand_uses_center_crop_and_seed():
    from digits.random_model import RandomDigitClassifier

    img = np.arange(28 * 28, dtype=np.float32).reshape(28, 28, 1)
    crop = RandomDigitClassifier.center_crop(img)
    assert crop.shape == (10, 10)
    assert crop[0, 0] == img[9, 9, 0]
    a = [DigitClassifier("rand", seed=4).predict(img) for _ in range(3)]
    assert a == [a[0]] * 3  # fresh classifier with the same seed repeats


def test_rf_flattens_to_784(fitted_forest):
    from digits.rf_model import RandomForestDigitClassifier

    assert RandomForestDigitClassifier.to_vector(fake_image()).shape == (784,)


def test_custom_algorithm_can_be_registered():
    class Always7(DigitClassificationInterface):
        def predict(self, image):
            return 7

    register_algorithm("seven", Always7)
    assert DigitClassifier("seven").predict(fake_image()) == 7


def test_object_without_interface_is_rejected():
    register_algorithm("bad", lambda: object())
    with pytest.raises(TypeError):
        DigitClassifier("bad")
