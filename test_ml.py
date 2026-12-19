import pytest
from sklearn.ensemble import RandomForestClassifier

from ml.data import apply_label
from ml.model import compute_model_metrics, inference, train_model


def test_apply_label():
    """Check that both predictions map to the correct income labels."""
    assert apply_label([0]) == "<=50K"
    assert apply_label([1]) == ">50K"


def test_train_model():
    """Check that the trained classifier can separate two groups."""
    X_train = [[20], [22], [24], [50], [52], [54]]
    y_train = [0, 0, 0, 1, 1, 1]

    model = train_model(X_train, y_train)
    assert isinstance(model, RandomForestClassifier)

    predictions = inference(model, [[21], [53]])
    assert predictions.tolist() == [0, 1]


def test_compute_model_metrics():
    """Check precision, recall and F1 against known results."""
    actual = [1, 1, 1, 0, 0]
    predicted = [1, 0, 0, 1, 0]

    scores = compute_model_metrics(actual, predicted)
    assert scores == pytest.approx((0.5, 1 / 3, 0.4))
