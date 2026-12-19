import pickle
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score

from ml.data import process_data


def train_model(X_train, y_train):
    """Train a random forest to classify annual income."""
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """Calculate precision, recall and F1 for the higher income class."""
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    return precision, recall, fbeta


def inference(model, X):
    """Predict the income class for each processed row."""
    return model.predict(X)


def save_model(model, path):
    """Save a trained model or encoder to a pickle file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(model, file)


def load_model(path):
    """Load a model or encoder from a trusted pickle file."""
    with Path(path).open("rb") as file:
        return pickle.load(file)


def performance_on_categorical_slice(
    data, column_name, slice_value, categorical_features,
    label, encoder, lb, model
):
    """Evaluate one category using the fitted training encoders."""
    subset = data.loc[data[column_name] == slice_value]
    if subset.empty:
        raise ValueError(f"No rows for {column_name}={slice_value}")

    X_slice, y_slice, _, _ = process_data(
        subset,
        categorical_features=categorical_features,
        label=label,
        training=False,
        encoder=encoder,
        lb=lb,
    )
    preds = inference(model, X_slice)
    return compute_model_metrics(y_slice, preds)
