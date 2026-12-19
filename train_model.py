from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)


# DO NOT MODIFY
cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


def main():
    root = Path(__file__).resolve().parent
    data = pd.read_csv(root / "data" / "census.csv", skipinitialspace=True)

    # Preserve the income distribution in both sets.
    train, test = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data["salary"]
    )
    print(f"Training rows: {len(train):,} | Test rows: {len(test):,}")

    # Fit both encoders using only the training data.
    X_train, y_train, encoder, lb = process_data(
        train,
        categorical_features=cat_features,
        label="salary",
        training=True,
    )
    model = train_model(X_train, y_train)

    # Save and reload the same files the API will use.
    model_path = root / "model" / "model.pkl"
    encoder_path = root / "model" / "encoder.pkl"
    save_model(model, model_path)
    save_model(encoder, encoder_path)
    model = load_model(model_path)
    encoder = load_model(encoder_path)

    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=cat_features,
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )
    preds = inference(model, X_test)
    p, r, f1 = compute_model_metrics(y_test, preds)
    print(
        f"On the test set, the model achieved a precision of {p:.4f}, "
        f"a recall of {r:.4f}, and an F1 score of {f1:.4f}."
    )

    # Write one result per category, replacing any previous report.
    report = root / "slice_output.txt"
    with report.open("w", encoding="utf-8") as file:
        for col in cat_features:
            for value in sorted(test[col].unique()):
                count = (test[col] == value).sum()
                p, r, f1 = performance_on_categorical_slice(
                    test, col, value, cat_features, "salary",
                    encoder, lb, model,
                )
                print(f"{col}: {value}, Count: {count:,}", file=file)
                print(
                    f"Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f}",
                    file=file,
                )
    print("Saved model.pkl, encoder.pkl and slice_output.txt")


if __name__ == "__main__":
    main()
