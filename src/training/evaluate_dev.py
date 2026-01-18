# src/training/evaluate_dev.py

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def main():
    # Load dev data
    df = pd.read_csv("data/processed/dev.csv")
    X_dev = df["text"]
    y_dev = df["emotion"]

    # Load trained model
    model = joblib.load("models/baseline_logreg.joblib")

    # Predict on dev set
    preds = model.predict(X_dev)

    # Metrics
    acc = accuracy_score(y_dev, preds)
    f1 = f1_score(y_dev, preds, average="macro")
    cm = confusion_matrix(y_dev, preds)

    print("DEV SET RESULTS")
    print("----------------")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro-F1: {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)


if __name__ == "__main__":
    main()
