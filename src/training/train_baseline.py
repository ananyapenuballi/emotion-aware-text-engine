# src/training/train_baseline.py

import pandas as pd
from pathlib import Path
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score


def main():
    # Load processed data
    df = pd.read_csv("data/processed/train.csv")
    X = df["text"]
    y = df["emotion"]

    # TF-IDF + Logistic Regression pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.9
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    # Train model
    model.fit(X, y)

    # Training predictions (sanity check)
    preds = model.predict(X)

    acc = accuracy_score(y, preds)
    f1 = f1_score(y, preds, average="macro")

    print(f"Training Accuracy: {acc:.4f}")
    print(f"Training Macro-F1: {f1:.4f}")

    # Save model
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/baseline_logreg.joblib")


if __name__ == "__main__":
    main()
