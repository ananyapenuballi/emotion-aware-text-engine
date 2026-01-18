# src/preprocessing/prepare_dataset.py

import csv
from pathlib import Path

from .clean_text import clean_text


# -----------------------------
# GoEmotions index → emotion name
# -----------------------------
INDEX_TO_GOEMOTION = {
    0: "admiration",
    1: "amusement",
    2: "anger",
    3: "annoyance",
    4: "approval",
    5: "caring",
    6: "confusion",
    7: "curiosity",
    8: "desire",
    9: "disappointment",
    10: "disapproval",
    11: "disgust",
    12: "embarrassment",
    13: "excitement",
    14: "fear",
    15: "gratitude",
    16: "grief",
    17: "joy",
    18: "love",
    19: "nervousness",
    20: "optimism",
    21: "pride",
    22: "realization",
    23: "relief",
    24: "remorse",
    25: "sadness",
    26: "surprise",
    27: "neutral",
}

# -----------------------------
# GoEmotions → Your 8 emotions
# -----------------------------
GOEMOTION_TO_8 = {
    # Joy
    "joy": "Joy",
    "amusement": "Joy",
    "excitement": "Joy",
    "love": "Joy",

    # Motivation
    "optimism": "Motivation",
    "pride": "Motivation",
    "desire": "Motivation",
    "admiration": "Motivation",
    "approval": "Motivation",
    "gratitude": "Motivation",
    "caring": "Motivation",
    "curiosity": "Motivation",
    "confusion": "Motivation",

    # Calm
    "relief": "Calm",
    "realization": "Calm",

    # Neutral
    "neutral": "Neutral",

    # Stress
    "nervousness": "Stress",
    "confusion": "Stress",
    "embarrassment": "Stress",
    "disappointment": "Stress",
    "remorse": "Stress",

    # Sadness
    "sadness": "Sadness",
    "grief": "Sadness",

    # Anger
    "anger": "Anger",
    "annoyance": "Anger",
    "disapproval": "Anger",
    "disgust": "Anger",

    # Fear
    "fear": "Fear",
    "surprise": "Fear",
}

# -----------------------------
# Priority hierarchy (high → low)
# -----------------------------
EMOTION_PRIORITY = [
    "Fear",
    "Anger",
    "Sadness",
    "Stress",
    "Motivation",
    "Joy",
    "Calm",
    "Neutral",
]


def resolve_single_emotion(emotions):
    """Pick highest-priority emotion from a set."""
    for e in EMOTION_PRIORITY:
        if e in emotions:
            return e
    return "Neutral"


def prepare_split(input_path: Path, output_path: Path):
    rows = []

    with input_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for text, label_ids, _ in reader:
            # Decode indices → GoEmotions
            indices = [int(i) for i in label_ids.split(",")]
            go_emotions = {INDEX_TO_GOEMOTION[i] for i in indices}

            # Map to 8 emotions
            mapped = {GOEMOTION_TO_8[e] for e in go_emotions}

            # Resolve multi-label → single label
            final_emotion = resolve_single_emotion(mapped)

            # Clean text
            cleaned_text = clean_text(text)

            rows.append((cleaned_text, final_emotion))

    # Save processed file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "emotion"])
        writer.writerows(rows)


if __name__ == "__main__":
    base = Path("data/raw/goemotions/data")
    out = Path("data/processed")

    prepare_split(base / "train.tsv", out / "train.csv")
    prepare_split(base / "dev.tsv", out / "dev.csv")

