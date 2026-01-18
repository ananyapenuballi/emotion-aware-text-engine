# src/preprocessing/clean_text.py

import re

def clean_text(text: str) -> str:
    """
    Minimal, emotion-preserving text preprocessing.
    """
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove Reddit-style usernames (e.g., u/username)
    text = re.sub(r"u\/\w+", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text
