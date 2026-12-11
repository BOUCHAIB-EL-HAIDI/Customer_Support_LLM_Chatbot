
import re
import html
import unicodedata
import pandas as pd


def normalize_text(text):
    if not isinstance(text, str):
        return ""

    # Normalize Unicode
    text = unicodedata.normalize("NFKC", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Decode HTML entities
    text = html.unescape(text)

    # Remove unwanted control characters
    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Cc" or char.isspace()
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def normalize_dataset(df):
    df = df.copy()

    df["instruction"] = df["instruction"].apply(normalize_text)
    df["response"] = df["response"].apply(normalize_text)

    return df
