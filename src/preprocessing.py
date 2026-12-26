import re
import pandas as pd


def clean_text(text):
    """
    Clean tweet text while preserving useful sentiment information.
    """

    # Replace URLs with a standard token
    text = re.sub(r"http\S+|www\.\S+", " URLTOKEN ", text)

    # Replace user mentions with a standard token
    text = re.sub(r"@\w+", " USERTOKEN ", text)

    # Remove unnecessary extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def clean_dataset(df):
    """
    Remove conflicting labels and exact duplicate records.
    """

    df = df.copy()

    # Find tweets associated with multiple sentiment labels
    conflicting_texts = (
        df.groupby("text")["label"].nunique()
        .loc[lambda x: x > 1]
        .index
    )

    # Remove all occurrences of conflicting tweets
    df = df[~df["text"].isin(conflicting_texts)]

    # Remove exact duplicate records
    df = df.drop_duplicates(subset=["text", "label"])

    # Clean tweet text
    df["text"] = df["text"].apply(clean_text)

    # Remove duplicates created by text normalization
    df = df.drop_duplicates(subset=["text", "label"])

    return df.reset_index(drop=True)