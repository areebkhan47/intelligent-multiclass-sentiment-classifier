from src.preprocessing import clean_text


def test_clean_text_removes_urls():
    text = "Check this website https://example.com"
    cleaned = clean_text(text)

    assert "https://" not in cleaned
    assert "URLTOKEN" in cleaned


def test_clean_text_replaces_mentions():
    text = "Hello @areeb"
    cleaned = clean_text(text)

    assert "@areeb" not in cleaned
    assert "USERTOKEN" in cleaned


def test_clean_text_removes_extra_spaces():
    text = "Hello     world"
    cleaned = clean_text(text)

    assert cleaned == "Hello world"


def test_clean_text_preserves_sentiment():
    text = "I absolutely LOVE this!"
    cleaned = clean_text(text)

    assert "LOVE" in cleaned
    assert "!" in cleaned

import pandas as pd
from src.preprocessing import clean_dataset


def test_clean_dataset_removes_exact_duplicates():
    df = pd.DataFrame({
        "text": ["I love this!", "I love this!", "I hate this!"],
        "label": [2, 2, 0]
    })

    cleaned = clean_dataset(df)

    assert len(cleaned) == 2


def test_clean_dataset_removes_conflicting_labels():
    df = pd.DataFrame({
        "text": ["Great product", "Great product", "Bad product"],
        "label": [2, 0, 0]
    })

    cleaned = clean_dataset(df)

    assert len(cleaned) == 1
    assert cleaned.iloc[0]["text"] == "Bad product"