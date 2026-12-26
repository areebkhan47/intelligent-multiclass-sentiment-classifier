import pytest
from src.predict import predict_sentiment


def test_prediction_returns_valid_sentiment():
    result = predict_sentiment("I absolutely love this product!")

    assert result["sentiment"] in ["Negative", "Neutral", "Positive"]


def test_prediction_returns_valid_confidence():
    result = predict_sentiment("This is a wonderful experience!")

    assert 0 <= result["confidence"] <= 100


def test_prediction_returns_original_text():
    text = "I love this product!"

    result = predict_sentiment(text)

    assert result["text"] == text


def test_prediction_rejects_empty_text():
    with pytest.raises(ValueError):
        predict_sentiment("")