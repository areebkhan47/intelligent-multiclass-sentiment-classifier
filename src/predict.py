import joblib
from pathlib import Path

from src.preprocessing import clean_text


# Locate the saved model
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_classifier.joblib"

# Load model
model = joblib.load(MODEL_PATH)

# Sentiment labels
SENTIMENT_LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


def predict_sentiment(text):
    """
    Predict the sentiment of a given text.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please provide a non-empty text.")

    cleaned_text = clean_text(text)

    prediction = model.predict([cleaned_text])[0]

    probabilities = model.predict_proba([cleaned_text])[0]

    return {
        "text": text,
        "sentiment": SENTIMENT_LABELS[prediction],
        "confidence": round(float(max(probabilities)) * 100, 2)
    }


if __name__ == "__main__":

    sample = "I absolutely love this product!"

    result = predict_sentiment(sample)

    print("\nSentiment Prediction")
    print("--------------------")
    print("Text:", result["text"])
    print("Sentiment:", result["sentiment"])
    print("Confidence:", result["confidence"], "%")