from datasets import load_dataset
import pandas as pd


def load_sentiment_data():
    """
    Load the TweetEval sentiment dataset.

    Returns:
        train_df: Training dataset.
        validation_df: Validation dataset.
        test_df: Testing dataset.
    """

    print("Downloading TweetEval sentiment dataset...")

    dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")

    train_df = pd.DataFrame(dataset["train"])
    validation_df = pd.DataFrame(dataset["validation"])
    test_df = pd.DataFrame(dataset["test"])

    print("\nDataset loaded successfully!")

    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(validation_df)}")
    print(f"Testing samples: {len(test_df)}")

    return train_df, validation_df, test_df


if __name__ == "__main__":
    train, validation, test = load_sentiment_data()

    print("\nTraining dataset preview:")
    print(train.head())

    print("\nDataset columns:")
    print(train.columns.tolist())