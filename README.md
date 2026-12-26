# Intelligent Multiclass Sentiment Classifier

A machine learning-based Natural Language Processing (NLP) project that classifies text into three sentiment categories: **Negative, Neutral, and Positive**.

The project uses the TweetEval sentiment dataset and implements TF-IDF feature extraction with a Logistic Regression classifier to perform multiclass sentiment analysis.

The goal is to build an end-to-end sentiment classification system covering data exploration, preprocessing, model training, evaluation, and prediction.

## Problem Statement

Social media platforms generate large amounts of text every day. Understanding the sentiment expressed in these messages can help organizations, researchers, and businesses analyze public opinions and customer feedback.

Manually classifying thousands of messages is time-consuming and inefficient.

This project addresses this problem by developing an automated multiclass sentiment classification system that analyzes text and predicts whether its sentiment is negative, neutral, or positive.

## Project Objectives

- Perform exploratory data analysis on a real-world sentiment dataset.
- Clean and preprocess textual data.
- Convert text into numerical features using TF-IDF.
- Train a Logistic Regression classification model.
- Handle class imbalance using class weighting.
- Evaluate model performance using accuracy, precision, recall, F1-score, and a confusion matrix.
- Develop a reusable sentiment prediction module.
- Implement automated tests using Pytest.

## Dataset

This project uses the **TweetEval Sentiment Dataset** from Hugging Face.

Dataset: [cardiffnlp/tweet_eval](https://huggingface.co/datasets/cardiffnlp/tweet_eval)

Configuration: `sentiment`

The dataset contains tweets classified into three sentiment categories:

| Label | Sentiment |
|---|---|
| 0 | Negative |
| 1 | Neutral |
| 2 | Positive |

### Dataset Distribution

| Dataset Split | Number of Samples |
|---|---:|
| Training | 45,615 |
| Validation | 2,000 |
| Testing | 12,284 |
| **Total** | **59,899** |

The predefined training, validation, and testing splits were preserved to avoid data leakage.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and evaluation |
| TF-IDF | Text feature extraction |
| Logistic Regression | Sentiment classification |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Hugging Face Datasets | Dataset loading |
| Joblib | Model serialization |
| Pytest | Automated testing |
| Jupyter Notebook | Exploratory analysis and experimentation |
| Git and GitHub | Version control |

## Project Workflow

The project follows an end-to-end machine learning workflow:

1. Dataset loading
2. Exploratory Data Analysis (EDA)
3. Data cleaning and preprocessing
4. Text feature extraction using TF-IDF
5. Model training
6. Model comparison
7. Model evaluation
8. Model serialization
9. Sentiment prediction
10. Automated testing

## Data Preprocessing

The preprocessing pipeline includes:

- Replacing URLs with a standard `URLTOKEN`.
- Replacing user mentions with a standard `USERTOKEN`.
- Removing unnecessary extra whitespace.
- Identifying and removing tweets associated with conflicting sentiment labels.
- Removing exact duplicate records.

Sentiment-related information such as punctuation and capitalization is preserved to retain potentially useful information.

## Model Development

### Feature Extraction: TF-IDF

Term Frequency-Inverse Document Frequency (TF-IDF) converts text into numerical representations that machine learning algorithms can process.

The following configuration was used:

| Parameter | Value |
|---|---|
| Maximum Features | 100,000 |
| N-gram Range | (1, 2) |
| Minimum Document Frequency | 2 |
| Sublinear TF | True |

Using unigrams and bigrams allows the model to consider individual words as well as two-word combinations.

### Classification Algorithm: Logistic Regression

Logistic Regression was selected as the classification algorithm because it is an effective baseline for text classification problems.

Two model configurations were evaluated:

1. Baseline Logistic Regression
2. Class-weighted Logistic Regression

The class-weighted model uses `class_weight="balanced"` to account for differences in class distribution.

### Model Comparison

Both models were evaluated using the validation dataset.

| Model | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|
| Baseline Logistic Regression | 67.65% | 62.58% |
| Class-Weighted Logistic Regression | 65.90% | 63.87% |

The class-weighted model was selected because it achieved a higher Macro F1-score and improved recall for the minority Negative class.

## Model Evaluation

The selected model was evaluated on the held-out test dataset.

### Final Test Results

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 59.57% |
| Macro F1-score | 59.24% |

### Classification Report

| Sentiment | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Negative | 0.56 | 0.66 | 0.60 |
| Neutral | 0.65 | 0.56 | 0.60 |
| Positive | 0.56 | 0.59 | 0.57 |

### Confusion Matrix

The confusion matrix shows the relationship between actual and predicted sentiment classes.

![Confusion Matrix](results/confusion_matrix.png)

Rows represent actual sentiment classes, while columns represent predicted sentiment classes.

The model performs reasonably across all three classes but still struggles to distinguish some neutral tweets from negative and positive tweets.

## Model Prediction

A reusable prediction module is implemented in:

`src/predict.py`

The prediction function:

- Accepts text as input.
- Applies text preprocessing.
- Predicts the sentiment category.
- Calculates prediction confidence.
- Returns the original text, predicted sentiment, and confidence score.

### Example Prediction

**Input:**

```text
I absolutely love this product!
```

**Output:**

```text
Sentiment: Positive
Confidence: 90.42%
```

The confidence score represents the probability assigned to the predicted class by the model. It should not be interpreted as a guarantee of prediction correctness.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/areebkhan47/intelligent-multiclass-sentiment-classifier.git
```

### 2. Navigate to the Project Directory

```bash
cd intelligent-multiclass-sentiment-classifier
```

### 3. Create a Virtual Environment

Python 3.11 is recommended.

```bash
py -3.11 -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Project

### Load the Dataset

```bash
python -m src.data_loader
```

This downloads and loads the TweetEval sentiment dataset.

### Train and Save the Model

Open the notebook:

`notebooks/exploratory_analysis.ipynb`

Run the preprocessing, training, evaluation, and model-saving cells.

The trained model is saved at:

`models/sentiment_classifier.joblib`

**Note:** The trained model file is not included in the GitHub repository. It must be generated by running the notebook before using the prediction module.

### Run Sentiment Prediction

```bash
python -m src.predict
```

### Run Automated Tests

```bash
python -m pytest tests/ -v
```

The project currently contains 10 automated tests covering preprocessing, dataset cleaning, and prediction functionality.

The trained model must be available locally before running the prediction tests.

## Project Structure

```text
intelligent-multiclass-sentiment-classifier/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── sentiment_classifier.joblib
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── results/
│   └── confusion_matrix.png
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   └── predict.py
│
├── tests/
│   ├── test_predict.py
│   └── test_preprocessing.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

Note: Dataset files and trained model artifacts are excluded from version control through `.gitignore`. The model file shown above is generated locally.

## Limitations

- The model uses traditional machine learning rather than transformer-based architectures.
- Sentiment can be difficult to identify when tweets contain sarcasm, irony, or ambiguous expressions.
- Some neutral tweets are incorrectly classified as negative or positive.
- The model's performance may vary on text from domains different from the TweetEval dataset.
- The current test accuracy indicates that further improvements are possible.


## License

This project is licensed under the MIT License.