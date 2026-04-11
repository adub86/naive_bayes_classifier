# SMS Spam Classifier

A Naive Bayes spam classifier built from scratch using Python and pandas to learn fundamental concepts.

## Dataset
[SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) via Kaggle.

## How it works
- Text is cleaned (lowercased, punctuation removed)
- Character-level features (capitals, exclamation marks, digits, message length) are extracted before cleaning
- Word frequencies are counted separately for spam and ham
- Complement Naive Bayes scores each class by how poorly the *other* class explains the message
- Laplace smoothing with tuned alpha (0.35) handles unseen words
- IDF weighting reduces the influence of common words and boosts rare, distinctive ones
- 80/20 train/test split with automatic hyperparameter tuning

## Results

| Metric    | Train  | Test   |
|-----------|--------|--------|
| Accuracy  | 99.2%  | 97.7%  |
| Precision | 94.7%  | 90.2%  |
| Recall    | 99.5%  | 93.6%  |
| F1 Score  | 97.0%  | 91.9%  |

## Setup

Install dependencies with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

## Usage

Place `spam.csv` in the project folder, then run:

```bash
uv run python spam_classifier.py
```

## Tests

```bash
uv run pytest
```
