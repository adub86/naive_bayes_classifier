# SMS Spam Classifier

A Naive Bayes spam classifier built from scratch using Python and pandas to learn fundamental concepts.

## Dataset
[SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) via Kaggle.

## How it works
- Text is cleaned (lowercased, punctuation removed)
- Word frequencies are counted separately for spam and ham
- Laplace smoothing handles unseen words
- Log probabilities avoid numerical underflow
- IDF weighting reduces the influence of common words and boosts rare, distinctive ones
- 80/20 train/test split for honest evaluation

## Results

| Metric    | Train  | Test   |
|-----------|--------|--------|
| Accuracy  | 97.1%  | 96.8%  |
| Precision | 82.5%  | 84.2%  |
| Recall    | 99.2%  | 94.9%  |
| F1 Score  | 90.1%  | 89.2%  |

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
