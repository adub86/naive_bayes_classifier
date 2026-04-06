# SMS Spam Classifier

A Naive Bayes spam classifier built from scratch using Python and pandas to learn fundamental concepts.

## Dataset
[SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) via Kaggle.

## How it works
- Text is cleaned (lowercased, punctuation removed)
- Word frequencies are counted separately for spam and ham
- Laplace smoothing handles unseen words
- Log probabilities avoid numerical underflow
- 80/20 train/test split for honest evaluation

## Results
- Overall accuracy: 97.3%
- Spam recall: 92.0%
- Ham recall: 98.1%

## Setup

Install dependencies with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

## Usage

Place `spam.csv` in the project folder, then run:

```bash
uv run spam_classifier.py
```
