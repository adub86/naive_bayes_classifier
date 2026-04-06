# SMS Spam Classifier

A Naive Bayes spam classifier built from scratch using Python and pandas.

## Dataset
[SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) via Kaggle.

## How it works
- Text is cleaned (lowercased, punctuation removed)
- Word frequencies are counted separately for spam and ham
- Laplace smoothing handles unseen words
- Log probabilities avoid numerical underflow

## Results
- Overall accuracy: 98.9%
- Spam recall: 95.6%
- Ham recall: 99.4%

## Usage

Install dependencies with [uv](https://github.com/astral-sh/uv):

```bash
uv venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
uv pip install pandas
```

Run the classifier:

```bash
uv run spam_classifier.py
```
