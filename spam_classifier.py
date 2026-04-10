import re
import math
from collections import Counter
import pandas as pd


# ── 1. Load data ──────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    '''Loads and renames the SMS spam dataset.'''
    df = pd.read_csv(path, encoding="latin-1")
    if not {'v1', 'v2'}.issubset(df.columns):
        raise ValueError(f"Expected columns 'v1' and 'v2', got: {list(df.columns)}")
    return df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})


# ── 2. Preprocess ─────────────────────────────────────────────────────────────
def _clean_message(message: str) -> str:
    '''Lowercases and removes non-letter characters from a single message.'''
    return re.sub(r'[^a-z\s]', '', message.lower())


def clean_text(df: pd.DataFrame, col: str) -> pd.DataFrame:
    '''Converts col to lowercase, removes non-letter characters, returns a copy.'''
    df = df.copy()
    df[col] = df[col].apply(_clean_message)
    return df


# ── 3. Train/test split ───────────────────────────────────────────────────────
def train_test_split(df: pd.DataFrame, train_frac: float = 0.8, random_state: int = 42):
    '''Shuffles and splits dataframe into train and test sets.'''
    df_shuffled = df.sample(frac=1, random_state=random_state)
    split = round(len(df_shuffled) * train_frac)
    return df_shuffled.iloc[:split], df_shuffled.iloc[split:]


# ── 4. Build word counts ──────────────────────────────────────────────────────
def build_word_counts(df: pd.DataFrame, col: str) -> dict:
    '''Builds a word frequency dictionary from a text column.'''
    counts: Counter = Counter()
    for row in df[col]:
        counts.update(row.split())
    return dict(counts)


def build_model(train_df: pd.DataFrame) -> dict:
    '''Builds all counts and priors needed for classification.'''
    if train_df.empty:
        raise ValueError("Training data is empty.")
    spam_df = train_df[train_df['label'] == 'spam']
    ham_df  = train_df[train_df['label'] == 'ham']

    spam_dict = build_word_counts(spam_df, 'text')
    ham_dict  = build_word_counts(ham_df,  'text')

    return {
        'spam_dict'   : spam_dict,
        'ham_dict'    : ham_dict,
        'spam_n_words': sum(spam_dict.values()),
        'ham_n_words' : sum(ham_dict.values()),
        'vocab_size'  : len(set(spam_dict.keys()) | set(ham_dict.keys())),
        'p_spam'      : spam_df.shape[0] / train_df.shape[0],
        'p_ham'       : ham_df.shape[0]  / train_df.shape[0],
    }


# ── 5. Naive Bayes classifier ─────────────────────────────────────────────────
def word_prob(word: str, dictionary: dict, n_words: int, vocab_size: int) -> float:
    '''Returns the Laplace-smoothed probability of a word given a class.'''
    return (dictionary.get(word, 0) + 1) / (n_words + vocab_size)


def classify(message: str, model: dict) -> str:
    '''Classifies a message as spam or ham using Naive Bayes with Laplace smoothing.'''
    words = _clean_message(message).split()
    if not words:
        return 'ham'
    log_prob_spam = math.log(model['p_spam'])
    log_prob_ham  = math.log(model['p_ham'])
    for word in words:
        log_prob_spam += math.log(word_prob(word, model['spam_dict'], model['spam_n_words'], model['vocab_size']))
        log_prob_ham  += math.log(word_prob(word, model['ham_dict'],  model['ham_n_words'],  model['vocab_size']))
    return 'spam' if log_prob_spam > log_prob_ham else 'ham'


# ── 6. Evaluate ───────────────────────────────────────────────────────────────
def evaluate(df: pd.DataFrame, model: dict) -> None:
    '''Prints overall accuracy, spam recall, and ham recall.'''
    df = df.copy()
    df['predicted'] = df['text'].apply(lambda x: classify(x, model))

    overall  = sum(df['predicted'] == df['label']) / df.shape[0]
    spam_rec = sum(df[df['label']=='spam']['predicted'] == 'spam') / sum(df['label'] == 'spam')
    ham_rec  = sum(df[df['label']=='ham']['predicted']  == 'ham')  / sum(df['label'] == 'ham')

    print(f"Overall accuracy : {overall:.1%}")
    print(f"Spam recall      : {spam_rec:.1%}")
    print(f"Ham recall       : {ham_rec:.1%}")


# ── 7. Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df                = load_data("spam.csv")
    df                = clean_text(df, 'text')
    train_df, test_df = train_test_split(df)
    model             = build_model(train_df)

    print("Train:")
    evaluate(train_df, model)
    print("\nTest:")
    evaluate(test_df, model)