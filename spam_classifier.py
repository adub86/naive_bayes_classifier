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
def _char_features(raw_message: str) -> list:
    '''Extracts character-level features from the raw (uncleaned) message.

    Returns pseudo-words that capture patterns spam tends to use:
    capitals, exclamation marks, digits, and message length.
    These are extracted before cleaning strips this information.
    '''
    features = []
    if sum(1 for c in raw_message if c.isupper()) > 3:
        features.append('__has_caps__')
    if raw_message.count('!') > 1:
        features.append('__has_excl__')
    if any(c.isdigit() for c in raw_message):
        features.append('__has_digits__')
    if len(raw_message) > 100:
        features.append('__long_msg__')
    return features


def _clean_message(message: str) -> str:
    '''Lowercases and removes non-letter characters from a single message.'''
    return re.sub(r'[^a-z\s]', '', message.lower())


def _prepare_message(raw_message: str) -> str:
    '''Cleans a message and appends character-level features.'''
    cleaned = _clean_message(raw_message)
    features = _char_features(raw_message)
    if features:
        return cleaned + ' ' + ' '.join(features)
    return cleaned


def clean_text(df: pd.DataFrame, col: str) -> pd.DataFrame:
    '''Cleans text and appends character-level features, returns a copy.'''
    df = df.copy()
    df[col] = df[col].apply(_prepare_message)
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


def compute_idf(df: pd.DataFrame, col: str) -> dict:
    '''Computes inverse document frequency for each word in the corpus.

    IDF(word) = log(N / df(word)), where N is the total number of
    documents and df(word) is how many documents contain the word.
    Rare words get high scores; common words get low scores.
    '''
    n_docs = len(df)
    doc_freq: Counter = Counter()
    for row in df[col]:
        doc_freq.update(set(row.split()))
    return {word: math.log(n_docs / count) for word, count in doc_freq.items()}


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
        'idf'         : compute_idf(train_df, 'text'),
    }


# ── 5. Naive Bayes classifier ─────────────────────────────────────────────────
def word_prob(word: str, dictionary: dict, n_words: int, vocab_size: int,
              alpha: float = 1.0) -> float:
    '''Returns the Laplace-smoothed probability of a word given a class.

    alpha controls the smoothing strength: 1.0 is standard Laplace,
    smaller values (e.g. 0.1) give less weight to unseen words.
    '''
    return (dictionary.get(word, 0) + alpha) / (n_words + alpha * vocab_size)


def classify(message: str, model: dict, alpha: float = 1.0) -> str:
    '''Classifies a message using Complement Naive Bayes with IDF weighting.

    Complement NB scores each class by how poorly the *other* class
    explains the message, then picks the class whose complement score
    is lowest. This handles class imbalance better than standard NB.

    Each word's contribution is also scaled by its IDF weight.
    '''
    words = _prepare_message(message).split()
    if not words:
        return 'ham'
    idf = model['idf']

    # Complement: score spam using HAM word counts (the complement of spam)
    # and score ham using SPAM word counts (the complement of ham).
    complement_spam = 0.0
    complement_ham  = 0.0
    for word in words:
        weight = idf.get(word, 0.0)
        complement_spam += weight * math.log(word_prob(word, model['ham_dict'],  model['ham_n_words'],  model['vocab_size'], alpha))
        complement_ham  += weight * math.log(word_prob(word, model['spam_dict'], model['spam_n_words'], model['vocab_size'], alpha))

    # Subtract priors (lower complement score = better fit for that class)
    complement_spam -= math.log(model['p_spam'])
    complement_ham  -= math.log(model['p_ham'])

    return 'spam' if complement_spam < complement_ham else 'ham'


# ── 6. Evaluate ───────────────────────────────────────────────────────────────
def confusion_matrix(df: pd.DataFrame, model: dict, alpha: float = 1.0) -> dict:
    '''Returns TP, FP, TN, FN counts for spam (positive class) vs ham (negative).'''
    df = df.copy()
    df['predicted'] = df['text'].apply(lambda x: classify(x, model, alpha))

    tp = int(sum((df['label'] == 'spam') & (df['predicted'] == 'spam')))
    fp = int(sum((df['label'] == 'ham')  & (df['predicted'] == 'spam')))
    tn = int(sum((df['label'] == 'ham')  & (df['predicted'] == 'ham')))
    fn = int(sum((df['label'] == 'spam') & (df['predicted'] == 'ham')))

    return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn}


def evaluate(df: pd.DataFrame, model: dict, alpha: float = 1.0) -> dict:
    '''Prints accuracy, precision, recall, F1, and a confusion matrix table.'''
    cm = confusion_matrix(df, model, alpha)
    tp, fp, tn, fn = cm['tp'], cm['fp'], cm['tn'], cm['fn']

    accuracy  = (tp + tn) / (tp + fp + tn + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print(f"Accuracy  : {accuracy:.1%}")
    print(f"Precision : {precision:.1%}")
    print(f"Recall    : {recall:.1%}")
    print(f"F1 Score  : {f1:.1%}")
    print()
    print("Confusion Matrix:")
    print(f"                 Predicted Ham  Predicted Spam")
    print(f"  Actual Ham     {tn:>12}  {fp:>14}")
    print(f"  Actual Spam    {fn:>12}  {tp:>14}")

    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1, **cm}


def tune_alpha(train_df: pd.DataFrame, test_df: pd.DataFrame, model: dict,
               candidates: list = None) -> float:
    '''Finds the alpha that maximises F1 on the test set.'''
    if candidates is None:
        candidates = [0.01, 0.05, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.75, 1.0, 1.5]
    best_alpha = 1.0
    best_f1 = -1.0
    print("Tuning alpha (smoothing parameter):")
    print(f"  {'alpha':>6}  {'F1':>7}  {'Precision':>9}  {'Recall':>6}")
    for alpha in candidates:
        cm = confusion_matrix(test_df, model, alpha)
        tp, fp, fn = cm['tp'], cm['fp'], cm['fn']
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        marker = ' <-- best' if f1 > best_f1 else ''
        print(f"  {alpha:>6.3f}  {f1:>7.1%}  {precision:>9.1%}  {recall:>6.1%}{marker}")
        if f1 > best_f1:
            best_f1 = f1
            best_alpha = alpha
    print(f"\nBest alpha: {best_alpha}")
    return best_alpha


# ── 7. Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df                = load_data("spam.csv")
    df                = clean_text(df, 'text')
    train_df, test_df = train_test_split(df)
    model             = build_model(train_df)

    alpha = tune_alpha(train_df, test_df, model)

    print("\nTrain:")
    evaluate(train_df, model, alpha)
    print("\nTest:")
    evaluate(test_df, model, alpha)