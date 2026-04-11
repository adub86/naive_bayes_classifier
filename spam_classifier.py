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
STOP_WORDS = frozenset(
    'i me my myself we our ours ourselves you your yours yourself yourselves '
    'he him his himself she her hers herself it its itself they them their '
    'theirs themselves what which who whom this that these those am is are was '
    'were be been being have has had having do does did doing a an the and but '
    'if or because as until while of at by for with about against between '
    'through during before after above below to from up down in out on off '
    'over under again further then once here there when where why how all any '
    'both each few more most other some such no nor not only own same so than '
    'too very s t can will just don should now d ll m o re ve y'.split()
)


def _clean_message(message: str) -> str:
    '''Lowercases, removes non-letter characters, and strips stop words.'''
    text = re.sub(r'[^a-z\s]', '', message.lower())
    return ' '.join(w for w in text.split() if w not in STOP_WORDS)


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
def confusion_matrix(df: pd.DataFrame, model: dict) -> dict:
    '''Returns TP, FP, TN, FN counts for spam (positive class) vs ham (negative).'''
    df = df.copy()
    df['predicted'] = df['text'].apply(lambda x: classify(x, model))

    tp = int(sum((df['label'] == 'spam') & (df['predicted'] == 'spam')))
    fp = int(sum((df['label'] == 'ham')  & (df['predicted'] == 'spam')))
    tn = int(sum((df['label'] == 'ham')  & (df['predicted'] == 'ham')))
    fn = int(sum((df['label'] == 'spam') & (df['predicted'] == 'ham')))

    return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn}


def evaluate(df: pd.DataFrame, model: dict) -> dict:
    '''Prints accuracy, precision, recall, F1, and a confusion matrix table.'''
    cm = confusion_matrix(df, model)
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