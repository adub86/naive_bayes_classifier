import re
import math
import pandas as pd


# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv("spam.csv", encoding="latin-1")
df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})


# ── 2. Preprocess ─────────────────────────────────────────────────────────────
def clean_text(df: pd.DataFrame, col: str) -> pd.DataFrame:
    '''Accepts a dataframe, converts col to lowercase, drops non-letter
    characters, and returns a cleaned copy.'''
    df = df.copy()
    df[col] = df[col].str.lower()
    df[col] = df[col].apply(lambda x: re.sub(r'[^a-z\s]', '', x))
    return df

df = clean_text(df, 'text')


# ── 3. Build word counts ──────────────────────────────────────────────────────
spam_df = df[df['label'] == 'spam']
ham_df  = df[df['label'] == 'ham']

spam_dict = {}
for row in spam_df['text']:
    for word in row.split():
        spam_dict[word] = spam_dict.get(word, 0) + 1

ham_dict = {}
for row in ham_df['text']:
    for word in row.split():
        ham_dict[word] = ham_dict.get(word, 0) + 1

spam_n_words = sum(spam_dict.values())
ham_n_words  = sum(ham_dict.values())
vocab_size   = len(set(spam_dict.keys()) | set(ham_dict.keys()))

p_spam = spam_df.shape[0] / df.shape[0]
p_ham  = ham_df.shape[0]  / df.shape[0]


# ── 4. Naive Bayes classifier ─────────────────────────────────────────────────
def word_prob(word: str, dictionary: dict, n_words: int, vocab_size: int) -> float:
    '''Returns the Laplace-smoothed probability of a word given a class.'''
    return (dictionary.get(word, 0) + 1) / (n_words + vocab_size)


def classify(message: str, spam_dict: dict, ham_dict: dict,
             spam_n_words: int, ham_n_words: int,
             vocab_size: int, p_spam: float, p_ham: float) -> str:
    '''Classifies a message as spam or ham using Naive Bayes with Laplace smoothing.
    Uses log probabilities to avoid underflow.'''
    words = message.lower().split()
    log_prob_spam = math.log(p_spam)
    log_prob_ham  = math.log(p_ham)
    for word in words:
        log_prob_spam += math.log(word_prob(word, spam_dict, spam_n_words, vocab_size))
        log_prob_ham  += math.log(word_prob(word, ham_dict,  ham_n_words,  vocab_size))
    return 'spam' if log_prob_spam > log_prob_ham else 'ham'


# ── 5. Evaluate ───────────────────────────────────────────────────────────────
df['predicted'] = df['text'].apply(
    lambda x: classify(x, spam_dict, ham_dict, spam_n_words, ham_n_words, vocab_size, p_spam, p_ham)
)

overall  = sum(df['predicted'] == df['label']) / df.shape[0]
spam_rec = sum(df[df['label']=='spam']['predicted'] == 'spam') / spam_df.shape[0]
ham_rec  = sum(df[df['label']=='ham']['predicted']  == 'ham')  / ham_df.shape[0]

print(f"Overall accuracy : {overall:.1%}")
print(f"Spam recall      : {spam_rec:.1%}")
print(f"Ham recall       : {ham_rec:.1%}")

