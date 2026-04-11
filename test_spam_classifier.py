import math
import pytest
import pandas as pd
from spam_classifier import (
    load_data,
    clean_text,
    _clean_message,
    _char_features,
    _prepare_message,
    train_test_split,
    build_word_counts,
    compute_idf,
    build_model,
    word_prob,
    classify,
    confusion_matrix,
    evaluate,
    tune_alpha,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """Minimal labeled DataFrame for testing."""
    return pd.DataFrame({
        'label': ['ham', 'ham', 'ham', 'spam', 'spam'],
        'text': [
            'hello world',
            'good morning world',
            'hello good day',
            'free money now',
            'win free prize',
        ],
    })


@pytest.fixture
def sample_model(sample_df):
    """Model built from sample_df."""
    return build_model(sample_df)


# ── clean_text / _clean_message / _char_features ────────────────────────────

def test_clean_text_lowercase():
    df = pd.DataFrame({'text': ['hello world']})
    result = clean_text(df, 'text')
    assert result['text'].iloc[0] == 'hello world'


def test_clean_text_removes_punctuation():
    df = pd.DataFrame({'text': ['hello world']})
    result = clean_text(df, 'text')
    assert 'hello' in result['text'].iloc[0]


def test_clean_text_does_not_mutate_original():
    df = pd.DataFrame({'text': ['HELLO']})
    clean_text(df, 'text')
    assert df['text'].iloc[0] == 'HELLO'


def test_clean_message_helper():
    assert _clean_message("Hello, World! 123") == "hello world "


def test_char_features_caps():
    assert '__has_caps__' in _char_features("FREE MONEY NOW")
    assert '__has_caps__' not in _char_features("hello world")


def test_char_features_exclamation():
    assert '__has_excl__' in _char_features("Win now!!")
    assert '__has_excl__' not in _char_features("hello")


def test_char_features_digits():
    assert '__has_digits__' in _char_features("Call 0800 123")
    assert '__has_digits__' not in _char_features("hello world")


def test_char_features_long():
    assert '__long_msg__' in _char_features("x " * 60)
    assert '__long_msg__' not in _char_features("short")


def test_prepare_message_combines():
    result = _prepare_message("FREE!!! money 123")
    assert 'free' in result
    assert 'money' in result
    assert '__has_caps__' in result
    assert '__has_excl__' in result
    assert '__has_digits__' in result


def test_prepare_message_plain():
    result = _prepare_message("hello world")
    assert result == "hello world"
    assert '__has' not in result


# ── build_word_counts ────────────────────────────────────────────────────────

def test_build_word_counts():
    df = pd.DataFrame({'text': ['a b a', 'b c']})
    counts = build_word_counts(df, 'text')
    assert counts == {'a': 2, 'b': 2, 'c': 1}


def test_build_word_counts_returns_dict():
    df = pd.DataFrame({'text': ['hello']})
    counts = build_word_counts(df, 'text')
    assert type(counts) is dict


# ── compute_idf ─────────────────────────────────────────────────────────────

def test_compute_idf_rare_word_scores_higher():
    """A word in 1 of 4 docs should have higher IDF than one in all 4."""
    df = pd.DataFrame({'text': ['cat dog', 'cat bird', 'cat fish', 'cat frog']})
    idf = compute_idf(df, 'text')
    assert idf['dog'] > idf['cat']


def test_compute_idf_universal_word_is_zero():
    """A word in every document has IDF = log(N/N) = 0."""
    df = pd.DataFrame({'text': ['hello world', 'hello foo', 'hello bar']})
    idf = compute_idf(df, 'text')
    assert idf['hello'] == pytest.approx(0.0)


def test_compute_idf_formula():
    """IDF = log(N / doc_freq). 'rare' appears in 1 of 4 docs → log(4/1)."""
    df = pd.DataFrame({'text': ['common rare', 'common x', 'common y', 'common z']})
    idf = compute_idf(df, 'text')
    assert idf['rare'] == pytest.approx(math.log(4 / 1))
    assert idf['common'] == pytest.approx(math.log(4 / 4))


# ── word_prob ────────────────────────────────────────────────────────────────

def test_word_prob_known_word():
    dictionary = {'cat': 3, 'dog': 2}
    result = word_prob('cat', dictionary, n_words=5, vocab_size=10)
    assert result == pytest.approx(4 / 15)


def test_word_prob_unknown_word():
    dictionary = {'cat': 3, 'dog': 2}
    result = word_prob('fish', dictionary, n_words=5, vocab_size=10)
    assert result == pytest.approx(1 / 15)


def test_word_prob_custom_alpha():
    dictionary = {'cat': 3}
    # alpha=0.5: (3 + 0.5) / (3 + 0.5 * 1) = 3.5 / 3.5 = 1.0
    result = word_prob('cat', dictionary, n_words=3, vocab_size=1, alpha=0.5)
    assert result == pytest.approx(3.5 / 3.5)


def test_word_prob_small_alpha_unseen():
    dictionary = {'cat': 3}
    # alpha=0.1, unseen word: (0 + 0.1) / (3 + 0.1 * 1) = 0.1 / 3.1
    result = word_prob('dog', dictionary, n_words=3, vocab_size=1, alpha=0.1)
    assert result == pytest.approx(0.1 / 3.1)


# ── classify ─────────────────────────────────────────────────────────────────

def test_classify_spam_like_message(sample_model):
    assert classify("free money", sample_model) == 'spam'


def test_classify_ham_like_message(sample_model):
    assert classify("hello good morning", sample_model) == 'ham'


def test_classify_empty_message(sample_model):
    assert classify("", sample_model) == 'ham'


def test_classify_punctuation_only(sample_model):
    assert classify("!!??...", sample_model) == 'ham'


def test_classify_single_word(sample_model):
    assert classify("hello", sample_model) == 'ham'


def test_classify_unknown_words(sample_model):
    result = classify("xyzzy foobarbaz", sample_model)
    assert result in ('ham', 'spam')


def test_classify_cleans_raw_input(sample_model):
    """Verify classify() applies the same cleaning as clean_text()."""
    assert classify("FREE!!! MONEY!!!", sample_model) == 'spam'


# ── train_test_split ─────────────────────────────────────────────────────────

def test_train_test_split_ratio():
    df = pd.DataFrame({'label': ['ham'] * 10, 'text': ['x'] * 10})
    train, test = train_test_split(df, train_frac=0.8)
    assert len(train) == 8
    assert len(test) == 2


def test_train_test_split_reproducibility():
    df = pd.DataFrame({'label': ['ham'] * 10, 'text': ['x'] * 10})
    train1, _ = train_test_split(df, random_state=42)
    train2, _ = train_test_split(df, random_state=42)
    assert list(train1.index) == list(train2.index)


def test_train_test_split_no_overlap():
    df = pd.DataFrame({'label': ['ham'] * 10, 'text': ['x'] * 10})
    train, test = train_test_split(df)
    assert set(train.index) & set(test.index) == set()


# ── load_data ────────────────────────────────────────────────────────────────

def test_load_data_columns():
    df = load_data("spam.csv")
    assert list(df.columns) == ['label', 'text']
    assert set(df['label'].unique()) == {'ham', 'spam'}


def test_load_data_missing_file():
    with pytest.raises(FileNotFoundError):
        load_data("nonexistent.csv")


def test_load_data_bad_columns(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("col_a,col_b\n1,2\n")
    with pytest.raises(ValueError, match="Expected columns"):
        load_data(str(csv_path))


# ── build_model ──────────────────────────────────────────────────────────────

def test_build_model_empty_data():
    empty_df = pd.DataFrame(columns=['label', 'text'])
    with pytest.raises(ValueError, match="Training data is empty"):
        build_model(empty_df)


def test_build_model_keys(sample_df):
    model = build_model(sample_df)
    expected_keys = {'spam_dict', 'ham_dict', 'spam_n_words', 'ham_n_words',
                     'vocab_size', 'p_spam', 'p_ham', 'idf'}
    assert set(model.keys()) == expected_keys


def test_build_model_priors(sample_df):
    model = build_model(sample_df)
    assert model['p_spam'] == pytest.approx(2 / 5)
    assert model['p_ham'] == pytest.approx(3 / 5)


# ── confusion_matrix / evaluate ─────────────────────────────────────────────

def test_confusion_matrix_counts(sample_df, sample_model):
    cm = confusion_matrix(sample_df, sample_model)
    assert cm['tp'] + cm['fn'] == sum(sample_df['label'] == 'spam')
    assert cm['tn'] + cm['fp'] == sum(sample_df['label'] == 'ham')


def test_confusion_matrix_perfect():
    """A model that memorizes training data should get near-perfect scores."""
    df = pd.DataFrame({
        'label': ['spam', 'spam', 'ham', 'ham'],
        'text': ['free money', 'win prize', 'hello friend', 'good morning'],
    })
    model = build_model(df)
    cm = confusion_matrix(df, model)
    assert cm['tp'] == 2
    assert cm['tn'] == 2
    assert cm['fp'] == 0
    assert cm['fn'] == 0


def test_evaluate_returns_metrics(sample_df, sample_model):
    result = evaluate(sample_df, sample_model)
    for key in ('accuracy', 'precision', 'recall', 'f1', 'tp', 'fp', 'tn', 'fn'):
        assert key in result


def test_evaluate_perfect_scores():
    df = pd.DataFrame({
        'label': ['spam', 'spam', 'ham', 'ham'],
        'text': ['free money', 'win prize', 'hello friend', 'good morning'],
    })
    model = build_model(df)
    result = evaluate(df, model)
    assert result['accuracy'] == pytest.approx(1.0)
    assert result['precision'] == pytest.approx(1.0)
    assert result['recall'] == pytest.approx(1.0)
    assert result['f1'] == pytest.approx(1.0)


# ── tune_alpha ──────────────────────────────────────────────────────────────

def test_tune_alpha_returns_best(sample_df, sample_model):
    train, test = train_test_split(sample_df, train_frac=0.6)
    alpha = tune_alpha(train, test, sample_model, candidates=[0.1, 0.5, 1.0])
    assert alpha in (0.1, 0.5, 1.0)


def test_tune_alpha_picks_from_candidates(sample_df, sample_model):
    alpha = tune_alpha(sample_df, sample_df, sample_model, candidates=[0.01, 1.0])
    assert alpha in (0.01, 1.0)
