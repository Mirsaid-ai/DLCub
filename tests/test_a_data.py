"""Role A regression tests for preprocessing, split isolation and the linear baseline."""
import pickle

import numpy as np

from zsl.text import PAD, UNK, Vocab, fit_tfidf, tokenize


def test_tokenize_uses_lowercase_words():
    assert tokenize("A RED-winged bird, with 2 spots!") == [
        "a", "red", "winged", "bird", "with", "spots"]
    assert tokenize("123 ...") == []


def test_vocab_counts_orders_and_encodes_unknown_words():
    sentences = ["red bird blue", "blue bird red", "bird rare"]
    vocab = Vocab.build(sentences)
    assert vocab.itos == [PAD, UNK, "bird", "blue", "red"]
    assert vocab.encode("RARE blue unseen") == [1, 3, 1]
    assert len(vocab) == max(vocab.stoi.values()) + 1
    assert Vocab.build(list(reversed(sentences))).itos == vocab.itos
    assert Vocab(itos=vocab.itos).encode("red") == [4]


def test_vocab_truncates_without_padding():
    vocab = Vocab.build(["bird bird"])
    assert vocab.encode("bird " * 45) == [2] * 30
    assert vocab.encode("bird") == [2]
    assert vocab.encode("") == []
    assert Vocab.build(["once"]).itos == [PAD, UNK]


def test_tfidf_uses_encoded_ids_and_never_fits_eval_tokens():
    vec = fit_tfidf([[2, 2, 1], [2, 3, 1], [3]])
    assert set(vec.vocabulary_) == {"1", "2", "3"}
    idf = vec.idf_.copy()
    result = vec.transform([[2, 999], [999]])
    assert result[0, vec.vocabulary_["2"]] == 1
    assert result[1].nnz == 0
    assert "999" not in vec.vocabulary_
    np.testing.assert_array_equal(vec.idf_, idf)
    restored = pickle.loads(pickle.dumps(vec))
    np.testing.assert_allclose(restored.transform([[1, 2]]).toarray(),
                               vec.transform([[1, 2]]).toarray())
