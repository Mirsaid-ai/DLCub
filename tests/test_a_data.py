"""Role A regression tests for preprocessing, split isolation and the linear baseline."""
import pickle

import numpy as np
import pytest

from zsl import data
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


@pytest.fixture
def raw_world(monkeypatch):
    """Shuffled class names and image indices expose accidental sorting and leakage."""
    raw = data.Raw(
        features=np.arange(60, dtype=np.float32).reshape(10, 6),
        labels=np.array([3, 0, 1, 2, 3, 0, 1, 0, 3, 1]),
        image_files=[f"bird/image_{i}.jpg" for i in range(10)],
        class_names=["002.Val", "004.Train", "001.Test", "003.Train"],
        att=np.eye(4, dtype=np.float32),
        att_original=np.arange(16, dtype=np.float32).reshape(4, 4),
        locs={"train": np.array([6, 0, 2, 4]), "val": np.array([7, 1]),
              "trainval": np.array([6, 0, 2, 4, 7, 1]),
              "test_seen": np.array([5, 8, 9]), "test_unseen": np.array([3])},
        split_classes={"train": ["003.Train", "004.Train"],
                       "val": ["002.Val"], "test": ["001.Test"]},
    )
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()
    descriptions = [[f"common bird {word}"] * 10 for word in words]
    monkeypatch.setattr(data, "load_raw", lambda: raw)
    monkeypatch.setattr(data, "read_descriptions",
                        lambda source, idx: [descriptions[i] for i in idx])
    return raw, descriptions


@pytest.mark.parametrize("name,fit_key,eval_key,seen", [
    ("val", "train", "val", [8, 9]),
    ("test", "trainval", "test_unseen", [5, 8, 9]),
])
def test_stage_mapping_alignment_and_isolation(raw_world, name, fit_key, eval_key, seen):
    raw, descriptions = raw_world
    stage = data.load_stage(name)
    fit_idx, eval_idx = raw.locs[fit_key], raw.locs[eval_key]
    np.testing.assert_array_equal(stage.fit_classes, np.unique(raw.labels[fit_idx]))
    np.testing.assert_array_equal(stage.eval_classes, np.unique(raw.labels[eval_idx]))
    np.testing.assert_array_equal(stage.X_seen_heldout, raw.features[seen])
    assert np.isin(stage.y_seen_heldout, stage.fit_classes).all()
    expected_vocab = Vocab.build([s for i in fit_idx for s in descriptions[i]])
    assert stage.vocab.itos == expected_vocab.itos
    for idx, X, y, encoded, files in [
        (fit_idx, stage.X_train, stage.y_train, stage.desc_train, stage.files_train),
        (eval_idx, stage.X_eval, stage.y_eval, stage.desc_eval, stage.files_eval),
    ]:
        np.testing.assert_array_equal(X, raw.features[idx])
        np.testing.assert_array_equal(y, raw.labels[idx])
        assert files == [raw.image_files[i] for i in idx]
        assert encoded == [[expected_vocab.encode(s) for s in descriptions[i]] for i in idx]
    assert "delta" not in stage.vocab.stoi
    assert "india" not in stage.vocab.stoi
    if name == "val":
        assert "bravo" not in stage.vocab.stoi
        assert stage.desc_eval[0][0][-1] == 1
    np.testing.assert_allclose(stage.attributes, raw.att_original / 100)
    np.testing.assert_array_equal(stage.attributes_l2, raw.att)
    assert data.load_stage(name).vocab.itos == stage.vocab.itos


@pytest.mark.parametrize("name", ["val", "test"])
def test_stage_rejects_test_class_fitting(raw_world, name):
    raw, _ = raw_world
    raw.split_classes["train"].append("001.Test")
    with pytest.raises(AssertionError, match="test classes used for fitting"):
        data.load_stage(name)


def test_stage_rejects_test_images_hidden_in_fit_indices(raw_world):
    raw, _ = raw_world
    raw.locs["train"][0] = raw.locs["test_unseen"][0]
    with pytest.raises(AssertionError, match="test classes used for fitting"):
        data.load_stage("val")
