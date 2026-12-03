"""Role A regression tests for preprocessing, split isolation and the linear baseline."""
import pickle
import copy

import numpy as np
import pytest
from scipy import sparse

from zsl import data
from zsl.cca import PCACCA, _CenteredPCA
from zsl.predictions import load_predictions, predict_classes, save_predictions
from zsl.text import PAD, UNK, Vocab, fit_tfidf, tokenize

needs_data = pytest.mark.skipif(not (data.RAW_DIR / "xlsa17").exists(),
                                reason="run scripts/download_data.sh")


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


def test_pcacca_is_classical_regularized_cca_and_normalizes_outputs():
    rng = np.random.default_rng(4)
    latent = rng.normal(size=(80, 3))
    X = latent @ rng.normal(size=(3, 12)) + rng.normal(scale=0.05, size=(80, 12))
    Y = latent @ rng.normal(size=(3, 7)) + rng.normal(scale=0.05, size=(80, 7))
    model = PCACCA(8, 6, 99, 0.1, side="attr").fit(X, Y)
    assert model.effective_components == 6
    assert model.num_trainable() == 0 and not model.has_text
    assert model.encode_texts([[2]]) is None
    for output in (model.encode_images(X), model.encode_other(Y)):
        assert output.shape == (80, 6)
        np.testing.assert_allclose(np.linalg.norm(output, axis=1), 1, atol=1e-10)
    xp = model.image_pca.transform(X) - model.mean_x
    yp = model.other_pca.transform(Y) - model.mean_y
    Cxx = xp.T @ xp / 79 + 0.1 * np.eye(8)
    Cyy = yp.T @ yp / 79 + 0.1 * np.eye(6)
    Cxy = xp.T @ yp / 79
    np.testing.assert_allclose(model.Wx.T @ Cxx @ model.Wx, np.eye(6), atol=1e-9)
    np.testing.assert_allclose(model.Wy.T @ Cyy @ model.Wy, np.eye(6), atol=1e-9)
    np.testing.assert_allclose(model.Wx.T @ Cxy @ model.Wy,
                               np.diag(model.canonical_correlations[:6]), atol=1e-9)


def test_pcacca_clips_attribute_rank_and_sample_count():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 12))
    attributes = np.repeat(rng.normal(size=(4, 10)), 10, axis=0)
    model = PCACCA(100, 100, 100, 0, side="attr").fit(X, attributes)
    assert model.effective_other_pca == model.effective_components == 3
    small = PCACCA(99, 99, 99, 0.1).fit(X[:3], rng.normal(size=(3, 10)))
    assert small.effective_components == 2
    with pytest.raises(ValueError, match="nonconstant"):
        PCACCA(2, 2, 2, 0.1).fit(np.ones((4, 3)), np.ones((4, 3)))


def test_sparse_pca_is_centered_and_matches_dense_pca_without_densifying(monkeypatch):
    values = np.random.default_rng(5).normal(size=(40, 15)) + 8
    matrix = sparse.csr_matrix(values)
    dense_pca, sparse_pca = _CenteredPCA(), _CenteredPCA()
    dense_scores = dense_pca.fit_transform(values, 4)

    def reject_dense(*args, **kwargs):
        raise AssertionError("Sparse corpus must not be densified")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", reject_dense)
    scores = sparse_pca.fit_transform(matrix, 4)
    np.testing.assert_allclose(scores.mean(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(scores, dense_scores, atol=1e-8)


@pytest.mark.parametrize("side", ["desc", "attr"])
def test_pcacca_stage_prototypes_and_eval_isolation(raw_world, side):
    raw, _ = raw_world
    rng = np.random.default_rng(11)
    raw.features = rng.normal(size=raw.features.shape)
    raw.att_original = rng.uniform(0, 100, size=raw.att_original.shape)
    stage = data.load_stage("val")
    model = PCACCA(3, 3, 3, 0.01, side=side).fit_stage(stage, raw)
    class_ids = np.concatenate((stage.eval_classes, stage.fit_classes[::-1]))
    prototypes = model.class_prototypes(class_ids)
    np.testing.assert_allclose(np.linalg.norm(prototypes, axis=1), 1, atol=1e-10)
    if side == "desc":
        expected = []
        for class_id in class_ids:
            tokens = [sentence for pool, labels in ((stage.desc_train, stage.y_train),
                                                     (stage.desc_eval, stage.y_eval))
                      for sentences, owner in zip(pool, labels) if owner == class_id
                      for sentence in sentences]
            mean = model.encode_texts(tokens).mean(axis=0)
            expected.append(mean / np.linalg.norm(mean))
        np.testing.assert_allclose(prototypes, expected)
        assert model.encode_texts([]).shape == (0, model.effective_components)
    else:
        assert model.effective_components <= len(stage.fit_classes) - 1
        np.testing.assert_allclose(prototypes, model.encode_other(stage.attributes[class_ids]))

    changed = copy.deepcopy(stage)
    changed.X_eval[:] = 1e9
    changed.attributes[changed.eval_classes] = 1e9
    changed.desc_eval = [[[999999, 999999]] for _ in changed.y_eval]
    refit = PCACCA(3, 3, 3, 0.01, side=side).fit_stage(changed, raw)
    np.testing.assert_allclose(refit.Wx, model.Wx)
    np.testing.assert_allclose(refit.Wy, model.Wy)
    np.testing.assert_allclose(refit.image_pca.mean_, model.image_pca.mean_)
    if side == "desc":
        assert refit.tfidf.vocabulary_ == model.tfidf.vocabulary_
        np.testing.assert_array_equal(refit.tfidf.idf_, model.tfidf.idf_)


def test_pcacca_stage_checks_actual_fit_labels_before_fitting(raw_world, monkeypatch):
    raw, _ = raw_world
    stage = data.load_stage("val")
    stage.y_train[0] = 2

    def reject_fit(*args, **kwargs):
        raise AssertionError("A transform was fitted before checking class IDs")

    monkeypatch.setattr(_CenteredPCA, "fit_transform", reject_fit)
    with pytest.raises(AssertionError, match="test classes used for fitting"):
        PCACCA(2, 2, 2, 0.1).fit_stage(stage, raw)


def test_pcacca_unequal_description_counts_match_explicit_pairs(raw_world):
    raw, _ = raw_world
    raw.features = np.random.default_rng(9).normal(size=raw.features.shape)
    stage = data.load_stage("val")
    stage.desc_train = [sentences[:count] for count, sentences in enumerate(stage.desc_train, 1)]
    model = PCACCA(2, 2, 2, 0.1).fit_stage(stage, raw)
    counts = [len(sentences) for sentences in stage.desc_train]
    tokens = [sentence for sentences in stage.desc_train for sentence in sentences]
    explicit = PCACCA(2, 2, 2, 0.1).fit(np.repeat(stage.X_train, counts, axis=0),
                                       model.tfidf.transform(tokens))
    np.testing.assert_allclose(model.encode_images(stage.X_train),
                               explicit.encode_images(stage.X_train), atol=1e-10)


@pytest.fixture(scope="module")
def real_raw():
    return data.load_raw()


@pytest.fixture(scope="module", params=["val", "test"])
def real_stage(request):
    return data.load_stage(request.param)


@needs_data
def test_real_stage_shapes_and_classes(real_stage, real_raw):
    stage, raw = real_stage, real_raw
    n_train, n_eval, n_fit = (4702, 2355, 100) if stage.name == "val" else (7057, 2967, 150)
    assert stage.X_train.shape == (n_train, 2048)
    assert stage.X_eval.shape == (n_eval, 2048)
    assert len(stage.fit_classes) == n_fit and len(stage.eval_classes) == 50
    assert stage.fit_classes.dtype == stage.eval_classes.dtype == np.int64
    np.testing.assert_array_equal(np.unique(stage.y_train), stage.fit_classes)
    np.testing.assert_array_equal(np.unique(stage.y_eval), stage.eval_classes)
    assert not np.intersect1d(stage.fit_classes, stage.eval_classes).size
    data.assert_no_test_classes(raw, stage.fit_classes)
    np.testing.assert_allclose(stage.attributes, raw.att_original / 100)
    np.testing.assert_array_equal(stage.attributes_l2, raw.att)


@needs_data
def test_real_seen_heldout_contains_only_fit_classes(real_stage, real_raw):
    stage, raw = real_stage, real_raw
    seen_idx = raw.locs["test_seen"]
    assert len(np.unique(raw.labels[seen_idx])) == 150
    expected_idx = seen_idx[np.isin(raw.labels[seen_idx], stage.fit_classes)]
    np.testing.assert_array_equal(stage.X_seen_heldout, raw.features[expected_idx])
    np.testing.assert_array_equal(stage.y_seen_heldout, raw.labels[expected_idx])
    assert np.isin(stage.y_seen_heldout, stage.fit_classes).all()
    if stage.name == "val":
        assert not np.isin(stage.y_seen_heldout, stage.eval_classes).any()
        assert len(stage.y_seen_heldout) < 1764
        assert len(np.unique(stage.y_seen_heldout)) == 100
    else:
        assert stage.X_seen_heldout.shape == (1764, 2048)
        assert len(np.unique(stage.y_seen_heldout)) == 150


@needs_data
def test_real_vocabulary_and_every_description_are_fit_only_and_aligned(real_stage, real_raw):
    stage, raw = real_stage, real_raw
    fit_idx = raw.locs["train" if stage.name == "val" else "trainval"]
    eval_idx = raw.locs["val" if stage.name == "val" else "test_unseen"]
    fit_sentences = data.read_descriptions(raw, fit_idx)
    rebuilt = Vocab.build([sentence for sentences in fit_sentences for sentence in sentences])
    assert stage.vocab.itos == rebuilt.itos
    for idx, X, y, descriptions, files, sentences in [
        (fit_idx, stage.X_train, stage.y_train, stage.desc_train, stage.files_train, fit_sentences),
        (eval_idx, stage.X_eval, stage.y_eval, stage.desc_eval, stage.files_eval,
         data.read_descriptions(raw, eval_idx)),
    ]:
        assert len(idx) == len(X) == len(y) == len(descriptions) == len(files)
        np.testing.assert_array_equal(X, raw.features[idx])
        np.testing.assert_array_equal(y, raw.labels[idx])
        assert files == [raw.image_files[i] for i in idx]
        assert descriptions == [[rebuilt.encode(sentence) for sentence in group] for group in sentences]
        for filename, class_id, group in zip(files, y, descriptions):
            assert filename.split("/")[0] == raw.class_names[class_id]
            assert len(group) == 10
            assert all(len(tokens) <= 30 for tokens in group)
            assert all(0 <= token < len(stage.vocab) for tokens in group for token in tokens)


@needs_data
def test_real_description_class_listing_ignores_non_directories(real_raw):
    directories = {entry.name for entry in data.TEXT_DIR.iterdir() if entry.is_dir()}
    assert len(directories) == 200
    assert directories == set(real_raw.class_names)


def test_predictions_return_class_ids_instead_of_prototype_positions():
    class Model:
        def class_prototypes(self, class_ids):
            return np.array([[1., 0.], [0., 1.]])

        def encode_images(self, X):
            return X

    model = Model()
    X = np.array([[0., 1.], [1., 0.], [0.5, 0.5]])
    np.testing.assert_array_equal(predict_classes(model, X, np.array([19, 3])), [3, 19, 19])
    assert predict_classes(model, X[:0], np.array([19, 3])).shape == (0,)
    with pytest.raises(ValueError, match="nonempty and unique"):
        predict_classes(model, X, np.array([3, 3]))


def test_prediction_archive_preserves_files_labels_and_candidate_order(tmp_path):
    files = ["003.Bird/a photo.jpg", "019.Bird/b.jpg"]
    candidates = np.array([19, 3, 42])
    path = save_predictions("pcacca_desc", "val", 0, files, np.array([3, 19]),
                            np.array([19, 42]), root=tmp_path, class_ids=candidates)
    assert path == tmp_path / "pcacca_desc" / "val" / "seed0_predictions.npz"
    result = load_predictions("pcacca_desc", "val", 0, root=tmp_path)
    assert result["image_files"].tolist() == files
    assert result["image_files"].dtype.kind == "U"
    np.testing.assert_array_equal(result["y_true"], [3, 19])
    np.testing.assert_array_equal(result["y_pred"], [19, 42])
    np.testing.assert_array_equal(result["class_ids"], candidates)
    save_predictions("pcacca_attr", "val", 0, files, np.array([3, 19]),
                     np.array([19, 19]), root=tmp_path)
    np.testing.assert_array_equal(load_predictions("pcacca_attr", "val", 0, root=tmp_path)["class_ids"],
                                  [3, 19])


def test_prediction_archive_rejects_misaligned_or_invalid_labels(tmp_path):
    with pytest.raises(ValueError, match="matching lengths"):
        save_predictions("x", "val", 0, ["a.jpg"], np.array([1, 2]), np.array([1]), root=tmp_path)
    with pytest.raises(ValueError, match="belong to class_ids"):
        save_predictions("x", "val", 0, ["a.jpg"], np.array([1]), np.array([2]), root=tmp_path)
    with pytest.raises(ValueError, match="integer array"):
        save_predictions("x", "val", 0, ["a.jpg"], np.array([1.5]), np.array([1]), root=tmp_path)


def test_temporary_accuracy_is_macro_averaged():
    from scripts.run_cca import _tmp_accuracy

    assert _tmp_accuracy(np.array([3] * 9 + [19]), np.array([3] * 10), np.array([19, 3])) == 0.5
    with pytest.raises(ValueError, match="No evaluation images"):
        _tmp_accuracy(np.array([3]), np.array([3]), np.array([3, 19]))


def test_cca_validation_script_rejects_test_stage_before_fitting(raw_world, monkeypatch):
    from scripts.run_cca import run_once

    raw, _ = raw_world
    stage = data.load_stage("test")

    def reject_fit(*args, **kwargs):
        raise AssertionError("Test stage reached fitting")

    monkeypatch.setattr(PCACCA, "fit_stage", reject_fit)
    with pytest.raises(ValueError, match="validation stage"):
        run_once(stage, raw, "desc", 2, 2, 2, 0.1)


def test_sweep_truncation_matches_a_separate_fit_and_rebuilds_prototypes(raw_world):
    from scripts.run_cca import _with_components

    raw, _ = raw_world
    raw.features = np.random.default_rng(19).normal(size=raw.features.shape)
    stage = data.load_stage("val")
    full = PCACCA(3, 3, 3, 0.1).fit_stage(stage, raw)
    view = _with_components(full, 2)
    separate = PCACCA(3, 3, 2, 0.1).fit_stage(stage, raw)
    assert full.effective_components == full.Wx.shape[1] == 3
    np.testing.assert_allclose(view.encode_images(stage.X_eval), separate.encode_images(stage.X_eval))
    np.testing.assert_allclose(view.class_prototypes(stage.eval_classes),
                               separate.class_prototypes(stage.eval_classes))


def test_small_validation_sweep_saves_all_trials_and_selects_from_json(raw_world, tmp_path):
    import json
    from scripts.run_cca import run_sweep
    from zsl.results import load_results

    raw, _ = raw_world
    raw.features = np.random.default_rng(21).normal(size=raw.features.shape)
    stage = data.load_stage("val")
    selected = run_sweep(stage, raw, sides=("desc",), n_other_pca=2,
                         components=(1, 2), regs=(0.01, 0.1), image_dims=(2, 3), root=tmp_path)
    records = load_results(split="val", root=tmp_path)
    assert selected["trials"] == len(records) == 8
    assert selected["selected"]["desc"]["val_acc"] == max(row["metrics"]["acc"] for row in records)
    assert selected["test_evaluated"] is False
    assert json.loads((tmp_path / "cca_val_selection.json").read_text()) == selected
    assert all(row["extra"]["metrics_scope"] == "temporary_per_class_top1_only" for row in records)
    assert all(row["metrics"]["p50"] is None for row in records)


def test_ablation_c_plan_covers_all_72_matched_configurations():
    from itertools import product
    from scripts.sweep_ablation_c import build_runs
    from zsl.train import TrainConfig

    base = TrainConfig(lr=3e-4, batch_size=64, max_epochs=80, patience=7)
    runs = build_runs(base)
    assert len(runs) == len({(name, seed) for name, seed, _ in runs}) == 72
    actual = {(cfg.text, cfg.desc_per_image, cfg.image_fraction, seed) for _, seed, cfg in runs}
    assert actual == set(product(("lstm", "bow"), (1, 2, 5, 10), (0.25, 0.5, 1.0), (0, 1, 2)))
    for _, _, cfg in runs:
        assert cfg.lr == base.lr and cfg.batch_size == base.batch_size
        assert cfg.max_epochs == base.max_epochs and cfg.patience == base.patience
        assert cfg.method == base.method and cfg.epochs is None
    assert base.text == "lstm" and base.desc_per_image == 10 and base.image_fraction == 1.0
    with pytest.raises(ValueError, match="text method"):
        build_runs(TrainConfig(method="class"))


def test_ablation_c_blocks_before_data_loading_when_metrics_are_a_stub(monkeypatch):
    from scripts import sweep_ablation_c as ablation
    from zsl.train import TrainConfig

    def stub(*args, **kwargs):
        raise NotImplementedError("C")

    def reject_start(*args, **kwargs):
        raise AssertionError("Ablation started before owner C's evaluator was ready")

    monkeypatch.setattr(ablation.metrics, "evaluate", stub)
    monkeypatch.setattr(ablation, "load_stage", reject_start)
    monkeypatch.setattr(ablation, "fit", reject_start)
    with pytest.raises(RuntimeError, match="No training has started"):
        ablation.run_ablation(TrainConfig())


def test_explicit_accuracy_only_mode_passes_a_real_accuracy_callback(raw_world, monkeypatch):
    from scripts import sweep_ablation_c as ablation
    from zsl.train import TrainConfig

    raw, _ = raw_world
    stage = data.load_stage("val")
    monkeypatch.setattr(ablation, "load_stage", lambda name: stage)
    monkeypatch.setattr(ablation, "load_raw", lambda: raw)

    class ReachedTraining(Exception):
        pass

    class Model:
        def encode_images(self, X):
            return np.ones((len(X), 1))

        def class_prototypes(self, classes):
            return np.ones((len(classes), 1))

    def reject_shared(*args, **kwargs):
        raise AssertionError("Accuracy-only mode called owner C's stub")

    def check_fit(cfg, input_stage, seed, eval_fn):
        assert cfg.text == "bow" and seed == 0 and input_stage is stage
        assert eval_fn(Model()) == 1.0
        raise ReachedTraining

    monkeypatch.setattr(ablation.metrics, "evaluate", reject_shared)
    monkeypatch.setattr(ablation, "fit", check_fit)
    with pytest.raises(ReachedTraining):
        ablation.run_ablation(TrainConfig(), accuracy_only=True, texts=("bow",),
                              counts=(10,), fractions=(1.0,), seeds=(0,))


@pytest.mark.parametrize("side", ["desc", "attr"])
def test_validation_embedding_cache_preserves_metric_inputs(raw_world, tmp_path, side):
    from scripts.validation_artifacts import collect_embeddings, metric_inputs, save_embeddings

    raw, _ = raw_world
    raw.features = np.random.default_rng(24).normal(size=raw.features.shape)
    stage = data.load_stage("val")
    model = PCACCA(2, 2, 2, 0.1, side=side).fit_stage(stage, raw)
    arrays = collect_embeddings(model, stage)
    path = save_embeddings("example", 0, arrays, root=tmp_path)
    with np.load(path, allow_pickle=False) as archive:
        saved = {key: archive[key] for key in archive.files}
    args = metric_inputs(saved)
    np.testing.assert_array_equal(args["img_y"], stage.y_eval)
    np.testing.assert_array_equal(args["proto_y"], stage.eval_classes)
    np.testing.assert_allclose(args["img_emb"], model.encode_images(stage.X_eval))
    assert saved["image_files"].tolist() == stage.files_eval
    if side == "desc":
        np.testing.assert_array_equal(args["txt_img_idx"], np.repeat(np.arange(len(stage.y_eval)), 10))
        assert len(args["txt_emb"]) == len(stage.y_eval) * 10
    else:
        assert args["txt_emb"] is args["txt_img_idx"] is None
    stage.name = "test"
    with pytest.raises(ValueError, match="validation stage"):
        collect_embeddings(model, stage)


def test_fit_scope_audit_observes_actual_inputs_of_all_five_objects(raw_world):
    from scripts.audit_a_validation import audited_description_fit

    raw, _ = raw_world
    raw.features = np.random.default_rng(25).normal(size=raw.features.shape)
    _, stage, _, observed = audited_description_fit(
        {"n_img_pca": 2, "n_other_pca": 2, "n_components": 2, "reg": 0.1})
    assert set(observed) == {"vocab", "tfidf", "image_pca", "text_pca", "cca"}
    assert observed["image_pca"]["rows"] == 4
    assert observed["cca"]["rows"] == 40
    for entry in observed.values():
        assert entry["class_ids"] == stage.fit_classes.tolist()
        assert entry["actual_inputs_match_train_split"] is True


def test_leave_one_image_out_matches_brute_force_with_unequal_description_counts():
    from scripts.audit_a_validation import leave_one_image_out, normalize

    rng = np.random.default_rng(26)
    labels = np.array([2, 2, 2, 9, 9])
    classes = np.array([9, 2])
    owners = np.array([0, 0, 1, 2, 2, 2, 3, 4, 4])
    texts = normalize(rng.normal(size=(len(owners), 4)))
    images = normalize(rng.normal(size=(len(labels), 4)))
    prototypes = normalize(np.stack([texts[labels[owners] == c].mean(0) for c in classes]))
    arrays = dict(img_emb=images, img_y=labels, protos=prototypes, proto_y=classes,
                  txt_emb=texts, txt_img_idx=owners)
    expected = []
    for i, image in enumerate(images):
        candidates = normalize(np.stack([texts[(labels[owners] == c) & (owners != i)].mean(0)
                                          for c in classes]))
        expected.append(classes[(candidates @ image).argmax()])
    np.testing.assert_array_equal(leave_one_image_out(arrays), expected)
    np.testing.assert_array_equal(arrays["protos"], prototypes)
