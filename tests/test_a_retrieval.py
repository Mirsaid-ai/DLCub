"""Verify the temporary retrieval definitions and validation-only boundary."""
import numpy as np
import pytest

from scripts.compute_retrieval import evaluate_archive, per_class_top1, precision_at_k, recall_at_ks


def fixture_arrays():
    rng = np.random.default_rng(4)
    images = rng.normal(size=(63, 7))
    images /= np.linalg.norm(images, axis=1, keepdims=True)
    prototypes = images[[0, 20, 50]]
    labels = np.repeat([3, 19, 42], [20, 30, 13])
    indices = np.array([0, 3, 20, 36, 50, 62])
    return dict(img_emb=images, img_y=labels, protos=prototypes,
                proto_y=np.array([3, 19, 42]), txt_emb=images[indices], txt_img_idx=indices)


def test_retrieval_agrees_with_full_sort_and_exact_image_matches():
    a = fixture_arrays()
    ranks = np.argsort(-(a['protos'] @ a['img_emb'].T), axis=1)
    expected = np.mean([np.mean(a['img_y'][row[:50]] == c)
                        for row, c in zip(ranks, a['proto_y'])])
    p50, smallest = precision_at_k(a['img_emb'], a['img_y'], a['protos'], a['proto_y'])
    assert p50 == pytest.approx(expected)
    assert smallest == 13
    assert recall_at_ks(a['txt_emb'], a['txt_img_idx'], a['img_emb']) == {1: 1, 5: 1, 10: 1}
    wrong = (a['txt_img_idx'] + 1) % len(a['img_y'])
    assert recall_at_ks(a['txt_emb'], wrong, a['img_emb'])[1] == 0


def test_archive_rejects_test_stage_and_invalid_mapping(tmp_path):
    path = tmp_path / 'archive.npz'
    arrays = fixture_arrays()
    np.savez(path, **arrays, split='test', stage_name='test')
    with pytest.raises(ValueError, match='validation'):
        evaluate_archive(path)
    arrays['txt_img_idx'][0] = len(arrays['img_y'])
    np.savez(path, **arrays, split='val', stage_name='val')
    with pytest.raises(ValueError, match='txt_img_idx'):
        evaluate_archive(path)


def test_all_retrieval_metrics_match_owner_c_when_available():
    from zsl.metrics import evaluate
    arrays = fixture_arrays()
    try:
        shared = evaluate(**arrays)
    except NotImplementedError:
        pytest.skip("Owner C's evaluate is still a stub")
    expected = {'acc': per_class_top1(arrays['img_emb'], arrays['img_y'],
                                     arrays['protos'], arrays['proto_y']),
                'p50': precision_at_k(arrays['img_emb'], arrays['img_y'],
                                      arrays['protos'], arrays['proto_y'])[0]}
    expected.update({f'r{k}': v for k, v in recall_at_ks(
        arrays['txt_emb'], arrays['txt_img_idx'], arrays['img_emb']).items()})
    for key, value in expected.items():
        assert shared[key] == pytest.approx(value, abs=1e-9)
