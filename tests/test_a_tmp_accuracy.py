"""Check owner A's temporary model-selection score against hand arithmetic and owner C."""
import numpy as np
import pytest

from scripts.run_cca import _tmp_accuracy


def unbalanced_case():
    """Class accuracies are 2/4, 2/2 and 0/1; micro accuracy would be 4/7."""
    classes = np.array([3, 19, 42])
    truth = np.array([3, 3, 3, 3, 19, 19, 42])
    prediction = np.array([3, 3, 19, 19, 19, 19, 3])
    return classes, truth, prediction


def test_temporary_accuracy_is_macro_not_micro():
    classes, truth, prediction = unbalanced_case()
    score = _tmp_accuracy(truth, prediction, classes)
    assert score == pytest.approx((2 / 4 + 2 / 2 + 0 / 1) / 3, abs=1e-12)
    assert score != pytest.approx(np.mean(truth == prediction))


def test_temporary_accuracy_matches_owner_c_when_available():
    from zsl.metrics import evaluate

    classes, truth, prediction = unbalanced_case()
    prototypes = np.eye(len(classes))
    rows = {int(c): i for i, c in enumerate(classes)}
    images = prototypes[[rows[int(c)] for c in prediction]]
    try:
        shared = evaluate(images, truth, prototypes, classes)
    except NotImplementedError:
        pytest.skip("Owner C's evaluate is still a stub; comparison activates automatically")
    assert shared["acc"] == pytest.approx(_tmp_accuracy(truth, prediction, classes), abs=1e-9, rel=0)


def test_ablation_main_and_interior_batches_partition_the_full_grid():
    from scripts.sweep_ablation_c import build_runs

    main = {(name, seed) for name, seed, _ in build_runs(batch="main")}
    interior = {(name, seed) for name, seed, _ in build_runs(batch="interior")}
    full = {(name, seed) for name, seed, _ in build_runs()}
    assert len(main) == len(interior) == 36
    assert not main.intersection(interior)
    assert main | interior == full
    assert all(cfg.image_fraction == 1.0 or cfg.desc_per_image == 10
               for _, _, cfg in build_runs(batch="main"))
