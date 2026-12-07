"""Check exact inference and seed matching independently of saved experiment order."""
import pytest

from scripts.paired_stats import exact_sign_flip, seed_pairs, summarize


def test_exact_sign_flip_has_expected_three_pair_resolution():
    assert exact_sign_flip([1, 2, 3]) == 0.25
    assert exact_sign_flip([1, -1]) == 1.0
    assert exact_sign_flip([0, 0, 0]) == 1.0
    result = summarize([1, 2, 3], resamples=999)
    assert result["mean_pp"] == 2
    assert result["sample_sd_pp"] == 1
    assert result["t_ci95_pp"] == pytest.approx([-0.4841377, 4.4841377])


def records():
    return [dict(experiment=name, split="val", seed=seed, config={"text": name, "lr": 0.01},
                 metrics={"acc": score})
            for name, scores in (("left", [(2, .4), (0, .2), (1, .3)]),
                                 ("right", [(1, .2), (2, .2), (0, .2)]))
            for seed, score in scores]


def test_pairs_match_seed_not_input_order():
    pairs = seed_pairs(records(), "left", "right", "text")
    assert [pair["seed"] for pair in pairs] == [0, 1, 2]
    assert [pair["difference_pp"] for pair in pairs] == pytest.approx([0, 10, 20])


def test_pairs_reject_missing_seeds_and_uncontrolled_configuration():
    with pytest.raises(ValueError, match="seeds"):
        seed_pairs(records()[:-1], "left", "right", "text")
    rows = records()
    rows[0]["config"]["lr"] = 0.02
    with pytest.raises(ValueError, match="configuration"):
        seed_pairs(rows, "left", "right", "text")
