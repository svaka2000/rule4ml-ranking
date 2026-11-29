import numpy as np
import pytest

from ranking import (
    accuracy_by_gap,
    bootstrap_accuracy_by_gap,
    cluster_bootstrap,
    pairwise_order,
    relative_gap,
    resample_groups,
)

BINS = [0.0, 0.05, 0.10, 0.25, 0.50, np.inf]


def test_relative_gap_is_difference_over_larger_value():
    assert relative_gap(np.array([100.0]), np.array([90.0]))[0] == pytest.approx(0.10)
    assert relative_gap(np.array([90.0]), np.array([100.0]))[0] == pytest.approx(0.10)


def test_relative_gap_of_two_zeros_is_zero():
    assert relative_gap(np.array([0.0]), np.array([0.0]))[0] == 0.0


def test_perfect_predictor_orders_every_pair_correctly():
    true = np.array([1.0, 2.0, 3.0, 4.0])
    pairs = pairwise_order(true, pred=true * 2)
    assert len(pairs) == 6
    assert pairs["correct"].mean() == 1.0


def test_reversed_predictor_orders_every_pair_wrong():
    true = np.array([1.0, 2.0, 3.0, 4.0])
    pairs = pairwise_order(true, pred=-true)
    assert pairs["correct"].mean() == 0.0


def test_pairs_tied_in_truth_are_left_out():
    pairs = pairwise_order(np.array([1.0, 1.0, 2.0]), pred=np.array([1.0, 2.0, 3.0]))
    assert len(pairs) == 2
    assert set(zip(pairs["i"], pairs["j"])) == {(0, 2), (1, 2)}


def test_predicted_tie_counts_as_half_correct():
    pairs = pairwise_order(np.array([1.0, 2.0]), pred=np.array([5.0, 5.0]))
    assert pairs["correct"].tolist() == [0.5]


def test_records_with_missing_values_are_left_out():
    pairs = pairwise_order(np.array([1.0, np.nan, 3.0]), pred=np.array([1.0, 2.0, np.nan]))
    assert len(pairs) == 0
    pairs = pairwise_order(np.array([1.0, np.nan, 3.0]), pred=np.array([1.0, 2.0, 3.0]))
    assert set(zip(pairs["i"], pairs["j"])) == {(0, 2)}


def test_groups_keep_only_pairs_with_the_same_setting():
    pairs = pairwise_order(
        np.array([1.0, 2.0, 3.0]),
        pred=np.array([1.0, 2.0, 3.0]),
        groups=np.array(["a", "a", "b"]),
    )
    assert set(zip(pairs["i"], pairs["j"])) == {(0, 1)}


def test_pairs_carry_true_and_predicted_gaps():
    pairs = pairwise_order(np.array([100.0, 90.0]), pred=np.array([100.0, 50.0]))
    assert pairs["true_gap"].iloc[0] == pytest.approx(0.10)
    assert pairs["pred_gap"].iloc[0] == pytest.approx(0.50)


def test_accuracy_by_gap_puts_pairs_in_the_right_bins():
    # true gaps: 0.02 (right order), 0.07 (wrong order), 0.30 (right order)
    true = np.array([100.0, 98.0])
    pairs_a = pairwise_order(true, pred=true)
    pairs_b = pairwise_order(np.array([100.0, 93.0]), pred=np.array([93.0, 100.0]))
    pairs_c = pairwise_order(np.array([100.0, 70.0]), pred=np.array([100.0, 70.0]))
    import pandas as pd

    pairs = pd.concat([pairs_a, pairs_b, pairs_c], ignore_index=True)
    table = accuracy_by_gap(pairs, gap="true_gap", bins=BINS)
    assert table["n_pairs"].tolist() == [1, 1, 0, 1, 0]
    assert table["pct_correct"].iloc[0] == 100.0
    assert table["pct_correct"].iloc[1] == 0.0
    assert np.isnan(table["pct_correct"].iloc[2])
    assert table["pct_correct"].iloc[3] == 100.0


def test_gap_exactly_on_a_bin_edge_goes_in_the_upper_bin():
    pairs = pairwise_order(np.array([100.0, 95.0]), pred=np.array([100.0, 95.0]))
    table = accuracy_by_gap(pairs, gap="true_gap", bins=BINS)
    assert table["n_pairs"].tolist() == [0, 1, 0, 0, 0]


def test_bootstrap_of_a_perfect_predictor_is_always_100_percent():
    rng = np.random.default_rng(0)
    true = rng.uniform(1, 1000, size=60)
    table = bootstrap_accuracy_by_gap(true, true, gap="true_gap", bins=BINS, n_boot=50, seed=1)
    filled = table[table["n_pairs"] > 0]
    assert (filled["pct_correct"] == 100.0).all()
    assert (filled["ci_low"] == 100.0).all()
    assert (filled["ci_high"] == 100.0).all()


def test_bootstrap_interval_contains_the_estimate_and_is_repeatable():
    rng = np.random.default_rng(0)
    true = rng.uniform(1, 1000, size=80)
    pred = true * rng.lognormal(0, 0.3, size=80)
    first = bootstrap_accuracy_by_gap(true, pred, gap="true_gap", bins=BINS, n_boot=200, seed=7)
    second = bootstrap_accuracy_by_gap(true, pred, gap="true_gap", bins=BINS, n_boot=200, seed=7)
    assert first.equals(second)
    filled = first[first["n_pairs"] >= 30]
    assert len(filled) > 0
    assert (filled["ci_low"] <= filled["pct_correct"]).all()
    assert (filled["pct_correct"] <= filled["ci_high"]).all()


def test_resampling_groups_keeps_each_copy_of_a_group_separate():
    groups = np.array(["a", "a", "b", "b", "b"])
    rng = np.random.default_rng(3)
    for _ in range(20):
        idx, new_groups = resample_groups(groups, rng)
        assert len(new_groups) == len(idx)
        for label in np.unique(new_groups):
            # every copy holds the records of exactly one original group, once each
            originals = groups[idx[new_groups == label]]
            assert len(set(originals)) == 1
            assert len(originals) == (groups == originals[0]).sum()
        assert len(np.unique(new_groups)) == 2  # two groups drawn per resample


def test_bootstrap_over_groups_of_a_perfect_predictor_is_always_100_percent():
    rng = np.random.default_rng(0)
    true = rng.uniform(1, 1000, size=60)
    groups = np.repeat(np.arange(12), 5)
    table = bootstrap_accuracy_by_gap(
        true, true, groups=groups, gap="true_gap", bins=BINS, n_boot=50, seed=1, resample="groups"
    )
    filled = table[table["n_pairs"] > 0]
    assert (filled[["pct_correct", "ci_low", "ci_high"]] == 100.0).all().all()


def test_bootstrap_over_groups_needs_groups():
    with pytest.raises(ValueError):
        bootstrap_accuracy_by_gap(np.arange(5.0), np.arange(5.0), resample="groups")


def test_bootstrap_with_an_empty_bin_runs_quietly_and_leaves_it_blank():
    import warnings

    true = np.array([1.0, 2.0, 4.0, 8.0])  # every gap is 50% or more: the lower bins stay empty
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = bootstrap_accuracy_by_gap(true, true, gap="true_gap", bins=BINS, n_boot=20, seed=0)
    assert np.isnan(table["ci_low"].iloc[0])
    assert table["n_pairs"].iloc[4] == 6


def model_grid(n_models=6, n_settings=5, seed=0):
    """n_models x n_settings designs; pairs only count inside a setting."""
    rng = np.random.default_rng(seed)
    models = np.repeat(np.arange(n_models), n_settings)
    settings = np.tile(np.arange(n_settings), n_models)
    true = rng.uniform(1, 1000, size=n_models * n_settings)
    return true, models, settings


def test_cluster_bootstrap_of_a_perfect_predictor_is_always_100_percent():
    true, models, settings = model_grid()
    samples = cluster_bootstrap([(true, true)], groups=settings, clusters=models, n_boot=50, seed=0)
    assert samples.shape == (50, 1)
    assert np.all(samples[~np.isnan(samples)] == 100.0)


def test_cluster_bootstrap_uses_the_same_draws_for_every_input():
    true, models, settings = model_grid()
    pred = true * np.random.default_rng(1).lognormal(0, 0.5, size=true.size)
    samples = cluster_bootstrap([(true, pred), (true, pred)], groups=settings, clusters=models, n_boot=100, seed=3)
    assert np.array_equal(samples[:, 0], samples[:, 1], equal_nan=True)


def test_cluster_bootstrap_is_repeatable_with_a_seed():
    true, models, settings = model_grid()
    pred = true * np.random.default_rng(1).lognormal(0, 0.5, size=true.size)
    a = cluster_bootstrap([(true, pred)], groups=settings, clusters=models, n_boot=60, seed=9)
    b = cluster_bootstrap([(true, pred)], groups=settings, clusters=models, n_boot=60, seed=9)
    assert np.array_equal(a, b, equal_nan=True)


def test_cluster_bootstrap_never_pairs_a_model_with_its_own_copy():
    import warnings

    # two models, one setting: drawing the same model twice leaves no usable pair
    true = np.array([10.0, 20.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        samples = cluster_bootstrap([(true, -true)], groups=np.array([0, 0]), clusters=np.array(["a", "b"]),
                                    n_boot=200, seed=0)
    filled = samples[~np.isnan(samples)]
    assert len(filled) < 200  # some draws were a/a or b/b
    assert np.all(filled == 0.0)  # every real a-vs-b pair is reversed


def test_noisier_predictions_order_fewer_pairs_correctly():
    rng = np.random.default_rng(0)
    true = rng.uniform(1, 1000, size=200)
    good = pairwise_order(true, pred=true * rng.lognormal(0, 0.05, size=200))["correct"].mean()
    bad = pairwise_order(true, pred=true * rng.lognormal(0, 1.0, size=200))["correct"].mean()
    assert good > bad > 0.5
