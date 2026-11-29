"""Count how often a predictor puts two designs in the same order as synthesis.

For every pair of designs (i, j) we ask one question: does the prediction say
the same design is bigger (or slower) as the real synthesis report does?

- Pairs that are tied in the synthesis report are left out, because there is
  no right answer for them.
- If the prediction gives both designs the exact same value, the pair counts
  as half right, like a coin flip.
- Each pair also records how far apart the two designs are, as a relative
  gap: |a - b| / max(a, b). A gap of 0.10 means the smaller one is 10% below
  the larger one.
"""

import numpy as np
import pandas as pd

DEFAULT_BINS = [0.0, 0.05, 0.10, 0.25, 0.50, np.inf]


def relative_gap(a, b):
    """|a - b| / max(|a|, |b|), with 0 when both are 0."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    larger = np.maximum(np.abs(a), np.abs(b))
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.abs(a - b) / larger
    return np.where(larger == 0, 0.0, gap)


def _pairs(true, pred, groups=None):
    """Index arrays i, j of the usable pairs, plus whether each is ordered right."""
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    i, j = np.triu_indices(len(true), k=1)
    keep = np.isfinite(true[i]) & np.isfinite(true[j])
    keep &= np.isfinite(pred[i]) & np.isfinite(pred[j])
    keep &= true[i] != true[j]
    if groups is not None:
        groups = np.asarray(groups)
        keep &= groups[i] == groups[j]
    i, j = i[keep], j[keep]
    true_sign = np.sign(true[i] - true[j])
    pred_sign = np.sign(pred[i] - pred[j])
    correct = np.where(pred_sign == 0, 0.5, (true_sign == pred_sign).astype(float))
    return i, j, correct


def pairwise_order(true, pred, groups=None):
    """One row per usable pair: indices, true and predicted gaps, and 1/0/0.5 for right/wrong/tie.

    If `groups` is given, only pairs inside the same group are kept (for
    example, designs synthesized with the same board and hls4ml settings).
    """
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    i, j, correct = _pairs(true, pred, groups)
    return pd.DataFrame(
        {
            "i": i,
            "j": j,
            "true_gap": relative_gap(true[i], true[j]),
            "pred_gap": relative_gap(pred[i], pred[j]),
            "correct": correct,
        }
    )


def bin_labels(bins):
    labels = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        if np.isinf(hi):
            labels.append(f"{lo:.0%}+")
        else:
            labels.append(f"{lo:.0%}-{hi:.0%}")
    return labels


def _bin_codes(gaps, bins):
    # Bins are [lo, hi): a gap sitting exactly on an edge goes in the upper bin.
    return np.digitize(gaps, bins[1:-1], right=False)


def _pct_by_bin(gaps, correct, bins):
    codes = _bin_codes(gaps, bins)
    n_bins = len(bins) - 1
    n_pairs = np.bincount(codes, minlength=n_bins)
    n_right = np.bincount(codes, weights=correct, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        pct = 100.0 * n_right / n_pairs
    return n_pairs, np.where(n_pairs == 0, np.nan, pct)


def accuracy_by_gap(pairs, gap="pred_gap", bins=DEFAULT_BINS):
    """Percent of pairs ordered right, in each gap bin."""
    n_pairs, pct = _pct_by_bin(pairs[gap].to_numpy(), pairs["correct"].to_numpy(), bins)
    return pd.DataFrame(
        {
            "bin": bin_labels(bins),
            "lo": bins[:-1],
            "hi": bins[1:],
            "n_pairs": n_pairs,
            "pct_correct": pct,
        }
    )


def resample_groups(groups, rng):
    """Draw whole groups with replacement.

    Returns the record indices of the drawn groups and a fresh label for each
    drawn copy, so two copies of the same group are never paired with each other.
    """
    groups = np.asarray(groups)
    labels, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(labels))]
    drawn = rng.integers(0, len(labels), size=len(labels))
    idx = np.concatenate([members[k] for k in drawn])
    new_groups = np.concatenate([np.full(len(members[k]), copy) for copy, k in enumerate(drawn)])
    return idx, new_groups


def cluster_bootstrap(inputs, groups, clusters, n_boot=2000, seed=0):
    """Percent of pairs in the right order, recomputed after drawing whole clusters with replacement.

    Use it when the units you want to generalize over are the clusters (here,
    the seven models), not the pairs or the settings.

    `inputs` is a list of (true, pred) arrays over the same records, for example
    one per rule4ml version. Every input sees the same draws, so subtracting two
    columns gives a paired difference. Pairs still only count inside a group:
    two copies of one cluster in the same group have identical true values, so
    they never form a pair. Draws with no usable pair come back as NaN.

    Returns an array of shape (n_boot, len(inputs)).
    """
    groups = np.asarray(groups)
    clusters = np.asarray(clusters)
    arrays = [(np.asarray(t, dtype=float), np.asarray(p, dtype=float)) for t, p in inputs]
    rng = np.random.default_rng(seed)
    out = np.full((n_boot, len(arrays)), np.nan)
    for b in range(n_boot):
        idx, _ = resample_groups(clusters, rng)
        boot_groups = groups[idx]
        for k, (t, p) in enumerate(arrays):
            _, _, correct = _pairs(t[idx], p[idx], boot_groups)
            if len(correct):
                out[b, k] = 100.0 * correct.mean()
    return out


def bootstrap_accuracy_by_gap(
    true, pred, groups=None, gap="pred_gap", bins=DEFAULT_BINS, n_boot=1000, seed=0, resample="records"
):
    """`accuracy_by_gap` plus a 95% bootstrap interval for each bin.

    The bootstrap never resamples pairs directly: every design shows up in many
    pairs, so pairs are not independent of each other.

    - resample="records" draws designs with replacement.
    - resample="groups" draws whole groups (for example, whole hls4ml
      settings) with replacement. Use it when pairs only count inside a group.
    """
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    groups = None if groups is None else np.asarray(groups)
    if resample == "groups" and groups is None:
        raise ValueError('resample="groups" needs groups')
    if resample not in ("records", "groups"):
        raise ValueError(f"unknown resample mode: {resample}")

    table = accuracy_by_gap(pairwise_order(true, pred, groups), gap=gap, bins=bins)

    rng = np.random.default_rng(seed)
    n = len(true)
    boot = np.empty((n_boot, len(bins) - 1))
    for b in range(n_boot):
        if resample == "groups":
            idx, boot_groups = resample_groups(groups, rng)
        else:
            idx = rng.integers(0, n, size=n)
            boot_groups = None if groups is None else groups[idx]
        t, p = true[idx], pred[idx]
        i, j, correct = _pairs(t, p, boot_groups)
        source = t if gap == "true_gap" else p
        _, boot[b] = _pct_by_bin(relative_gap(source[i], source[j]), correct, bins)

    ci = np.full((2, boot.shape[1]), np.nan)
    has_values = ~np.all(np.isnan(boot), axis=0)  # a bin can be empty in every resample
    if has_values.any():
        ci[:, has_values] = np.nanpercentile(boot[:, has_values], [2.5, 97.5], axis=0)
    table["ci_low"] = np.where(table["n_pairs"] == 0, np.nan, ci[0])
    table["ci_high"] = np.where(table["n_pairs"] == 0, np.nan, ci[1])
    return table
