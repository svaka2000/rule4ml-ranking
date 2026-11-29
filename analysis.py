# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # How often does rule4ml put two designs in the wrong order?
#
# SNAC-Pack's search doesn't synthesize every candidate. It asks rule4ml to
# estimate each candidate's FPGA cost and keeps the ones that look best. So what
# matters for the search is whether rule4ml picks the right design out of two,
# not only how close its numbers are. The SNAC-Pack 2.0 paper notes that
# "surrogate rank during search can disagree with Vivado timing".
#
# This notebook measures how often that happens, on the wa-hls4ml **exemplar
# set**: 887 synthesis runs of seven hand-built science models (Jet, Anomaly,
# Particle, ...). Rule4ml's tutorial says these models were kept out of its
# predictors' training data.
#
# Two rule4ml versions:
#
# - **0.2.0**, the GNN predictors nac-opt uses today (`requirements.txt` pins `rule4ml==0.2.0`)
# - **0.3.0**, the newest release (Nov 19, 2026), with Transformer predictors
#
# SNAC-Pack ranks candidates by two hardware scores
# (`utils/tf_global_search.py`, `calculate_hardware_metrics`):
#
# - **resource score**: the mean of LUT %, FF %, BRAM % and DSP % of the board
# - **clock cycles**
#
# The search compares different architectures under the same hls4ml settings,
# so the main test uses exactly those pairs: two different models, same board,
# bit width, reuse factor, strategy, clock and Vivado version.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rule4ml.models.metrics import smape

from exemplar import avg_resource_pct
from ranking import DEFAULT_BINS, accuracy_by_gap, bootstrap_accuracy_by_gap, pairwise_order

N_BOOT = 2000
VERSIONS = ("0.2.0", "0.3.0")

designs = pd.read_csv("results/exemplar_designs.csv")
predictions = {
    "0.2.0": pd.read_csv("results/predictions_rule4ml_0.2.0.csv"),
    "0.3.0": pd.read_csv("results/predictions_rule4ml_0.3.0.csv"),
}
for p in predictions.values():
    assert (p["uuid"] == designs["uuid"]).all()

print(f"{len(designs)} designs, {designs['model'].nunique()} models, {designs['setting'].nunique()} settings")
designs.groupby("model").agg(designs=("uuid", "size"), median_luts=("lut", "median"))

# %% [markdown]
# ## The scores, true and predicted
#
# - For predictions, each percentage is rounded to 2 digits before averaging,
#   because SNAC-Pack reads rule4ml's `LUT (%)`-style columns, which rule4ml
#   rounds to 2 digits. That is the number the search actually compares.
# - Each version is scored against the latency it was trained to predict:
#   0.2.0 predicts the average of min and max cycles, 0.3.0 predicts max cycles.
#   The two are equal for 626 of the 887 designs.

# %%
truth_resource = avg_resource_pct(designs["lut"], designs["ff"], designs["bram"], designs["dsp"], designs["board"])
CYCLES = {"0.2.0": "cycles_mean", "0.3.0": "cycles_max"}

scores = {}
for v in VERSIONS:
    p = predictions[v]
    scores[v] = {
        "resource": (truth_resource,
                     avg_resource_pct(p["lut"], p["ff"], p["bram"], p["dsp"], designs["board"], round_digits=2)),
        "cycles": (designs[CYCLES[v]].to_numpy(), p[CYCLES[v]].to_numpy()),
    }
    for r in ("lut", "ff", "dsp", "bram"):
        scores[v][r] = (designs[r].to_numpy(), p[r].to_numpy())

# %% [markdown]
# ## Sanity checks
#
# **1. The 0.2.0 numbers match what SNAC-Pack itself would get.** `predict_v020.py`
# rebuilt 40 of the designs as Keras models and called
# `MultiModelWrapper.predict`, exactly like SNAC-Pack's search does. It stops
# with an error if any prediction differs by more than rule4ml's 2-digit rounding.

# %%
check = pd.read_csv("results/check_snacpack_path_0.2.0.csv").set_index("uuid")
ours = predictions["0.2.0"].set_index("uuid").loc[check.index]
pairs = [("lut", "LUT"), ("ff", "FF"), ("dsp", "DSP"), ("bram", "BRAM"), ("cycles_mean", "CYCLES")]
pd.DataFrame(
    {"largest difference": [float((ours[a].round(2) - check[b]).abs().max()) for a, b in pairs]},
    index=[b for _, b in pairs],
)

# %% [markdown]
# **2. Plain error scores look like what rule4ml and the wa-hls4ml paper report.**
# SMAPE is rule4ml's own function (0 to 200%). For 0.3.0, `predict_v030.py` also
# saved rule4ml's built-in `evaluate()` numbers, and they should match the column here.
# The wa-hls4ml paper (Table 5) scores its GNN on these same models, but it removed
# activation layers first, and rule4ml 0.2.0 ships a slightly updated GNN, so only a
# rough match is expected there (for Jet, the paper has LUT 80.8% and Cycles 86.6%).

# %%
def r2(true, pred):
    true, pred = np.asarray(true, float), np.asarray(pred, float)
    return 1 - np.sum((true - pred) ** 2) / np.sum((true - true.mean()) ** 2)


error_rows = []
for v in VERSIONS:
    for target in ("lut", "ff", "dsp", "bram", "cycles"):
        true, pred = scores[v][target]
        jet = (designs["model"] == "Jet").to_numpy()
        error_rows.append({"rule4ml": v, "target": target, "SMAPE %": smape(true, pred), "R2": r2(true, pred),
                           "Jet SMAPE %": smape(true[jet], pred[jet])})
errors = pd.DataFrame(error_rows)
builtin = pd.read_csv("results/scores_rule4ml_0.3.0.csv").set_index("target")
errors.loc[errors["rule4ml"] == "0.3.0", "rule4ml evaluate() SMAPE %"] = (
    errors.loc[errors["rule4ml"] == "0.3.0", "target"].map(lambda t: builtin.loc["cycles_max" if t == "cycles" else t, "smape"])
)
errors.round(2)

# %% [markdown]
# **3. The GraphNorm bug in 0.2.0.** rule4ml 0.2.0's GNN calls `GraphNorm`
# without the batch index (`rule4ml/models/architectures.py`, `x_seq = norm(x_seq)`),
# so it normalizes over every model in the same call: a design's prediction
# changes depending on which other designs are predicted with it. Upstream fixed
# this in commit `653a338` ("Normalize each graph separately in the GNN"),
# released in 0.3.0. SNAC-Pack predicts one model per call, so everything in this
# notebook uses one-per-call predictions. Here is how much the bug moves the
# numbers when all 887 designs go through one call instead:

# %%
together = pd.read_csv("results/predictions_rule4ml_0.2.0_all_in_one_call.csv")
alone = predictions["0.2.0"]
moved = pd.DataFrame({
    target: {
        "median change %": float(np.median(np.abs(together[target] - alone[target]) / np.abs(alone[target]).clip(lower=1e-9)) * 100),
        "largest change %": float(np.max(np.abs(together[target] - alone[target]) / np.abs(alone[target]).clip(lower=1e-9)) * 100),
        "SMAPE % one per call": smape(designs[t_true], alone[target]),
        "SMAPE % all in one call": smape(designs[t_true], together[target]),
    }
    for target, t_true in (("lut", "lut"), ("ff", "ff"), ("dsp", "dsp"), ("cycles_mean", "cycles_mean"))
}).T
moved.round(1)

# %% [markdown]
# ## Main result: pairs that differ only in architecture
#
# For every hls4ml setting, take every pair of the models synthesized under it
# (2,362 pairs over 144 settings). A pair counts as right when rule4ml says the
# same model is cheaper (or faster) as synthesis does. Pairs tied in synthesis are
# left out, and exact ties in the prediction count as half right.
#
# Pairs are grouped by **how far apart rule4ml thinks the two designs are**,
# because that is what the search sees. The 95% intervals come from resampling
# whole settings with replacement (2,000 times), since every design appears in
# several pairs.

# %%
def gap_table(version, score, gap="pred_gap", bins=DEFAULT_BINS):
    true, pred = scores[version][score]
    t = bootstrap_accuracy_by_gap(true, pred, groups=designs["setting"], gap=gap, bins=bins,
                                  n_boot=N_BOOT, seed=0, resample="groups")
    t.insert(0, "score", score)
    t.insert(0, "rule4ml", version)
    return t


overall = pd.concat([gap_table(v, s, bins=[0.0, np.inf]) for v in VERSIONS for s in ("resource", "cycles")])
overall[["rule4ml", "score", "n_pairs", "pct_correct", "ci_low", "ci_high"]].round(1)

# %%
by_pred_gap = {(v, s): gap_table(v, s) for v in VERSIONS for s in ("resource", "cycles")}
pd.concat(by_pred_gap.values())[["rule4ml", "score", "bin", "n_pairs", "pct_correct", "ci_low", "ci_high"]].round(1)

# %%
COLORS = {"0.2.0": "#2a78d6", "0.3.0": "#eb6834"}  # validated categorical slots 1-2
MARKERS = {"0.2.0": "o", "0.3.0": "s"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
})
LABELS = {"0.2.0": "rule4ml 0.2.0 (GNN, used by nac-opt)", "0.3.0": "rule4ml 0.3.0 (Transformer, Nov 2026)"}


def plot_panels(tables, panels, xlabel, path, ncols=None):
    ncols = ncols or len(panels)
    nrows = int(np.ceil(len(panels) / ncols))
    lowest = min(float(np.nanmin(tables[(v, s)]["ci_low"])) for v in VERSIONS for s, _ in panels)
    y_bottom = min(40, 10 * np.floor(lowest / 10))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 4.1 * nrows), sharey=True, squeeze=False)
    for ax, (score, title) in zip(axes.flat, panels):
        n_labels = []
        for k, v in enumerate(VERSIONS):
            t = tables[(v, score)]
            x = np.arange(len(t)) + (k - 0.5) * 0.16
            ok = (t["n_pairs"] > 0).to_numpy()
            yerr = np.vstack([t["pct_correct"] - t["ci_low"], t["ci_high"] - t["pct_correct"]])[:, ok]
            ax.errorbar(x[ok], t["pct_correct"][ok], yerr=yerr, color=COLORS[v], marker=MARKERS[v],
                        markersize=7, linewidth=2, capsize=3, elinewidth=1.5, label=LABELS[v])
            n_labels.append(t["n_pairs"].to_numpy())
        ax.axhline(50, linestyle="--", color=MUTED, linewidth=1)
        ax.text(len(t) - 0.55, 52, "coin flip", color=MUTED, ha="right", fontsize=9)
        ax.set_xticks(range(len(t)))
        ax.set_xticklabels([f"{b}\n{a} / {c}" for b, a, c in zip(t["bin"], *n_labels)], fontsize=9)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
        ax.set_ylim(y_bottom, 102)
        ax.yaxis.grid(True, color=GRID, linewidth=1)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of pairs in the right order")
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.94 if nrows == 1 else 0.965))
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.5)
    fig.text(0.01, -0.02, "Tick labels: gap group, then pairs in it for 0.2.0 / 0.3.0. Bars: 95% interval "
             "from resampling hls4ml settings.", color=MUTED, fontsize=8.5)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()


plot_panels(by_pred_gap, [("resource", "Resource score (avg % of LUT/FF/BRAM/DSP)"), ("cycles", "Clock cycles")],
            "How far apart rule4ml says the two designs are", "figures/order_by_predicted_gap.png")

# %% [markdown]
# ## The same pairs, grouped by how far apart synthesis says they are
#
# This answers a slightly different question: how close can two designs really
# be before rule4ml can't tell which one is cheaper?

# %%
by_true_gap = {(v, s): gap_table(v, s, gap="true_gap") for v in VERSIONS for s in ("resource", "cycles")}
plot_panels(by_true_gap, [("resource", "Resource score (avg % of LUT/FF/BRAM/DSP)"), ("cycles", "Clock cycles")],
            "How far apart synthesis says the two designs are", "figures/order_by_true_gap.png")
pd.concat(by_true_gap.values())[["rule4ml", "score", "bin", "n_pairs", "pct_correct", "ci_low", "ci_high"]].round(1)

# %% [markdown]
# ## Each resource on its own

# %%
by_resource = {(v, r): gap_table(v, r) for v in VERSIONS for r in ("lut", "ff", "dsp", "bram")}
plot_panels(by_resource, [("lut", "LUT"), ("ff", "FF"), ("dsp", "DSP"), ("bram", "BRAM")],
            "How far apart rule4ml says the two designs are", "figures/order_by_resource.png", ncols=2)
pd.concat([gap_table(v, r, bins=[0.0, np.inf]) for v in VERSIONS for r in ("lut", "ff", "dsp", "bram")])[
    ["rule4ml", "score", "n_pairs", "pct_correct", "ci_low", "ci_high"]].round(1)

# %% [markdown]
# ## Which model pairs get flipped
#
# For each pair of models, the share of settings (where both were synthesized and
# not tied) in which rule4ml puts them in the right order.

# %%
def model_pair_table(version, score):
    true, pred = scores[version][score]
    pairs = pairwise_order(true, pred, groups=designs["setting"])
    a = designs["model"].to_numpy()[pairs["i"]]
    b = designs["model"].to_numpy()[pairs["j"]]
    pairs["models"] = [" vs ".join(sorted(x)) for x in zip(a, b)]
    out = pairs.groupby("models").agg(settings=("correct", "size"), pct_right=("correct", "mean"),
                                      median_true_gap=("true_gap", "median"))
    out["pct_right"] *= 100
    out["median_true_gap"] *= 100
    return out


flips = pd.concat({(v, s): model_pair_table(v, s) for v in VERSIONS for s in ("resource", "cycles")}, axis=1)
flips.columns = [" ".join(c) for c in flips.columns]
flips.sort_values("0.2.0 resource pct_right").round(1)

# %% [markdown]
# ## Split by hls4ml setting
#
# SNAC-Pack's default rule4ml setting is 8-bit (`ap_fixed<8,3>`), reuse factor 1
# and the Latency strategy (`get_default_hls_config` in `utils/tf_global_search.py`),
# on a zcu102. The exemplar set has no zcu102 runs, so the closest subset is the
# 8-bit, reuse factor 1, Latency runs on the two Alveo boards.

# %%
def overall_on(keep, version, score):
    true, pred = scores[version][score]
    t = bootstrap_accuracy_by_gap(true[keep], pred[keep], groups=designs["setting"].to_numpy()[keep],
                                  gap="pred_gap", bins=[0.0, np.inf], n_boot=N_BOOT, seed=0, resample="groups")
    return t.iloc[0][["n_pairs", "pct_correct", "ci_low", "ci_high"]]


subsets = {f"{b}-bit": (designs["bits"] == b) for b in (2, 8, 16)}
subsets |= {f"reuse factor {rf}": (designs["reuse_factor"] == rf) for rf in (1, 128, 1024)}
subsets |= {f"{s} strategy": (designs["strategy"] == s) for s in ("Latency", "Resource")}
subsets["SNAC-Pack default: 8-bit, reuse factor 1, Latency"] = (
    (designs["bits"] == 8) & (designs["reuse_factor"] == 1) & (designs["strategy"] == "Latency")
)
by_setting = pd.DataFrame([
    {"subset": name, "rule4ml": v, "score": s, **overall_on(keep.to_numpy(), v, s)}
    for name, keep in subsets.items() for v in VERSIONS for s in ("resource", "cycles")
])
by_setting.round(1)

# %% [markdown]
# ## Summary figure

# %%
summary_rows = [
    ("resource", "all", "Resource score, all 144 settings"),
    ("resource", "SNAC-Pack default: 8-bit, reuse factor 1, Latency", "Resource score, SNAC-Pack's default setting"),
    ("cycles", "all", "Clock cycles, all 144 settings"),
    ("cycles", "SNAC-Pack default: 8-bit, reuse factor 1, Latency", "Clock cycles, SNAC-Pack's default setting"),
]


def summary_value(version, score, subset):
    if subset == "all":
        row = overall[(overall["rule4ml"] == version) & (overall["score"] == score)].iloc[0]
    else:
        row = by_setting[(by_setting["subset"] == subset) & (by_setting["rule4ml"] == version)
                         & (by_setting["score"] == score)].iloc[0]
    return row


fig, ax = plt.subplots(figsize=(8.6, 3.9))
y = np.arange(len(summary_rows))[::-1]
for k, v in enumerate(VERSIONS):
    vals = [summary_value(v, score, subset) for score, subset, _ in summary_rows]
    pct = np.array([r["pct_correct"] for r in vals])
    high = np.array([r["ci_high"] for r in vals])
    err = np.array([pct - [r["ci_low"] for r in vals], high - pct])
    offset = 0.16 if k == 0 else -0.16
    ax.errorbar(pct, y + offset, xerr=err, fmt=MARKERS[v], color=COLORS[v], markersize=8, elinewidth=2,
                capsize=3, label=LABELS[v])
    for xi, hi, yi in zip(pct, high, y + offset):
        ax.text(hi + 0.7, yi, f"{xi:.1f}%", ha="left", va="center", fontsize=9, color=INK)
ax.axvline(50, linestyle="--", color=MUTED, linewidth=1)
ax.text(50.6, y[-1] - 0.55, "coin flip", color=MUTED, fontsize=9, va="center")
ax.set_yticks(y)
ax.set_yticklabels([label for _, _, label in summary_rows])
ax.set_ylim(y[-1] - 0.8, y[0] + 0.5)
ax.set_xlim(48, 106)
ax.set_xticks(range(50, 101, 10))
ax.set_xlabel("% of architecture pairs rule4ml puts in the right order")
ax.xaxis.grid(True, color=GRID, linewidth=1)
ax.set_axisbelow(True)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=9.5)
fig.text(0.01, -0.04, "Pairs of different models synthesized with the same hls4ml settings. Bars: 95% interval "
         "from resampling settings. SNAC-Pack's default setting has 8 settings, 145 pairs.", color=MUTED, fontsize=8.5)
fig.savefig("figures/summary.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Split by Vivado version
#
# rule4ml 0.3.0 warns that Vivado 2020.1 is absent from its training data, and
# 489 of the 887 designs used 2020.1. So 0.3.0 is extrapolating on those.

# %%
by_vivado = pd.DataFrame([
    {"vivado": vivado, "rule4ml": v, "score": s,
     **overall_on((designs["vivado"].astype(str) == vivado).to_numpy(), v, s)}
    for vivado in sorted(designs["vivado"].astype(str).unique()) for v in VERSIONS for s in ("resource", "cycles")
])
by_vivado.round(1)

# %% [markdown]
# ## Save the tables

# %%
pd.concat(by_pred_gap.values()).to_csv("results/order_by_predicted_gap.csv", index=False)
pd.concat(by_true_gap.values()).to_csv("results/order_by_true_gap.csv", index=False)
pd.concat(by_resource.values()).to_csv("results/order_by_resource.csv", index=False)
overall.to_csv("results/order_overall.csv", index=False)
flips.to_csv("results/order_by_model_pair.csv")
errors.to_csv("results/error_scores.csv", index=False)
by_setting.to_csv("results/order_by_setting.csv", index=False)
by_vivado.to_csv("results/order_by_vivado.csv", index=False)
moved.to_csv("results/graphnorm_effect_0.2.0.csv")
print("saved")
