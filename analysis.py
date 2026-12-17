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
# estimate each candidate's FPGA cost and keeps the ones that look best. So for
# the search, what matters is whether rule4ml picks the right design out of two,
# not only how close its numbers are.
#
# This notebook measures that on the wa-hls4ml **exemplar set**: 887 synthesis
# runs of seven hand-built science models (Anomaly, Automlp, Bipc, Cookie, Jet,
# Particle, Quarks). Everything here is about **these seven models**. With only
# seven, which models you test matters more than anything else, and the
# intervals below show that.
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
# so the test uses exactly those pairs: two different models, same board, bit
# width, reuse factor, strategy, clock and Vivado version.
#
# One model needs a note up front. Bipc has skip connections. When SNAC-Pack
# runs with hardware metrics on, its planner drops ConvAttn, the only block with
# a residual connection (`utils/search_planner.py`, `utils/tf_blocks.py`), so
# the search never builds a Bipc-like model. Results are shown with and
# without Bipc.

# %%
import importlib.util

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rule4ml.models.metrics import smape

from exemplar import BOARDS, avg_resource_pct
from ranking import DEFAULT_BINS, bootstrap_accuracy_by_gap, cluster_bootstrap, pairwise_order

N_BOOT = 2000
VERSIONS = ("0.2.0", "0.3.0")

designs = pd.read_csv("results/exemplar_designs.csv", dtype={"vivado": str, "hls4ml": str})
predictions = {
    "0.2.0": pd.read_csv("results/predictions_rule4ml_0.2.0.csv"),
    "0.3.0": pd.read_csv("results/predictions_rule4ml_0.3.0.csv"),
}
for p in predictions.values():
    assert (p["uuid"] == designs["uuid"]).all()

SETTINGS = designs["setting"].to_numpy()
MODELS = designs["model"].to_numpy()
EVERYTHING = np.ones(len(designs), dtype=bool)
NO_BIPC = MODELS != "Bipc"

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
#   They differ by at most 0.6% on these designs, and no pair changes gap group.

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
# **1. The 0.2.0 numbers match what SNAC-Pack's call path gives.** `predict_v020.py`
# rebuilt 40 of the designs as Keras models and called `MultiModelWrapper.predict`,
# like SNAC-Pack's search does, and stops with an error if any prediction differs by
# more than rule4ml's 2-digit rounding. Two differences from SNAC-Pack's real call:
# this check passes each design's own hls4ml and Vivado versions, while SNAC-Pack
# passes none (see "How SNAC-Pack calls rule4ml" below), and Bipc can't be rebuilt
# because the dataset doesn't record which layers feed its skip connections.

# %%
check = pd.read_csv("results/check_snacpack_path_0.2.0.csv").set_index("uuid")
ours = predictions["0.2.0"].set_index("uuid").loc[check.index]
pairs = [("lut", "LUT"), ("ff", "FF"), ("dsp", "DSP"), ("bram", "BRAM"), ("cycles_mean", "CYCLES")]
pd.DataFrame(
    {"largest difference": [float((ours[a].round(2) - check[b]).abs().max()) for a, b in pairs]},
    index=[b for _, b in pairs],
)

# %% [markdown]
# **2. Plain error scores.** SMAPE is rule4ml's own function (0 to 200%). For 0.3.0,
# `predict_v030.py` also saved rule4ml's built-in `evaluate()` numbers, and they
# should match the column here. There is no clean outside reference for 0.2.0: the
# GNN in the wa-hls4ml paper (Table 5) uses GATv2 layers, while rule4ml 0.2.0's uses
# GINConv layers (`rule4ml/models/architectures.py`), so they are different models.

# %%
def r2(true, pred):
    true, pred = np.asarray(true, float), np.asarray(pred, float)
    return 1 - np.sum((true - pred) ** 2) / np.sum((true - true.mean()) ** 2)


errors = pd.DataFrame([
    {"rule4ml": v, "target": t, "SMAPE %": smape(*scores[v][t]), "R2": r2(*scores[v][t])}
    for v in VERSIONS for t in ("lut", "ff", "dsp", "bram", "cycles")
])
builtin = pd.read_csv("results/scores_rule4ml_0.3.0.csv").set_index("target")
is_v030 = errors["rule4ml"] == "0.3.0"
errors.loc[is_v030, "rule4ml evaluate() SMAPE %"] = errors.loc[is_v030, "target"].map(
    lambda t: builtin.loc["cycles_max" if t == "cycles" else t, "smape"])
errors.round(2)

# %% [markdown]
# ## Main result: pairs that differ only in architecture
#
# For every hls4ml setting, take every pair of the models synthesized under it.
# A pair counts as right when rule4ml says the same model is cheaper (or faster)
# as synthesis does. Pairs tied in synthesis are left out, and exact ties in the
# prediction count as half right.
#
# Two kinds of 95% interval:
#
# - **over settings** resamples whole hls4ml settings. It answers "how sure are we
#   about these seven models?"
# - **over models** resamples whole models. It answers "how much would this move
#   with a different set of models?" With only seven models this one is much wider,
#   and it is the honest one for any general claim.

# %%
def pct_right(true, pred, keep):
    return 100 * pairwise_order(true[keep], pred[keep], SETTINGS[keep])["correct"].mean()


def overall_table(keep, label):
    rows = []
    for s in ("resource", "cycles"):
        boot = cluster_bootstrap([(scores[v][s][0][keep], scores[v][s][1][keep]) for v in VERSIONS],
                                 groups=SETTINGS[keep], clusters=MODELS[keep], n_boot=N_BOOT, seed=0)
        points = []
        for k, v in enumerate(VERSIONS):
            true, pred = scores[v][s]
            by_setting = bootstrap_accuracy_by_gap(true[keep], pred[keep], groups=SETTINGS[keep], bins=[0.0, np.inf],
                                                   n_boot=N_BOOT, seed=0, resample="groups").iloc[0]
            point = pct_right(true, pred, keep)
            points.append(point)
            lo, hi = np.nanpercentile(boot[:, k], [2.5, 97.5])
            rows.append({"models": label, "score": s, "rule4ml": v, "pairs": int(by_setting["n_pairs"]),
                         "% right": point, "over settings low": by_setting["ci_low"],
                         "over settings high": by_setting["ci_high"], "over models low": lo, "over models high": hi})
        diff = boot[:, 1] - boot[:, 0]
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        rows.append({"models": label, "score": s, "rule4ml": "0.3.0 minus 0.2.0", "pairs": np.nan,
                     "% right": points[1] - points[0], "over models low": lo, "over models high": hi})
    return pd.DataFrame(rows)


overall = pd.concat([overall_table(EVERYTHING, "all 7"), overall_table(NO_BIPC, "6, without Bipc")],
                    ignore_index=True)
overall.round(1)

# %% [markdown]
# **Leave one model out.** How much each model moves the overall number.

# %%
leave_one_out = pd.DataFrame([
    {"left out": m, **{f"{v} {s}": pct_right(*scores[v][s], MODELS != m) for v in VERSIONS for s in ("resource", "cycles")}}
    for m in ["none"] + sorted(designs["model"].unique())
])
leave_one_out.round(1)

# %% [markdown]
# ## By how far apart rule4ml says the two designs are
#
# That is what the search sees. Intervals here are over settings, so they describe
# these seven models only.

# %%
def gap_table(version, score, gap="pred_gap", bins=DEFAULT_BINS, keep=EVERYTHING):
    true, pred = scores[version][score]
    t = bootstrap_accuracy_by_gap(true[keep], pred[keep], groups=SETTINGS[keep], gap=gap, bins=bins,
                                  n_boot=N_BOOT, seed=0, resample="groups")
    t.insert(0, "score", score)
    t.insert(0, "rule4ml", version)
    return t


COLORS = {"0.2.0": "#2a78d6", "0.3.0": "#eb6834"}  # validated categorical slots 1-2
MARKERS = {"0.2.0": "o", "0.3.0": "s"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
})
LABELS = {"0.2.0": "rule4ml 0.2.0 (GNN)", "0.3.0": "rule4ml 0.3.0 (Transformer)"}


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
    fig.text(0.01, -0.02, "All seven exemplar models. Tick labels: gap group, then pairs in it for 0.2.0 / 0.3.0. "
             "Bars: 95% interval from resampling hls4ml settings.", color=MUTED, fontsize=8.5)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()


by_pred_gap = {(v, s): gap_table(v, s) for v in VERSIONS for s in ("resource", "cycles")}
plot_panels(by_pred_gap, [("resource", "Resource score (avg % of LUT/FF/BRAM/DSP)"), ("cycles", "Clock cycles")],
            "How far apart rule4ml says the two designs are", "figures/order_by_predicted_gap.png")
pd.concat(by_pred_gap.values())[["rule4ml", "score", "bin", "n_pairs", "pct_correct", "ci_low", "ci_high"]].round(1)

# %% [markdown]
# ## By how far apart synthesis says they are
#
# Read the close-pair groups with care: they hold pairs from only a few model
# pairs, and each model pair is almost always right or almost always wrong. The
# table after the figure counts the model pairs in each group.

# %%
by_true_gap = {(v, s): gap_table(v, s, gap="true_gap") for v in VERSIONS for s in ("resource", "cycles")}
plot_panels(by_true_gap, [("resource", "Resource score (avg % of LUT/FF/BRAM/DSP)"), ("cycles", "Clock cycles")],
            "How far apart synthesis says the two designs are", "figures/order_by_true_gap.png")


def model_pairs_per_bin(version, score, gap="true_gap"):
    true, pred = scores[version][score]
    pairs = pairwise_order(true, pred, SETTINGS)
    codes = np.digitize(pairs[gap], DEFAULT_BINS[1:-1])
    names = [" vs ".join(sorted(x)) for x in zip(MODELS[pairs["i"]], MODELS[pairs["j"]])]
    return pd.Series(names).groupby(codes).nunique().reindex(range(len(DEFAULT_BINS) - 1), fill_value=0).to_numpy()


true_gap_table = pd.concat(by_true_gap.values())[["rule4ml", "score", "bin", "n_pairs", "pct_correct", "ci_low", "ci_high"]]
true_gap_table["model pairs"] = np.concatenate([model_pairs_per_bin(v, s) for v in VERSIONS for s in ("resource", "cycles")])
true_gap_table.round(1)

# %% [markdown]
# ## Each resource on its own
#
# A gap of 50% or more means one value is at least twice the other.
# BRAM is a small part of the resource score here (median share printed below),
# so its errors barely move that score.

# %%
by_resource = {(v, r): gap_table(v, r) for v in VERSIONS for r in ("lut", "ff", "dsp", "bram")}
plot_panels(by_resource, [("lut", "LUT"), ("ff", "FF"), ("dsp", "DSP"), ("bram", "BRAM")],
            "How far apart rule4ml says the two designs are", "figures/order_by_resource.png", ncols=2)
bram_share = (100 * designs["bram"] / designs["board"].map(lambda b: BOARDS[b]["max_bram"])) / 4 / truth_resource
print(f"median share of the true resource score that comes from BRAM: {100 * np.nanmedian(bram_share):.1f}%")
pd.concat(by_resource.values())[["rule4ml", "score", "bin", "n_pairs", "pct_correct", "ci_low", "ci_high"]].round(1)

# %% [markdown]
# ## Which model pairs get flipped
#
# For each pair of models, the share of settings (where both were synthesized and
# not tied) in which rule4ml puts them in the right order.

# %%
def model_pair_table(version, score):
    true, pred = scores[version][score]
    pairs = pairwise_order(true, pred, SETTINGS)
    pairs["models"] = [" vs ".join(sorted(x)) for x in zip(MODELS[pairs["i"]], MODELS[pairs["j"]])]
    out = pairs.groupby("models").agg(settings=("correct", "size"), pct_right=("correct", "mean"),
                                      median_true_gap=("true_gap", "median"))
    out["pct_right"] *= 100
    out["median_true_gap"] *= 100
    return out


flips = pd.concat({(v, s): model_pair_table(v, s) for v in VERSIONS for s in ("resource", "cycles")}, axis=1)
flips.columns = [" ".join(c) for c in flips.columns]
flips.sort_values("0.2.0 resource pct_right").round(1)

# %% [markdown]
# **Automlp.** Its first layer has 7 inputs. In the test splits of all five of
# wa-hls4ml's dense families (the same generators as training), the smallest is 8
# (`check_input_sizes.py`). How much of each version's error involves it:

# %%
automlp_rows = []
for v in VERSIONS:
    for s in ("resource", "cycles"):
        pairs = pairwise_order(*scores[v][s], SETTINGS)
        with_automlp = (MODELS[pairs["i"]] == "Automlp") | (MODELS[pairs["j"]] == "Automlp")
        miss = 1 - pairs["correct"].to_numpy()
        automlp_rows.append({"rule4ml": v, "score": s, "% of pairs with Automlp": 100 * with_automlp.mean(),
                             "% of misses with Automlp": 100 * miss[with_automlp].sum() / miss.sum(),
                             "% right with Automlp": 100 * (1 - miss[with_automlp].mean()),
                             "% right without Automlp": 100 * (1 - miss[~with_automlp].mean())})
automlp_effect = pd.DataFrame(automlp_rows)
automlp_effect.round(1)

# %% [markdown]
# ## Split by hls4ml setting
#
# SNAC-Pack's default rule4ml setting is 8-bit (`ap_fixed<8,3>`), reuse factor 1
# and the Latency strategy on a zcu102 (`get_default_hls_config` in
# `utils/tf_global_search.py`). The exemplar set has no zcu102 runs, so the
# closest subset is 8-bit, reuse factor 1, Latency on the two Alveo boards: only
# 8 settings. SNAC-Pack's call also ends up predicting for Vivado 2019.1 (next
# section), so the table also shows the 2019.1 runs alone.

# %%
def subset_row(name, keep):
    rows = []
    for s in ("resource", "cycles"):
        boot = cluster_bootstrap([(scores[v][s][0][keep], scores[v][s][1][keep]) for v in VERSIONS],
                                 groups=SETTINGS[keep], clusters=MODELS[keep], n_boot=N_BOOT, seed=0)
        for k, v in enumerate(VERSIONS):
            true, pred = scores[v][s]
            n = len(pairwise_order(true[keep], pred[keep], SETTINGS[keep]))
            lo, hi = np.nanpercentile(boot[:, k], [2.5, 97.5])
            rows.append({"subset": name, "score": s, "rule4ml": v, "pairs": n, "% right": pct_right(true, pred, keep),
                         "over models low": lo, "over models high": hi})
    return rows


bits, rf, strategy = designs["bits"].to_numpy(), designs["reuse_factor"].to_numpy(), designs["strategy"].to_numpy()
vivado = designs["vivado"].to_numpy()
default = (bits == 8) & (rf == 1) & (strategy == "Latency")
subsets = {f"{b}-bit": bits == b for b in (2, 8, 16)}
subsets |= {f"reuse factor {r}": rf == r for r in (1, 128, 1024)}
subsets |= {f"{s} strategy": strategy == s for s in ("Latency", "Resource")}
subsets |= {
    "default (8-bit, RF 1, Latency)": default,
    "default, without Bipc": default & NO_BIPC,
    "default, Vivado 2019.1": default & (vivado == "2019.1"),
    "default, Vivado 2019.1, without Bipc": default & (vivado == "2019.1") & NO_BIPC,
}
by_setting = pd.DataFrame([row for name, keep in subsets.items() for row in subset_row(name, keep)])
by_setting.round(1)

# %%
by_vivado = pd.DataFrame([row for vv in ("2019.1", "2020.1") for row in subset_row(f"Vivado {vv}", vivado == vv)])
by_vivado.round(1)

# %% [markdown]
# ## How SNAC-Pack calls rule4ml
#
# **It passes no tool versions.** `check_snacpack_call.py` calls rule4ml 0.2.0
# exactly like nac-opt does, on a small jet tagger with nac-opt's default
# setting. With no hls4ml or Vivado version given, rule4ml returns one row per
# version combination it knows, and nac-opt keeps the first row. nac-opt itself
# pins `hls4ml==1.1.0` in `requirements.txt`.

# %%
call_rows = pd.read_csv("results/snacpack_call_rows_0.2.0.csv", dtype={"HLS4ML Version": str, "Vivado Version": str})
print(f"{len(call_rows)} rows; nac-opt keeps row 0: hls4ml {call_rows['HLS4ML Version'].iloc[0]}, "
      f"Vivado {call_rows['Vivado Version'].iloc[0]}")
call_rows.groupby("HLS4ML Version")["CYCLES"].agg(["min", "max", "count"]).round(1)

# %% [markdown]
# **rule4ml 0.2.0 ignores the clock period.** Its README says the predictors
# assume a 10 ns clock. Designs that differ only in clock period get identical
# 0.2.0 predictions, so for 0.2.0 the 144 settings collapse to 72 distinct inputs.
# The 10 ns runs alone are shown after the table.

# %%
group_keys = ["model", "board", "precision", "reuse_factor", "strategy", "vivado", "hls4ml"]
clock_rows = []
for v in VERSIONS:
    columns = ["lut", "ff", "dsp", "bram", CYCLES[v]]
    p = predictions[v][columns].add_suffix("_pred")
    joined = pd.concat([designs[group_keys + ["clock_ns"]], p], axis=1)
    changes = []
    for _, g in joined.groupby(group_keys):
        if g["clock_ns"].nunique() == 2:
            a, b = g.sort_values("clock_ns")[p.columns].to_numpy()[:2]
            changes.append(np.max(np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-9)))
    clock_rows.append({"rule4ml": v, "pairs differing only in clock": len(changes),
                       "largest relative change in a prediction": max(changes)})
display(pd.DataFrame(clock_rows))
at_10ns = (designs["clock_ns"] == 10.0).to_numpy()
pd.DataFrame([{"rule4ml": v, "score": s, "% right on the 10 ns runs": pct_right(*scores[v][s], at_10ns)}
              for v in VERSIONS for s in ("resource", "cycles")]).round(1)

# %% [markdown]
# **rule4ml 0.3.0 is not a drop-in upgrade for nac-opt.** nac-opt imports
# `rule4ml.models.wrappers.MultiModelWrapper` and reads the columns `LUT (%)`,
# `FF (%)`, `BRAM (%)`, `DSP (%)` and `CYCLES`. In 0.3.0:

# %%
import torch
from rule4ml.surrogates import MultiSurrogate


class JetTagger(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = torch.nn.Linear(16, 64), torch.nn.Linear(64, 32), torch.nn.Linear(32, 5)

    def forward(self, x):
        return self.c(torch.relu(self.b(torch.relu(self.a(x)))))


estimator = MultiSurrogate()
estimator.load_default_surrogates()
columns_030 = estimator.predict(JetTagger(), hls_configs=[{"board": "zcu102", "model": {
    "precision": "ap_fixed<8,3>", "reuse_factor": 1, "strategy": "Latency"}}]).columns
print("rule4ml.models.wrappers exists:", importlib.util.find_spec("rule4ml.models.wrappers") is not None)
print("columns nac-opt reads that 0.3.0 still returns:",
      [c for c in ("LUT (%)", "FF (%)", "BRAM (%)", "DSP (%)", "CYCLES") if c in columns_030])
print("0.3.0 names instead:", [c for c in columns_030 if c.startswith(("BRAM", "CYCLES"))])

# %% [markdown]
# **Does the hls4ml version change the ranking?** `predict_v020_versions.py`
# predicts every design twice with rule4ml 0.2.0, once told hls4ml 0.8.1 (what
# nac-opt's call ends up using) and once hls4ml 1.1.0 (what nac-opt installs),
# with Vivado 2019.1 both times. There is no synthesis truth for hls4ml 1.1.0
# here, so this only counts how often the two versions pick a different winner
# for the same comparison, and how far apart their numbers are. The comparisons
# are between the seven exemplar models, not real search candidates.

# %%
by_hls4ml = {h: pd.read_csv(f"results/predictions_rule4ml_0.2.0_hls4ml-{h}_vivado-2019.1.csv") for h in ("0.8.1", "1.1.0")}
for p in by_hls4ml.values():
    assert (p["uuid"] == designs["uuid"]).all()


def hls4ml_scores(p):
    return {"resource": avg_resource_pct(p["lut"], p["ff"], p["bram"], p["dsp"], designs["board"], round_digits=2),
            "cycles": p["cycles_mean"].to_numpy()}


old, new = hls4ml_scores(by_hls4ml["0.8.1"]), hls4ml_scores(by_hls4ml["1.1.0"])

# Vivado is fixed to 2019.1 here and 0.2.0 ignores the clock, so runs that differ only in clock
# or Vivado version get identical predictions. Count each comparison once: one pair of models
# on one board at one precision, reuse factor and strategy.
comparison = (designs["board"] + "|" + designs["precision"] + "|" + designs["reuse_factor"].astype(str)
              + "|" + designs["strategy"]).to_numpy()
for scores_by_version in (old, new):
    for s in ("resource", "cycles"):
        assert (pd.Series(scores_by_version[s]).groupby([MODELS, comparison]).nunique() == 1).all()
first_of_each = ~pd.DataFrame({"model": MODELS, "comparison": comparison}).duplicated().to_numpy()

version_rows = []
for s in ("resource", "cycles"):
    ratio = old[s] / np.where(new[s] == 0, np.nan, new[s])
    for label, keep in (("all 7", EVERYTHING), ("6, without Bipc", NO_BIPC),
                        ("default setting", default), ("default setting, without Bipc", default & NO_BIPC)):
        k = keep & first_of_each
        # the 0.8.1 order plays the role of "truth": a comparison is kept when 1.1.0 agrees with it
        pairs = pairwise_order(old[s][k], new[s][k], comparison[k])
        version_rows.append({"score": s, "models": label, "comparisons": len(pairs),
                             "same winner": int((pairs["correct"] == 1).sum()),
                             "different winner": int((pairs["correct"] == 0).sum()),
                             "tied under 1.1.0": int((pairs["correct"] == 0.5).sum()),
                             "median 0.8.1 / 1.1.0": float(np.nanmedian(ratio[k]))})
version_effect = pd.DataFrame(version_rows)
version_effect.round(2)

# %% [markdown]
# ## The GraphNorm issue in 0.2.0
#
# rule4ml 0.2.0's GNN calls `GraphNorm` without the batch index
# (`rule4ml/models/architectures.py`, `x_seq = norm(x_seq)`), so it normalizes
# over every model in the same call: a design's prediction changes with the other
# designs it is predicted alongside. The rule4ml authors fixed this in commit
# `653a338` ("Normalize each graph separately in the GNN"), released in 0.3.0.
#
# SNAC-Pack predicts one model per call, so its search never mixes models, and
# everything in this notebook uses one-per-call predictions too. Which way 0.2.0
# is more accurate is not clear: predicting all 887 designs in one call gives a
# slightly lower SMAPE for LUT, FF and cycles but a slightly higher one for DSP,
# and the training batch size of the shipped weights isn't recorded.

# %%
together = pd.read_csv("results/predictions_rule4ml_0.2.0_all_in_one_call.csv")
alone = predictions["0.2.0"]
moved = pd.DataFrame({
    target: {
        "median change per design %": float(np.median(np.abs(together[target] - alone[target]) / np.abs(alone[target]).clip(lower=1e-9)) * 100),
        "largest change %": float(np.max(np.abs(together[target] - alone[target]) / np.abs(alone[target]).clip(lower=1e-9)) * 100),
        "SMAPE % one per call": smape(designs[target], alone[target]),
        "SMAPE % all in one call": smape(designs[target], together[target]),
    }
    for target in ("lut", "ff", "dsp", "cycles_mean")
}).T
moved.round(1)

# %% [markdown]
# ## Summary figure

# %%
summary_rows = [
    ("resource", "all 7", "Resource score, all 7 models"),
    ("resource", "6, without Bipc", "Resource score, without Bipc"),
    ("cycles", "all 7", "Clock cycles, all 7 models"),
    ("cycles", "6, without Bipc", "Clock cycles, without Bipc"),
]
fig, ax = plt.subplots(figsize=(8.6, 3.9))
y = np.arange(len(summary_rows))[::-1]
for k, v in enumerate(VERSIONS):
    vals = [overall[(overall["models"] == m) & (overall["score"] == s) & (overall["rule4ml"] == v)].iloc[0]
            for s, m, _ in summary_rows]
    pct = np.array([r["% right"] for r in vals])
    low = np.array([r["over models low"] for r in vals])
    high = np.array([r["over models high"] for r in vals])
    offset = 0.16 if k == 0 else -0.16
    ax.errorbar(pct, y + offset, xerr=np.array([pct - low, high - pct]), fmt=MARKERS[v], color=COLORS[v],
                markersize=8, elinewidth=2, capsize=3, label=LABELS[v])
    for xi, hi, yi in zip(pct, high, y + offset):
        ax.text(hi + 0.7, yi, f"{xi:.1f}%", ha="left", va="center", fontsize=9, color=INK)
ax.axvline(50, linestyle="--", color=MUTED, linewidth=1)
ax.text(50.6, y[-1] - 0.55, "coin flip", color=MUTED, fontsize=9, va="center")
ax.set_yticks(y)
ax.set_yticklabels([label for _, _, label in summary_rows])
ax.set_ylim(y[-1] - 0.8, y[0] + 0.5)
ax.set_xlim(48, 106)
ax.set_xticks(range(50, 101, 10))
ax.set_xlabel("% of pairs rule4ml puts in the right order (two different models, same setting)")
ax.xaxis.grid(True, color=GRID, linewidth=1)
ax.set_axisbelow(True)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=9.5)
fig.text(0.01, -0.02, "wa-hls4ml exemplar set, 2,362 pairs. Resource score: mean of LUT, FF, BRAM and DSP % of the board.\n"
         "Bars: 95% interval from resampling the seven models. Bipc is the only model with skip connections.",
         color=MUTED, fontsize=8.5, va="top")
fig.savefig("figures/summary.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Save the tables

# %%
overall.to_csv("results/order_overall.csv", index=False)
leave_one_out.to_csv("results/order_leave_one_model_out.csv", index=False)
pd.concat(by_pred_gap.values()).to_csv("results/order_by_predicted_gap.csv", index=False)
true_gap_table.to_csv("results/order_by_true_gap.csv", index=False)
pd.concat(by_resource.values()).to_csv("results/order_by_resource.csv", index=False)
flips.to_csv("results/order_by_model_pair.csv")
by_setting.to_csv("results/order_by_setting.csv", index=False)
by_vivado.to_csv("results/order_by_vivado.csv", index=False)
errors.to_csv("results/error_scores.csv", index=False)
moved.to_csv("results/graphnorm_effect_0.2.0.csv")
pd.DataFrame(clock_rows).to_csv("results/clock_period_effect.csv", index=False)
version_effect.to_csv("results/hls4ml_version_effect_0.2.0.csv", index=False)
automlp_effect.to_csv("results/automlp_effect.csv", index=False)
print("saved")
