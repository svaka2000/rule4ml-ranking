# How often does rule4ml put two designs in the wrong order?

SNAC-Pack's search doesn't synthesize every candidate. It scores each one with rule4ml and keeps the ones that look best, so the search depends on rule4ml picking the right design out of two. The SNAC-Pack 2.0 paper notes that "surrogate rank during search can disagree with Vivado timing." This repo measures how often rule4ml gets the order of two designs wrong, and looks at how nac-opt calls it.

## Results

![rule4ml 0.2.0 vs 0.3.0: percent of architecture pairs in the right order](figures/summary.png)

The test set is the wa-hls4ml exemplar set: seven science models synthesized under up to 144 hls4ml settings. I compared every pair of different models synthesized with the same settings, 2,362 pairs in all.

- **rule4ml 0.2.0, the version nac-opt uses, puts 14% of pairs in the wrong order** on both of SNAC-Pack's hardware scores (85.9% right). rule4ml 0.3.0 gets 94.8% right on the resource score and 94.0% on clock cycles.
- **With only seven models, those numbers are rough.** Resampling the models, 0.2.0 lands anywhere from 74% to 95% right on the resource score. 0.3.0's lead is clear on clock cycles (8.1 points, 95% interval 0.6 to 16.6) but not certain on resources (8.8 points, interval −1.7 to 20.8).
- **0.2.0's misses come from a few model pairs.** It gets Anomaly vs Automlp wrong in a third of the settings, even though Anomaly's real resource score is more than 8 times Automlp's. On the resource score, Automlp vs Quarks and Anomaly vs Bipc are coin flips (54.5% right). 0.3.0 gets Anomaly vs Automlp right in every setting.
- **Leaving out Bipc doesn't change the picture.** Bipc is the only model with skip connections, which SNAC-Pack's hardware-aware search can't build. Without it, 0.2.0 gets 84.2% (resources) and 88.5% (cycles) right, and 0.3.0 gets 93.6% and 96.6%.

## What I found in how nac-opt calls rule4ml

- **It passes no tool versions.** `calculate_hardware_metrics` in `utils/tf_global_search.py` calls `estimator.predict([model], hls_configs=[self.hls_config])` without hls4ml or Vivado versions. So rule4ml 0.2.0 returns 24 rows, one per version combination it knows, and nac-opt keeps the first one: hls4ml 0.8.1 with Vivado 2019.1. But nac-opt itself installs hls4ml 1.1.0 (`requirements.txt`). For a small jet tagger at nac-opt's default setting, the hls4ml 0.8.1 rows predict 112 to 128 clock cycles and the 1.1.0 rows predict 39 to 59 (`check_snacpack_call.py`). To see whether that changes which design wins, `predict_v020_versions.py` predicts every exemplar design once as if built with hls4ml 0.8.1 and once with 1.1.0 (Vivado 2019.1 both times). With the Vivado version fixed and 0.2.0 ignoring the clock, runs that differ only in those give identical predictions, so each comparison (one pair of models on one board at one precision, reuse factor and strategy) is counted once. The resource-score winner stays the same in 725 of 755 comparisons. The clock-cycle winner changes in 97 of 756. At nac-opt's default precision, reuse factor and strategy (8-bit, 1, Latency), it changes in 6 of 30 comparisons without Bipc (13 of 42 with it), and the 0.8.1 estimate there is a median 3.5 times the 1.1.0 one. These are comparisons between the seven exemplar models, not real search candidates, and there's no hls4ml 1.1.0 synthesis data here, so this shows that the version can change the ranking, not which estimate is right.
- **rule4ml 0.3.0 is not a drop-in upgrade.** The `rule4ml.models.wrappers` module that nac-opt imports no longer exists. The `BRAM (%)` and `CYCLES` columns nac-opt reads are now `BRAM_36K (%)` and `CYCLES_MIN`/`CYCLES_MAX`.
- **rule4ml 0.2.0 ignores the clock period.** Its README says the predictors assume a 10 ns clock, and in all 397 pairs of designs that differ only in clock period, both designs get identical 0.2.0 predictions. On the 10 ns runs alone it still orders 85.8% (resources) and 86.1% (cycles) of pairs right, so this doesn't explain its misses.
- **rule4ml 0.2.0's GNN normalizes across the whole predict call.** It calls `GraphNorm` without the batch index (`rule4ml/models/architectures.py`, `x_seq = norm(x_seq)`), so a design's prediction depends on which other designs are predicted with it. One design gets 14,405 LUTs predicted alone and 11,533 when all 887 designs go in one call. The rule4ml authors fixed this on Nov 13 in commit `653a338` ("Normalize each graph separately in the GNN"), which shipped in 0.3.0. SNAC-Pack predicts one model per call, so its search never mixes models, and every 0.2.0 result here uses one model per call too. It isn't clear which way 0.2.0 is more accurate: predicting all 887 designs in one call gives slightly lower LUT, FF and cycle error (LUT SMAPE 81.8% vs 85.3%) but slightly higher DSP error, and the batch size used to train the shipped weights isn't recorded.

## Other results (all in the notebook)

- **SNAC-Pack's default setting** (8-bit, reuse factor 1, Latency) has only 8 settings and 145 pairs, too few to conclude anything. 0.2.0 orders clock cycles right for 81.4% of those pairs, but 22 of its 27 misses involve Bipc, and without Bipc it gets 95.3% right.
- **Close pairs.** When two designs' real latencies are within 5% of each other, 0.2.0 picks the faster one 54.3% of the time and 0.3.0 76.0% of the time. Those 129 pairs come from only 10 model pairs, and each model pair is mostly right or mostly wrong, so this measures those model pairs more than closeness itself.
- **BRAM.** When 0.2.0 predicts one design needs at least twice the BRAM of the other, the other design is the one that needs more in 91% of those pairs (169 pairs). BRAM is a median 0.6% of the resource score here, so this barely moves that score.
- **Reuse factor 1024.** 0.2.0 orders the resource score right for 74.0% of pairs, compared with 94.8% for 0.3.0. Resampling the models, 0.2.0's number could be anywhere from 42% to 98%.
- **Automlp.** Automlp is in 28.8% of the pairs but 48.2% of 0.2.0's resource-score misses. Its first layer has 7 inputs; in the test splits of all five of wa-hls4ml's dense families (the same generators as training), the smallest is 8 (`check_input_sizes.py`). 0.3.0, trained on the same data, gets 96.1% of Automlp's pairs right on the resource score, so the small input can't be the whole story. This is a pattern, not a proven cause.
- Figures: [pairs by how far apart rule4ml says they are](figures/order_by_predicted_gap.png), [by how far apart synthesis says they are](figures/order_by_true_gap.png), and [each resource on its own](figures/order_by_resource.png).

## What I tested

- **Data.** The wa-hls4ml exemplar set: 887 synthesis runs of seven hand-built science models (Anomaly, Automlp, Bipc, Cookie, Jet, Particle, Quarks). Each was synthesized under up to 144 settings: 2 boards, 3 bit widths, 3 reuse factors, 2 strategies, 2 clock periods and 2 Vivado versions. The wa-hls4ml paper uses these runs as a test set, and rule4ml 0.3.0's tutorial says they were kept out of its predictors' training data. rule4ml 0.2.0's README says its newer predictors were trained on wa-hls4ml; I couldn't find whether the exemplar runs were held out of that training.
- **Predictors.** rule4ml 0.2.0's default GNN predictors (what nac-opt uses; its `requirements.txt` pins `rule4ml==0.2.0`) and rule4ml 0.3.0's default Transformer predictors.
- **Scores.** The two hardware scores SNAC-Pack ranks by (`utils/tf_global_search.py`, `calculate_hardware_metrics`): the resource score, which is the mean of LUT %, FF %, BRAM % and DSP % of the board, and clock cycles. Predicted percentages are rounded to 2 digits first, because that's how rule4ml hands them to SNAC-Pack.
- **Pairs.** The search compares different architectures under the same settings, so I compare every pair of different models synthesized with identical settings.
- **Counting.** A pair is right when rule4ml says the same design is cheaper (or faster) as synthesis does. Pairs tied in synthesis are left out. Exact ties in the prediction count as half right.
- **Intervals.** Two kinds, both from 2,000 resamples. "Over settings" resamples whole hls4ml settings and says how sure we are about these seven models. "Over models" resamples whole models and says how much the result would move with a different set of models. With seven models, the second one is much wider, and it's the one to use for any general claim.

## Checks

- **Same numbers SNAC-Pack's call path gives.** `predict_v020.py` re-predicts 40 designs by rebuilding each as a Keras model and calling `MultiModelWrapper.predict`, the way SNAC-Pack's search does, and stops if any value differs by more than rule4ml's 2-digit rounding. Two differences from SNAC-Pack's real call: the check passes each design's own tool versions (SNAC-Pack passes none), and Bipc can't be rebuilt because the dataset doesn't record which layers feed its skip connections.
- **Error scores.** For 0.3.0, SMAPE matches rule4ml's own `evaluate()` exactly. There's no clean outside reference for 0.2.0: the wa-hls4ml paper's GNN uses GATv2 layers, while rule4ml 0.2.0's uses GINConv layers, so they are different models.
- **Reproducible.** A fresh clone, run with the steps below, reproduces every file in `results/` byte for byte.
- **Unit tests.** 30 tests in `test_ranking.py` and `test_exemplar.py` cover the pair counting, ties, gap bins, both bootstraps, data parsing and SNAC-Pack's resource score.

## Limits

- Seven models. That's the main limit, and the "over models" intervals show it.
- SNAC-Pack's default board is the zcu102, and the exemplar set only has Alveo U200 and U250 runs.
- rule4ml 0.3.0 has no Vivado 2020.1 data in training (it warns about this), and 489 of the 887 designs used 2020.1. It still orders 94.2% of the 2020.1 pairs right on the resource score, compared with 95.6% on 2019.1.
- 0.2.0 predicts the average of min and max cycles, and 0.3.0 predicts max cycles. Each is scored against its own target. The two differ by at most 0.6% on these designs, and no pair changes gap group.

## Run it

```bash
uv sync                          # Python 3.12 environment with rule4ml 0.3.0
uv run python predict_v030.py    # downloads the exemplar set, predicts with 0.3.0
uv run python check_input_sizes.py
```

rule4ml 0.2.0 needs Python 3.11 and TensorFlow 2.15, so it runs in a nac-opt environment instead (nac-opt's `requirements.txt` pins `rule4ml==0.2.0`). I used Python 3.11.15 with rule4ml 0.2.0, TensorFlow 2.15.1, Keras 2.15.0, torch 2.6.0 and torch-geometric 2.8.1:

```bash
/path/to/nac-opt-env/bin/python predict_v020.py
/path/to/nac-opt-env/bin/python check_snacpack_call.py
/path/to/nac-opt-env/bin/python predict_v020_versions.py
```

Then the analysis and the tests:

```bash
uv run jupytext --to ipynb analysis.py
uv run jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
uv run pytest
```

## Files

| File | What it does |
|---|---|
| `ranking.py` | Pair counting, gap bins, bootstrap intervals over settings or models |
| `exemplar.py` | Reads the exemplar set; SNAC-Pack's resource score |
| `predict_v030.py`, `predict_v020.py` | Predictions from each rule4ml version |
| `check_snacpack_call.py` | Calls rule4ml 0.2.0 exactly the way nac-opt does and saves every row |
| `predict_v020_versions.py` | Predicts every design with rule4ml 0.2.0 as if built with hls4ml 0.8.1 and with 1.1.0 |
| `check_input_sizes.py` | First-layer input sizes in the test splits of wa-hls4ml's five dense families, and in the exemplar models |
| `analysis.ipynb` | All results and figures (`analysis.py` is the same notebook as a script) |
| `results/` | Every table behind the figures, as CSV |

Data: [wa-hls4ml](https://huggingface.co/datasets/fastmachinelearning/wa-hls4ml) (CC BY-NC 4.0). The scripts download the raw files; `results/exemplar_designs.csv` is a table made from them, under the same license.
