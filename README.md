# How often does rule4ml put two designs in the wrong order?

SNAC-Pack searches for neural networks that are both accurate and cheap to run on an FPGA, and [nac-opt](https://github.com/fastmachinelearning/nac-opt) is its code. Its hardware-aware search doesn't synthesize every candidate. It estimates each candidate's FPGA resources and clock cycles with [rule4ml](https://github.com/IMPETUS-UdeS/rule4ml), a set of trained predictors that stand in for synthesis, and weighs those estimates against accuracy. So the search depends on rule4ml getting the order right: when synthesis says one design is smaller or faster than another, rule4ml should say the same. The [SNAC-Pack 2.0 paper](https://arxiv.org/abs/2605.16138) found that its accuracy-focused model was slower than the baseline after synthesis, "which shows that surrogate rank during search can disagree with Vivado timing."

This repo measures how often rule4ml gets that order right, for rule4ml 0.2.0 (the version nac-opt pins) and 0.3.0, on real synthesis results from the [wa-hls4ml](https://huggingface.co/datasets/fastmachinelearning/wa-hls4ml) exemplar set. It also looks at how nac-opt calls rule4ml.

![rule4ml 0.2.0 vs 0.3.0: percent of pairs in the right order](figures/summary.png)

## Terms

- hls4ml turns a trained neural network into an FPGA design, and Vivado synthesizes it. wa-hls4ml is a dataset of those synthesis results. Its exemplar set has seven hand-built science models (Anomaly, Automlp, Bipc, Cookie, Jet, Particle, Quarks), and every exemplar run used hls4ml 0.8.1.
- A setting is one combination of what the exemplar runs vary: board (Alveo U200 or U250), precision (2, 8 or 16 bits), reuse factor (1, 128 or 1024; how many times each multiplier is reused, so 1 is fully parallel), strategy (Latency or Resource), clock period (5 or 10 ns) and Vivado version (2019.1 or 2020.1). That makes 144 settings.
- A design is one model synthesized at one setting. There are 887.
- A pair is two different models synthesized at the same setting, since the search compares different networks under the same settings. There are 2,362.
- nac-opt's search uses two hardware scores (`calculate_hardware_metrics` in `utils/tf_global_search.py`): the resource score, which is the mean of LUT %, FF %, BRAM % and DSP % of the board, and clock cycles. A pair is in the right order when rule4ml and synthesis agree on which design has the lower score.

## Results

- rule4ml 0.2.0 puts 85.9% of pairs in the right order, on both the resource score and clock cycles. 0.3.0 gets 94.8% right on the resource score and 94.0% on clock cycles.
- With only seven models, these numbers are rough. Resampling whole models, 0.2.0's resource-score result could be anywhere from 74% to 95%. 0.3.0 is ahead by 8.1 points on clock cycles (95% interval 0.6 to 16.6). On the resource score it's ahead by 8.8 points, but that interval (−1.7 to 20.8) includes zero.
- Most of 0.2.0's misses come from a handful of model combinations: 6 of the 21 account for three quarters of its resource-score misses. It gets Anomaly vs Automlp wrong in a third of the settings, even though Anomaly's real resource score is more than 8 times Automlp's. Automlp vs Quarks and Anomaly vs Bipc are coin flips on the resource score (54.5% right). 0.3.0 gets Anomaly vs Automlp right in every setting.
- Without Bipc, each of these four numbers moves by less than 3 points: 0.2.0 gets 84.2% (resource score) and 88.5% (clock cycles), and 0.3.0 gets 93.6% and 96.6%. Bipc is the only model with skip connections, and in hardware-aware mode nac-opt's planner leaves out ConvAttn, its only block with a skip connection (`utils/search_planner.py`).
- At nac-opt's default config (`ap_fixed<8,3>`, reuse factor 1, Latency), which covers 8 of the 144 settings and 145 pairs, 0.2.0 does better than 0.3.0 on the resource score (94.5% vs 91.0%) and worse on clock cycles (81.4% vs 95.9%). Without Bipc (106 pairs) it's 98.1% vs 87.7% on the resource score and 95.3% vs 98.1% on clock cycles. These subsets are small, so I wouldn't read much into either difference.

## How nac-opt calls rule4ml

Checked on the automl-2026 branch at commit [`90a8607`](https://github.com/fastmachinelearning/nac-opt/tree/90a8607aba41e76fa85e27ce957518e66f2d6fb6).

- `calculate_hardware_metrics` calls `estimator.predict([model], hls_configs=[self.hls_config])` and keeps the first row of the result. With no hls4ml or Vivado version given, rule4ml 0.2.0 returns one row for each of the 24 version combinations it knows, and the first row is hls4ml 0.8.1 with Vivado 2019.1. nac-opt's `requirements.txt` installs hls4ml 1.1.0.
- The estimates for the two hls4ml versions can be far apart. For a small jet tagger at nac-opt's defaults, the hls4ml 0.8.1 rows predict 112 to 128 clock cycles and the 1.1.0 rows predict 39 to 59 (`check_snacpack_call.py`). For the exemplar models at the defaults, leaving out Bipc, the 0.8.1 clock-cycle estimate is a median 3.5 times the 1.1.0 one.
- That can change which design wins. `predict_v020_versions.py` predicts every exemplar design once as if built with hls4ml 0.8.1 and once with 1.1.0. Here a comparison is two models on one board at one precision, reuse factor and strategy. Switching to the 1.1.0 estimate changes the winner in 27 of 755 resource-score comparisons and 97 of 756 clock-cycle comparisons. At nac-opt's defaults it changes the clock-cycle winner in 6 of 30 comparisons without Bipc (13 of 42 with it).
- This doesn't show which estimate is right. All the exemplar runs used hls4ml 0.8.1, so there's no 1.1.0 synthesis to check against, and these are exemplar models, not search candidates.
- rule4ml 0.3.0 isn't a drop-in upgrade for nac-opt. The `rule4ml.models.wrappers` module nac-opt imports no longer exists, and the `BRAM (%)` and `CYCLES` columns it reads are now `BRAM_36K (%)` and `CYCLES_MIN`/`CYCLES_MAX`.

<details>
<summary>Why each comparison is counted once</summary>

`predict_v020_versions.py` fixes Vivado at 2019.1, and rule4ml 0.2.0 gives the same estimate at 5 and 10 ns (see "More results"). So runs that differ only in Vivado version or clock period get identical predictions, and counting them separately would count the same comparison several times. With the 1.1.0 estimates, 3 of the 755 resource-score comparisons become exact ties, which is why 725 stay the same and 27 change.

</details>

## Limits

- These are seven hand-built models, not search candidates, and most pairs are far apart. On the resource score, 1,692 of the 2,362 pairs differ by a factor of 2 or more, and only 78 are within 5% of each other. On those 78 close pairs, 0.2.0 gets 67.9% right and 0.3.0 gets 73.7%, though they come from only 6 model combinations. A search compares candidates that can be much closer than this, so these overall numbers probably make both versions look better than they would on real search candidates.
- Seven models. The intervals from resampling models show how much that limits any general claim.
- nac-opt's default board is the zcu102, and the exemplar set only has Alveo U200 and U250 runs.
- rule4ml 0.3.0 has no Vivado 2020.1 data in training (it warns about this), and 489 of the 887 designs used 2020.1. It still orders 94.2% of the 2020.1 pairs right on the resource score, compared with 95.6% on 2019.1.

<details>
<summary>More results (all in the notebook)</summary>

- Close pairs on clock cycles. When two designs' real cycle counts are within 5% of each other, 0.2.0 picks the faster one 54.3% of the time and 0.3.0 76.0% of the time. Those 129 pairs come from only 10 model combinations, and each combination is mostly right or mostly wrong, so this measures those combinations more than closeness itself.
- BRAM. When 0.2.0 predicts that one design needs at least twice the BRAM of the other, the design predicted to need less actually needs more in 91% of those pairs (169 pairs). BRAM is a median 0.6% of the resource score here, so this barely moves that score.
- Reuse factor 1024. 0.2.0 orders the resource score right for 74.0% of pairs, compared with 94.8% for 0.3.0. Resampling the models, 0.2.0's number could be anywhere from 42% to 98%.
- Automlp. Automlp is in 28.8% of the pairs but 48.2% of 0.2.0's resource-score misses. Its first layer has 7 inputs. In the test splits of all five of wa-hls4ml's dense families (generated fully connected networks, from the same generators as the training data), the smallest is 8 (`check_input_sizes.py`). 0.3.0, trained on the same data, gets 96.1% of Automlp's pairs right on the resource score, so the small input can't be the whole story. I haven't tested whether the small input causes these misses.
- Clock period. rule4ml 0.2.0's README says its predictors assume a 10 ns clock. In all 397 cases where a model was synthesized at both 5 and 10 ns with everything else the same, 0.2.0 gives identical estimates for the two runs. On the 10 ns runs alone it still orders 85.8% (resource score) and 86.1% (clock cycles) of pairs right, so this doesn't explain its misses.
- Figures: [pairs grouped by how far apart rule4ml says they are](figures/order_by_predicted_gap.png), [by how far apart synthesis says they are](figures/order_by_true_gap.png), and [each resource on its own](figures/order_by_resource.png).

</details>

<details>
<summary>How the numbers are computed</summary>

- The data is the wa-hls4ml exemplar set: 887 synthesis runs of the seven models, each under up to 144 settings. The wa-hls4ml paper uses these runs as a test set, and rule4ml 0.3.0's tutorial says they were kept out of its predictors' training data. rule4ml 0.2.0's README says its newer predictors were trained on wa-hls4ml; I couldn't find whether the exemplar runs were held out of that training.
- The predictors are rule4ml 0.2.0's default GNN predictors (what nac-opt uses; its `requirements.txt` pins `rule4ml==0.2.0`) and rule4ml 0.3.0's default Transformer predictors. Each design is predicted with its own board, settings and tool versions.
- Predicted percentages are rounded to 2 digits before they're averaged into the resource score, because that's how rule4ml hands them to nac-opt. 0.2.0 predicts the average of min and max cycles and 0.3.0 predicts max cycles; each is scored against its own target. The two differ by at most 0.6% on these designs, and no pair moves to a different gap group (the 0-5%, 5-10%, 10-25%, 25-50% and 50%+ groups in the figures).
- Pairs tied in synthesis are left out, and exact ties in the prediction count as half right.
- The intervals come in two kinds, both from 2,000 resamples. "Over settings" resamples whole settings and says how sure we can be about these seven models. "Over models" resamples whole models and says how much the result would move with a different set of models. With seven models the second is much wider, and it's the one to use for any general claim. The intervals quoted above are over models.

</details>

<details>
<summary>Checks on the predictions and the method</summary>

- `predict_v020.py` re-predicts 40 designs by rebuilding each as a Keras model and calling `MultiModelWrapper.predict`, the way nac-opt's search does, and stops if any value differs by more than rule4ml's 2-digit rounding. Two differences from nac-opt's real call: the check passes each design's own tool versions (nac-opt passes none), and Bipc can't be rebuilt because the dataset doesn't record which layers feed its skip connections.
- The estimates themselves are far off, especially 0.2.0's. SMAPE (symmetric mean absolute percentage error, which runs from 0 to 200%) is 85% on LUTs and 119% on FFs for 0.2.0, and 23% and 42% for 0.3.0 (`results/error_scores.csv`). An estimate can be far off and still get the order right when the two designs are far apart, and most pairs here are. For 0.3.0, SMAPE matches rule4ml's own `evaluate()` exactly. There's no clean outside reference for 0.2.0: the wa-hls4ml paper's GNN uses GATv2 layers, while rule4ml 0.2.0's uses GINConv layers, so they're different models.
- rule4ml 0.2.0's GNN calls `GraphNorm` without the batch index (`rule4ml/models/architectures.py`, `x_seq = norm(x_seq)`), so it normalizes all the designs in one predict call together, and a design's estimate depends on which others are predicted with it. One design gets 14,405 LUTs predicted alone and 11,533 when all 887 designs go in one call. The rule4ml authors fixed this on Nov 13 in commit `653a338` ("Normalize each graph separately in the GNN"), which shipped in 0.3.0. nac-opt predicts one model per call, so its search isn't affected, and every 0.2.0 result here uses one design per call too. Predicting all 887 in one call gives slightly lower LUT, FF and cycle error (LUT SMAPE 81.8% vs 85.3%) but slightly higher DSP error, and the batch size used to train the shipped weights isn't recorded, so it isn't clear which way is more accurate.
- A fresh clone, run with the steps below, reproduces every file in `results/` byte for byte.
- 30 unit tests in `test_ranking.py` and `test_exemplar.py` cover the pair counting, ties, gap groups, both kinds of intervals, data parsing and the resource score.

</details>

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
| `ranking.py` | Pair counting, gap groups, bootstrap intervals over settings or models |
| `exemplar.py` | Reads the exemplar set; nac-opt's resource score |
| `predict_v030.py`, `predict_v020.py` | Predictions from each rule4ml version |
| `check_snacpack_call.py` | Calls rule4ml 0.2.0 exactly the way nac-opt does and saves every row |
| `predict_v020_versions.py` | Predicts every design with rule4ml 0.2.0 as if built with hls4ml 0.8.1 and with 1.1.0 |
| `check_input_sizes.py` | First-layer input sizes in the test splits of wa-hls4ml's five dense families, and in the exemplar models |
| `analysis.ipynb` | All results and figures (`analysis.py` is the same notebook as a script) |
| `results/` | Every table behind the figures, as CSV |

Data: [wa-hls4ml](https://huggingface.co/datasets/fastmachinelearning/wa-hls4ml) (CC BY-NC 4.0). The scripts download the raw files; `results/exemplar_designs.csv` is a table made from them, under the same license.
