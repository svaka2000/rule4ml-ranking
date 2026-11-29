# How often does rule4ml put two designs in the wrong order?

SNAC-Pack's search doesn't synthesize every candidate. It scores each one with rule4ml and keeps the ones that look best, so the search depends on rule4ml picking the right design out of two. The SNAC-Pack 2.0 paper notes that "surrogate rank during search can disagree with Vivado timing." This repo measures how often that happens.

## Results

![rule4ml 0.2.0 vs 0.3.0: percent of architecture pairs in the right order](figures/summary.png)

On 2,362 pairs of different science models synthesized with the same hls4ml settings:

- **rule4ml 0.2.0, the version nac-opt uses, puts 14% of pairs in the wrong order** on both of SNAC-Pack's hardware scores (85.9% right on the resource score, 85.9% on clock cycles). rule4ml 0.3.0 gets 94.8% and 94.0% right.
- **At SNAC-Pack's default setting** (8-bit, reuse factor 1, Latency strategy), 0.2.0 ranks the resource score well (94.5% right) but gets the latency order wrong for about 1 pair in 5 (81.4% right, 95% interval 72.9 to 88.7%). 0.3.0 gets 95.9% right there. This is the kind of disagreement with Vivado timing that the SNAC-Pack 2.0 paper describes for one checkpoint, measured here over 145 pairs.
- **Close pairs are the hard ones.** When two designs' real latencies are within 5% of each other, 0.2.0 picks the faster one 54.3% of the time, about a coin flip. 0.3.0 picks it 76.0% of the time.
- **0.2.0's BRAM ordering runs backwards for big gaps.** When 0.2.0 predicts one design needs more than 50% more BRAM than the other, the other design is the one that needs more in 91% of those pairs (169 pairs). BRAM is one of the four parts of the resource score.
- **0.2.0's resource ranking breaks down at reuse factor 1024**: 74.0% right, compared with 94.8% for 0.3.0.

![Percent of pairs in the right order, grouped by how far apart rule4ml says the designs are](figures/order_by_predicted_gap.png)

The notebook also has the same pairs grouped by how far apart synthesis says they are ([figure](figures/order_by_true_gap.png)), each resource on its own ([figure](figures/order_by_resource.png)), which model pairs get flipped most, and splits by bit width, reuse factor, strategy and Vivado version.

## What I tested

- **Data.** The wa-hls4ml exemplar set: 887 synthesis runs of seven hand-built science models (Jet, Anomaly, Particle, Cookie, Bipc, Quarks, Automlp). Each model was synthesized under up to 144 hls4ml settings: 2 boards, 3 bit widths, 3 reuse factors, 2 strategies, 2 clock periods and 2 Vivado versions. rule4ml's tutorial says these models were kept out of its predictors' training data.
- **Predictors.** rule4ml 0.2.0, whose default GNN predictors are what nac-opt uses (`requirements.txt` pins `rule4ml==0.2.0`), and rule4ml 0.3.0 (Nov 19, 2026), whose defaults are Transformers.
- **Scores.** The two hardware scores SNAC-Pack ranks by (`utils/tf_global_search.py`, `calculate_hardware_metrics`): the resource score, which is the mean of LUT %, FF %, BRAM % and DSP % of the board, and clock cycles. Predicted percentages are rounded to 2 digits first, because that's how rule4ml hands them to SNAC-Pack.
- **Pairs.** The search compares different architectures under the same settings, so I compare every pair of different models synthesized with identical settings: 2,362 pairs over 144 settings.
- **Counting.** A pair is right when rule4ml says the same design is cheaper (or faster) as synthesis does. Pairs tied in synthesis are left out. Exact ties in the prediction count as half right.
- **Gaps.** Pairs are grouped by how far apart the two designs are, |a − b| / max(a, b), using either rule4ml's numbers (what the search sees) or synthesis numbers.
- **Intervals.** 95% bootstrap intervals from resampling whole settings with replacement, 2,000 times, since every design shows up in several pairs.

## A bug in rule4ml 0.2.0, already fixed upstream

rule4ml 0.2.0's GNN calls `GraphNorm` without the batch index (`rule4ml/models/architectures.py`, `x_seq = norm(x_seq)`), so it normalizes layer features over every model in the same call. A design's prediction then depends on which other designs it's predicted with. For example, one Automlp design gets 14,405 LUTs when predicted alone, 13,849 next to a Jet model, and 11,533 when all 887 designs go in one call.

rule4ml fixed this in commit `653a338` ("Normalize each graph separately in the GNN"), which shipped in 0.3.0. SNAC-Pack predicts one model per call, so its search doesn't mix models, but nac-opt still pins 0.2.0, so anything that scores several models in one call gets shifted numbers. All 0.2.0 results here use one model per call, like SNAC-Pack.

How much it matters: predicting all 887 designs in one call instead of one at a time moves the median LUT prediction by 28%, and some by more than 500%.

## Checks

- **Same numbers SNAC-Pack would get.** `predict_v020.py` re-predicts 40 designs by rebuilding each as a Keras model and calling `MultiModelWrapper.predict`, the way SNAC-Pack's search does, and stops if any value differs by more than rule4ml's 2-digit rounding. (Bipc can't be rebuilt: it has skip connections and the dataset doesn't record which layers feed them.)
- **Error scores.** SMAPE and R² for both versions are in the notebook. For 0.3.0 they match rule4ml's own `evaluate()` exactly. For 0.2.0 on the Jet model, SMAPE is 81.9% on LUTs and 87.1% on cycles, close to the 80.8% and 86.6% in the wa-hls4ml paper's Table 5. The paper scored its GNN after removing activation layers; I keep them because SNAC-Pack passes them to rule4ml.
- **Unit tests.** 26 tests in `test_ranking.py` and `test_exemplar.py` cover the pair counting, ties, gap bins, bootstrap, data parsing and SNAC-Pack's resource score.

## Limits

- Seven models. The 2,362 pairs come from 21 model pairs under many settings, so this says how rule4ml ranks these seven, not every model a search might try.
- SNAC-Pack's default board is the zcu102, and the exemplar set only has Alveo U200 and U250 runs. So "SNAC-Pack's default setting" here means the same bit width, reuse factor and strategy on the Alveo boards. That subset is only 8 settings and 145 pairs, which is why its intervals are wide.
- rule4ml 0.3.0 has no Vivado 2020.1 data in training (it warns about this), and 489 of the 887 designs used 2020.1. Its results are a little lower on 2020.1 (94.2% vs 95.6% on the resource score) but still well above 0.2.0's.
- 0.2.0 predicts the average of min and max cycles, and 0.3.0 predicts max cycles. Each is scored against its own target. The two differ by at most 0.6% on these designs, and no pair changes gap group.

## Run it

```bash
uv sync                          # Python 3.12 environment with rule4ml 0.3.0
uv run python predict_v030.py    # downloads the exemplar set, predicts with 0.3.0
```

rule4ml 0.2.0 needs Python 3.11 and TensorFlow 2.15, so it runs in a nac-opt environment instead (nac-opt's `requirements.txt` pins `rule4ml==0.2.0`). I used Python 3.11.15 with rule4ml 0.2.0, TensorFlow 2.15.1, Keras 2.15.0, torch 2.6.0 and torch-geometric 2.8.1:

```bash
/path/to/nac-opt-env/bin/python predict_v020.py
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
| `ranking.py` | Pair counting, gap bins, bootstrap intervals |
| `exemplar.py` | Reads the exemplar set; SNAC-Pack's resource score |
| `predict_v030.py`, `predict_v020.py` | Predictions from each rule4ml version |
| `analysis.ipynb` | All results and figures (`analysis.py` is the same notebook as a script) |
| `results/` | Every table behind the figures, as CSV |

Data: [wa-hls4ml](https://huggingface.co/datasets/fastmachinelearning/wa-hls4ml) (CC BY-NC 4.0). The scripts download the raw files; `results/exemplar_designs.csv` is a table made from them, under the same license.
