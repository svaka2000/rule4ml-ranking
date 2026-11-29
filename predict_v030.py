"""Predict every exemplar design with rule4ml 0.3.0's default predictors.

Run with this project's environment:  uv run python predict_v030.py

Writes:
  data/exemplar_models.json             copy of the dataset file (for predict_v020.py)
  results/exemplar_designs.csv          one row per design: model, settings, synthesis results
  results/predictions_rule4ml_0.3.0.csv rule4ml 0.3.0 predictions, same row order
  results/scores_rule4ml_0.3.0.csv      rule4ml's own error scores (SMAPE, RMSE, R2) as a sanity check
"""

import os
import shutil

import numpy as np
import pandas as pd
import rule4ml
from rule4ml import dataset
from rule4ml.surrogates import TorchSurrogate

from exemplar import designs_table, download_exemplar, load_records

# our column name -> rule4ml 0.3.0 default predictor file
PREDICTORS = {"lut": "LUT", "ff": "FF", "dsp": "DSP", "bram": "BRAM", "cycles_max": "CYCLES_MAX"}


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    json_path = "data/exemplar_models.json"
    shutil.copyfile(download_exemplar(), json_path)
    designs = designs_table(load_records(json_path))
    designs.to_csv("results/exemplar_designs.csv", index=False)

    npz_path = "data/exemplar.npz"
    if not os.path.exists(npz_path):
        dataset.prepare([json_path], npz_path)
    records = dataset.load(npz_path)
    if list(records.record_ids) != designs["uuid"].tolist():
        raise RuntimeError("rule4ml's records are not in the same order as the JSON file")

    weights = os.path.join(os.path.dirname(rule4ml.__file__), "models", "weights", "default")
    predictions = pd.DataFrame({"uuid": designs["uuid"]})
    scores = []
    for column, name in PREDICTORS.items():
        predictor = TorchSurrogate()
        predictor.load(os.path.join(weights, f"{name}.config.json"), os.path.join(weights, f"{name}.weights.pt"))
        predictions[column] = predictor.predict_dataset(records)[:, 0]

        truth = records.targets([column], "resource_report")[:, 0]
        if not np.allclose(truth, designs[column].to_numpy()):
            raise RuntimeError(f"rule4ml's {column} targets do not match the JSON file")
        score = predictor.evaluate(records)[column]
        scores.append({"target": column, **{k: float(v) for k, v in dict(score).items()}})

    predictions.to_csv("results/predictions_rule4ml_0.3.0.csv", index=False)
    pd.DataFrame(scores).to_csv("results/scores_rule4ml_0.3.0.csv", index=False)
    print(f"rule4ml {rule4ml.__version__}: predicted {len(predictions)} designs")
    print(pd.DataFrame(scores).to_string(index=False))


if __name__ == "__main__":
    main()
