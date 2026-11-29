"""Predict every exemplar design with rule4ml 0.2.0's default GNN predictors.

These are the predictors nac-opt uses: its requirements pin rule4ml==0.2.0,
and SNAC-Pack calls MultiModelWrapper().load_default_models(), which loads
rule4ml/models/weights/v2/gnn.

rule4ml 0.2.0 needs Python 3.11 with TensorFlow 2.15, so it runs in a nac-opt
environment instead of this project's (tested with Python 3.11.15, rule4ml 0.2.0,
TensorFlow 2.15.1, Keras 2.15.0, torch 2.6.0, torch-geometric 2.8.1):

    /path/to/nac-opt-env/bin/python predict_v020.py

Run predict_v030.py first: it downloads data/exemplar_models.json.

Writes:
  results/predictions_rule4ml_0.2.0.csv   predictions, same row order as results/exemplar_designs.csv
  results/check_snacpack_path_0.2.0.csv   the same designs predicted the way SNAC-Pack calls rule4ml
"""

import json
import os

import numpy as np
import pandas as pd
import rule4ml
from rule4ml.models.wrappers import MultiModelWrapper
from rule4ml.parsers.data_parser import json_to_df
from rule4ml.parsers.network_parser import keras_model_from_config

from exemplar import designs_table, load_records

JSON_PATH = "data/exemplar_models.json"
N_CHECK = 40  # designs to re-predict through SNAC-Pack's own call path


def predict_from_records(wrappers, records, one_at_a_time=True):
    """Predict straight from the dataset records, the way rule4ml builds its training data.

    rule4ml 0.2.0's GNN calls GraphNorm without the batch index
    (rule4ml/models/architectures.py, `x_seq = norm(x_seq)`), so it normalizes
    over every model in the same call: a design's prediction changes with the
    other designs it is predicted alongside. Upstream fixed this in commit
    653a338 ("Normalize each graph separately in the GNN"), released in 0.3.0.
    SNAC-Pack predicts one model per call, so by default we do the same.
    """
    out = {}
    for wrapper in wrappers:
        # json_to_df edits the records it is given, so give it a fresh copy
        inputs = json_to_df(json.loads(json.dumps(records)), wrapper.global_categorical_maps,
                            wrapper.sequential_categorical_maps, normalize=False, max_workers=4)
        if inputs["uuid"].tolist() != [r["meta_data"]["uuid"] for r in records]:
            raise RuntimeError("rule4ml reordered the records")
        if one_at_a_time:
            # The GNN masks out zero-padded layers, so slicing one row of the padded table is safe;
            # the check against SNAC-Pack's call path in main() confirms it.
            values = [np.asarray(wrapper.predict_from_df(inputs.iloc[[k]].copy()))[0, 0] for k in range(len(inputs))]
        else:
            values = np.asarray(wrapper.predict_from_df(inputs.copy()))[:, 0]
        out[wrapper.output_labels[0]] = np.asarray(values, dtype=float)
    return out


def predictions_table(designs, predicted):
    table = pd.DataFrame({"uuid": designs["uuid"]})
    for column in ("lut", "ff", "dsp", "bram", "cycles", "interval"):
        table[column] = predicted[column]
    return table.rename(columns={"cycles": "cycles_mean", "interval": "interval_mean"})


def has_skip_connections(record):
    return any(layer["class_name"] == "Add" for layer in record["model_config"])


def predict_like_snacpack(estimator, record, design):
    """Rebuild the Keras model and call MultiModelWrapper.predict, as SNAC-Pack's search does.

    Only works for plain chains of layers: the dataset does not record which
    layers feed an Add layer, so models with skip connections can't be rebuilt.
    """
    import keras

    keras.backend.clear_session()
    layers = json.loads(json.dumps(record["model_config"]))
    for layer in layers:
        # The dataset stores the input layer's shape as [[None, n]]; rule4ml 0.2.0 expects [None, n].
        shape = layer.get("input_shape")
        if layer["class_name"] == "InputLayer" and shape and isinstance(shape[0], list):
            layer["input_shape"] = shape[0]
    model = keras_model_from_config(layers)
    hls_config = {
        "board": design["board"],
        "clock_period": design["clock_ns"],
        "model": {
            "precision": design["precision"],
            "reuse_factor": int(design["reuse_factor"]),
            "strategy": design["strategy"],
        },
    }
    row = estimator.predict([model], hls_configs=[hls_config], hls4ml_versions=[design["hls4ml"]],
                            vivado_versions=[design["vivado"]]).iloc[0]
    return row


def main(check_only=False):
    records = load_records(JSON_PATH)
    designs = designs_table(records)

    estimator = MultiModelWrapper()
    estimator.load_default_models()
    wrappers = list(estimator._models.values())

    os.makedirs("results", exist_ok=True)
    if not check_only:
        alone = predictions_table(designs, predict_from_records(wrappers, records, one_at_a_time=True))
        alone.to_csv("results/predictions_rule4ml_0.2.0.csv", index=False)
        print(f"rule4ml {rule4ml.__version__}: predicted {len(alone)} designs, one per call")
        together = predictions_table(designs, predict_from_records(wrappers, records, one_at_a_time=False))
        together.to_csv("results/predictions_rule4ml_0.2.0_all_in_one_call.csv", index=False)
        print("also predicted all designs in a single call, to measure the GraphNorm effect")

    rng = np.random.default_rng(0)
    chain_models = [k for k, r in enumerate(records) if not has_skip_connections(r)]
    check_rows = []
    for k in sorted(rng.choice(chain_models, size=N_CHECK, replace=False)):
        row = predict_like_snacpack(estimator, records[k], designs.iloc[k])
        check_rows.append({"uuid": designs["uuid"].iloc[k], **row.to_dict()})
    check = pd.DataFrame(check_rows)
    check.to_csv("results/check_snacpack_path_0.2.0.csv", index=False)
    print(f"re-predicted {len(check_rows)} designs through SNAC-Pack's call path")

    saved = pd.read_csv("results/predictions_rule4ml_0.2.0.csv")
    worst = largest_difference(saved, check)
    print(f"largest difference from SNAC-Pack's call path: {worst:.4f}")
    if worst > 0.011:  # rule4ml rounds its table to 2 digits
        raise RuntimeError("predictions do not match what SNAC-Pack would get for the same designs")


def largest_difference(predictions, check):
    """Largest gap between our predictions and SNAC-Pack's call path, after rule4ml's 2-digit rounding."""
    ours = predictions.set_index("uuid").loc[check["uuid"]]
    pairs = [("lut", "LUT"), ("ff", "FF"), ("dsp", "DSP"), ("bram", "BRAM"),
             ("cycles_mean", "CYCLES"), ("interval_mean", "INTERVAL")]
    return max(float(np.max(np.abs(ours[a].round(2).to_numpy() - check[b].to_numpy()))) for a, b in pairs)


if __name__ == "__main__":
    import sys

    main(check_only="--check-only" in sys.argv)
