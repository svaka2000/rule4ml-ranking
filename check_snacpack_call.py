"""Call rule4ml 0.2.0 exactly the way nac-opt's search does, and save every row it returns.

nac-opt (utils/tf_global_search.py, calculate_hardware_metrics) calls
    MultiModelWrapper().load_default_models()
    estimator.predict([model], hls_configs=[self.hls_config])
with the default hls_config {"model": {"precision": "ap_fixed<8,3>",
"reuse_factor": 1, "strategy": "Latency"}, "board": "zcu102"} and no tool
versions, then keeps pred_df.iloc[0]. With no versions given, rule4ml predicts
every hls4ml x Vivado version it was trained on, so nac-opt keeps whichever
version combination comes first.

The test model is a small jet tagger (16 -> 64 -> 32 -> 5).
Run with a rule4ml 0.2.0 environment (see predict_v020.py):
    /path/to/nac-opt-env/bin/python check_snacpack_call.py
Writes results/snacpack_call_rows_0.2.0.csv.
"""

import os

import tensorflow as tf
from rule4ml.models.wrappers import MultiModelWrapper

NAC_OPT_DEFAULT_HLS_CONFIG = {
    "model": {"precision": "ap_fixed<8,3>", "reuse_factor": 1, "strategy": "Latency"},
    "board": "zcu102",
}


def jet_tagger():
    inputs = tf.keras.Input(shape=(16,))
    x = tf.keras.layers.Dense(64)(inputs)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Dense(32)(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Dense(5)(x)
    outputs = tf.keras.layers.Activation("softmax")(x)
    return tf.keras.Model(inputs, outputs)


def main():
    estimator = MultiModelWrapper()
    estimator.load_default_models()
    rows = estimator.predict([jet_tagger()], hls_configs=[NAC_OPT_DEFAULT_HLS_CONFIG])
    os.makedirs("results", exist_ok=True)
    rows.to_csv("results/snacpack_call_rows_0.2.0.csv", index=False)
    first = rows.iloc[0]
    print(f"{len(rows)} rows; nac-opt keeps row 0: hls4ml {first['HLS4ML Version']}, Vivado {first['Vivado Version']}")
    print(f"CYCLES across rows: {rows['CYCLES'].min():.1f} to {rows['CYCLES'].max():.1f} (row 0: {first['CYCLES']:.1f})")


if __name__ == "__main__":
    main()
