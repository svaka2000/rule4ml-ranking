"""Read the wa-hls4ml exemplar set into one table of designs.

The exemplar set is 887 synthesis runs of seven hand-built science models
(Jet, Anomaly, Particle, ...). Each model was synthesized under many hls4ml
settings: two boards, three bit widths, three reuse factors, two strategies,
two clock periods and two Vivado versions. Rule4ml's tutorial says these
models were kept out of its predictors' training data.
"""

import json
import re

import numpy as np
import pandas as pd

REPO = "fastmachinelearning/wa-hls4ml"
FILE = "exemplar/exemplar_models.json"
# Same dataset revision that rule4ml's tutorial notebook 02 pins.
REVISION = "bb0e7d5533c79b218faf59afa2798559cb84838e"

# Board sizes, copied from rule4ml 0.2.0 (rule4ml/parsers/supported_boards.json).
# SNAC-Pack turns rule4ml's counts into percentages with these numbers.
BOARDS = {
    "pynq-z2": {"part": "xc7z020clg400-1", "max_bram": 280, "max_dsp": 220, "max_ff": 106400, "max_lut": 53200},
    "zcu102": {"part": "xczu9eg-ffvb1156-2-e", "max_bram": 1824, "max_dsp": 2520, "max_ff": 548160, "max_lut": 274080},
    "alveo-u200": {"part": "xcu200-fsgd2104-2-e", "max_bram": 4320, "max_dsp": 6840, "max_ff": 2364480, "max_lut": 1182240},
    "alveo-u250": {"part": "xcu250-figd2104-2L-e", "max_bram": 5376, "max_dsp": 12288, "max_ff": 3456000, "max_lut": 1728000},
}
_PART_TO_BOARD = {spec["part"]: name for name, spec in BOARDS.items()}


def download_exemplar():
    """Path to the exemplar JSON, downloaded once and cached by huggingface_hub."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION)


def load_records(path):
    with open(path) as f:
        return json.load(f)


def board_from_part(part):
    return _PART_TO_BOARD[part]


def _bits(precision):
    return int(re.search(r"<\s*(\d+)", precision).group(1))


def designs_table(records):
    """One row per synthesis run: which model, which settings, and what synthesis reported."""
    rows = []
    for r in records:
        model_settings = r["hls_config"]["Model"]
        resources = r["resource_report"]
        latency = r["latency_report"]
        board = board_from_part(r["target_part"])
        precision = model_settings["Precision"]
        cycles_min = float(latency["cycles_min"])
        cycles_max = float(latency["cycles_max"])
        row = {
            "uuid": r["meta_data"]["uuid"],
            "name": r["meta_data"]["model_name"],
            "model": r["meta_data"]["model_name"].split("_")[0],
            "board": board,
            "precision": precision,
            "bits": _bits(precision),
            "reuse_factor": int(model_settings["ReuseFactor"]),
            "strategy": model_settings["Strategy"],
            "clock_ns": float(latency["target_clock"]),
            "vivado": r["vivado_version"],
            "hls4ml": r["hls4ml_version"],
            "lut": float(resources["lut"]),
            "ff": float(resources["ff"]),
            "dsp": float(resources["dsp"]),
            "bram": float(resources["bram"]),
            "cycles_min": cycles_min,
            "cycles_max": cycles_max,
            # rule4ml 0.2.0 trains its CYCLES predictor on the average of the two
            "cycles_mean": (cycles_min + cycles_max) / 2.0,
        }
        row["setting"] = "|".join(
            str(row[k]) for k in ("board", "precision", "reuse_factor", "strategy", "clock_ns", "vivado", "hls4ml")
        )
        rows.append(row)
    return pd.DataFrame(rows)


def avg_resource_pct(lut, ff, bram, dsp, board, round_digits=None):
    """SNAC-Pack's resource score: the mean of LUT, FF, BRAM and DSP as percentages of the board.

    SNAC-Pack reads rule4ml's "LUT (%)"-style columns, which rule4ml rounds to
    2 digits. Pass round_digits=2 to score predictions exactly the way the
    search sees them.
    """
    board = np.asarray(board)
    total = {k: np.array([BOARDS[b][f"max_{k}"] for b in board], dtype=float) for k in ("lut", "ff", "bram", "dsp")}
    pcts = [
        100.0 * np.asarray(lut, dtype=float) / total["lut"],
        100.0 * np.asarray(ff, dtype=float) / total["ff"],
        100.0 * np.asarray(bram, dtype=float) / total["bram"],
        100.0 * np.asarray(dsp, dtype=float) / total["dsp"],
    ]
    if round_digits is not None:
        pcts = [np.round(p, round_digits) for p in pcts]
    return np.mean(pcts, axis=0)
