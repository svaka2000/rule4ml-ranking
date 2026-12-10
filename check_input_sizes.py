"""How big are the inputs in wa-hls4ml's dense training families, compared with the exemplar models?

rule4ml's newer predictors are trained on wa-hls4ml's synthetic networks (rule4ml
0.2.0's README says so). This reads the test split of each dense family (the same
generators as the training split; the training files are much bigger) and the
exemplar set, and records each network's first-layer input size.

Run with this project's environment:  uv run python check_input_sizes.py
Writes results/input_sizes.csv
"""

import json
import os

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from exemplar import REPO, REVISION, download_exemplar, load_records

DENSE_FAMILIES = ("2_20", "2layer", "3layer", "latency", "resource")


def first_input_size(layers):
    shape = layers[0].get("input_shape") or []
    shape = shape[0] if shape and isinstance(shape[0], list) else shape
    dims = [d for d in shape[1:] if d is not None]
    return int(np.prod(dims)) if dims else None


def main():
    rows = []
    for family in DENSE_FAMILIES:
        path = hf_hub_download(REPO, f"test/test_{family}_merged.json", repo_type="dataset", revision=REVISION)
        with open(path) as f:
            sizes = [first_input_size(r["model_config"]) for r in json.load(f) if r.get("model_config")]
        sizes = np.array([s for s in sizes if s is not None])
        rows.append({"source": f"wa-hls4ml test/{family}", "networks": len(sizes), "smallest input": int(sizes.min()),
                     "% with input below 16": 100 * float(np.mean(sizes < 16))})
    for model, group in pd.DataFrame(
        [{"model": r["meta_data"]["model_name"].split("_")[0], "input": first_input_size(r["model_config"])}
         for r in load_records(download_exemplar())]
    ).groupby("model"):
        rows.append({"source": f"exemplar {model}", "networks": len(group), "smallest input": int(group["input"].min()),
                     "% with input below 16": 100 * float(np.mean(group["input"] < 16))})
    os.makedirs("results", exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv("results/input_sizes.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
