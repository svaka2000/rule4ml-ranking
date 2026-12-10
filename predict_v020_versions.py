"""Does the hls4ml version rule4ml 0.2.0 is told change which design it ranks higher?

nac-opt calls rule4ml 0.2.0 without tool versions and keeps the first row it
returns, which is hls4ml 0.8.1 with Vivado 2019.1 (see check_snacpack_call.py),
while nac-opt installs hls4ml 1.1.0. This script predicts every exemplar design
twice, telling rule4ml hls4ml 0.8.1 and then hls4ml 1.1.0 (Vivado 2019.1 both
times, so only the hls4ml version changes), one design per call like SNAC-Pack.
The analysis notebook then counts how often the predicted order of a pair flips.

There is no synthesis truth for hls4ml 1.1.0 here (the exemplar runs used 0.8.1),
so this measures how sensitive the ranking is to the version, not which is right.

Run with a rule4ml 0.2.0 environment (see predict_v020.py):
    /path/to/nac-opt-env/bin/python predict_v020_versions.py
Writes results/predictions_rule4ml_0.2.0_hls4ml-<version>_vivado-2019.1.csv
"""

import os

from rule4ml.models.wrappers import MultiModelWrapper

from exemplar import designs_table, load_records
from predict_v020 import JSON_PATH, predict_from_records, predictions_table

VIVADO = "2019.1"
HLS4ML_VERSIONS = ("0.8.1", "1.1.0")


def with_versions(records, hls4ml_version, vivado_version):
    out = []
    for r in records:
        r = dict(r)
        r["hls4ml_version"] = hls4ml_version
        r["vivado_version"] = vivado_version
        out.append(r)
    return out


def main():
    records = load_records(JSON_PATH)
    designs = designs_table(records)
    estimator = MultiModelWrapper()
    estimator.load_default_models()
    wrappers = list(estimator._models.values())
    os.makedirs("results", exist_ok=True)
    for hls4ml_version in HLS4ML_VERSIONS:
        forced = with_versions(records, hls4ml_version, VIVADO)
        table = predictions_table(designs, predict_from_records(wrappers, forced, one_at_a_time=True))
        path = f"results/predictions_rule4ml_0.2.0_hls4ml-{hls4ml_version}_vivado-{VIVADO}.csv"
        table.to_csv(path, index=False)
        print(f"hls4ml {hls4ml_version}, Vivado {VIVADO}: predicted {len(table)} designs -> {path}")


if __name__ == "__main__":
    main()
