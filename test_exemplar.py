import numpy as np
import pytest

from exemplar import BOARDS, avg_resource_pct, board_from_part, designs_table


def record(uuid, name, part, precision, rf, strategy, clock, vivado, lut, ff, dsp, bram, cmin, cmax):
    return {
        "meta_data": {"uuid": uuid, "model_name": name},
        "model_config": [],
        "hls_config": {"Model": {"Precision": precision, "ReuseFactor": rf, "Strategy": strategy}},
        "resource_report": {"bram": str(bram), "dsp": str(dsp), "ff": str(ff), "lut": str(lut), "uram": "0"},
        "latency_report": {"cycles_min": str(cmin), "cycles_max": str(cmax), "target_clock": clock},
        "target_part": part,
        "vivado_version": vivado,
        "hls4ml_version": "0.8.1",
    }


RECORDS = [
    record("u1", "Jet_8b_1rf_L", "xcu250-figd2104-2L-e", "fixed<8, 3>", 1, "Latency", "5.0", "2020.1",
           lut=1728, ff=3456, dsp=12, bram=0, cmin=10, cmax=14),
    record("u2", "Quarks_2b_128rf_R", "xcu200-fsgd2104-2-e", "fixed<2, 1>", 128, "Resource", "10.0", "2019.1",
           lut=100, ff=200, dsp=0, bram=2, cmin=7, cmax=7),
]


def test_board_from_part_uses_rule4ml_board_names():
    assert board_from_part("xcu200-fsgd2104-2-e") == "alveo-u200"
    assert board_from_part("xcu250-figd2104-2L-e") == "alveo-u250"
    assert board_from_part("xczu9eg-ffvb1156-2-e") == "zcu102"


def test_board_from_unknown_part_fails_loudly():
    with pytest.raises(KeyError):
        board_from_part("not-a-real-part")


def test_designs_table_reads_the_model_name_and_settings():
    table = designs_table(RECORDS)
    first = table.iloc[0]
    assert first["uuid"] == "u1"
    assert first["model"] == "Jet"
    assert first["board"] == "alveo-u250"
    assert first["bits"] == 8
    assert first["reuse_factor"] == 1
    assert first["strategy"] == "Latency"
    assert first["clock_ns"] == 5.0
    assert first["vivado"] == "2020.1"


def test_designs_table_reads_synthesis_results_as_numbers():
    table = designs_table(RECORDS)
    first = table.iloc[0]
    assert first["lut"] == 1728.0
    assert first["dsp"] == 12.0
    assert first["cycles_min"] == 10.0
    assert first["cycles_max"] == 14.0
    assert first["cycles_mean"] == 12.0


def test_designs_with_the_same_settings_share_a_setting_key():
    same = designs_table([RECORDS[0], {**RECORDS[0], "meta_data": {"uuid": "u3", "model_name": "Anomaly_8b_1rf_L"}}])
    assert same["setting"].iloc[0] == same["setting"].iloc[1]
    different = designs_table(RECORDS)
    assert different["setting"].iloc[0] != different["setting"].iloc[1]


def test_avg_resource_pct_is_the_mean_of_four_board_percentages():
    # 1% of each resource on the U250 -> average 1%
    u250 = BOARDS["alveo-u250"]
    pct = avg_resource_pct(
        lut=np.array([u250["max_lut"] / 100]),
        ff=np.array([u250["max_ff"] / 100]),
        bram=np.array([u250["max_bram"] / 100]),
        dsp=np.array([u250["max_dsp"] / 100]),
        board=np.array(["alveo-u250"]),
    )
    assert pct[0] == pytest.approx(1.0)


def test_avg_resource_pct_can_round_each_percentage_first_like_snac_pack_sees_them():
    # 1459.52 LUTs on the U200 is 0.12345...% -> 0.12 after rounding to 2 digits
    kwargs = dict(
        lut=np.array([1459.52]),
        ff=np.array([0.0]),
        bram=np.array([0.0]),
        dsp=np.array([0.0]),
        board=np.array(["alveo-u200"]),
    )
    assert avg_resource_pct(**kwargs)[0] == pytest.approx(0.1234544 / 4, rel=1e-4)
    assert avg_resource_pct(**kwargs, round_digits=2)[0] == pytest.approx(0.12 / 4)


def test_avg_resource_pct_uses_each_designs_own_board():
    pct = avg_resource_pct(
        lut=np.array([1182.24, 1728.0]),
        ff=np.array([0.0, 0.0]),
        bram=np.array([0.0, 0.0]),
        dsp=np.array([0.0, 0.0]),
        board=np.array(["alveo-u200", "alveo-u250"]),
    )
    # 0.1% of the LUTs on each board, averaged with three zeros
    assert pct == pytest.approx([0.025, 0.025])
