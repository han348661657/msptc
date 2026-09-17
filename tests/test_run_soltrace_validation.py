import json

from scripts.run_soltrace_validation import _case_inputs
from msptc.io import load_config


def _r1_config():
    with open("config/paper_b_r1.json", "r", encoding="utf-8") as stream:
        return json.load(stream)


def test_r1_validation_matrix_has_twelve_cases_and_fixed_seeds():
    cfg = _r1_config()
    assert len(cfg["validation_cases"]) == 12
    assert cfg["soltrace"]["seeds"] == [26091, 26092, 26093, 26094, 26095]
    assert all(1 <= seed <= 65535 for seed in cfg["soltrace"]["seeds"])


def test_static_and_wind_cases_map_to_expected_slope_inputs():
    r1 = _r1_config()
    base = load_config(r1["base_config"])
    static = _case_inputs(r1["validation_cases"][0], base, r1)
    wind = _case_inputs(
        next(case for case in r1["validation_cases"]
             if case["id"] == "wind_860_80_sea"),
        base,
        r1,
    )
    assert static["slope_wind_mrad"] == 0.0
    assert wind["slope_wind_mrad"] > 0.0
    assert wind["slope_total_mrad"] > static["slope_total_mrad"]


def test_rim_case_recomputes_focal_length():
    r1 = _r1_config()
    base = load_config(r1["base_config"])
    rim75 = _case_inputs(
        next(case for case in r1["validation_cases"]
             if case["id"] == "rim_860_80_75"),
        base,
        r1,
    )
    rim85 = _case_inputs(
        next(case for case in r1["validation_cases"]
             if case["id"] == "rim_860_80_85"),
        base,
        r1,
    )
    assert rim75["focal_m"] > rim85["focal_m"]
