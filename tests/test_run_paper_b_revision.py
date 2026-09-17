import json

from msptc.io import load_config
from scripts.run_paper_b_revision import (
    _apertures,
    _joint_table,
    _rim_table,
    _static_table,
)


def _inputs():
    with open("config/paper_b_r1.json", encoding="utf-8") as stream:
        r1 = json.load(stream)
    return load_config(r1["base_config"]), r1


def test_analysis_matrix_sizes_and_required_apertures():
    base, r1 = _inputs()
    apertures = _apertures(r1["analysis"]["aperture_grid"])
    assert {5.77, 7.5, 8.6}.issubset(set(apertures))
    assert len(_static_table(base, r1)) == len(apertures) * 3
    assert len(_joint_table(base, r1)) == 243


def test_all_error_combination_scenarios_are_reported():
    base, r1 = _inputs()
    joint = _joint_table(base, r1)
    for scenario in ("quadrature", "linear_correlated", "systematic_bias"):
        assert f"gamma_sea_{scenario}" in joint
        assert f"gamma_golmud_{scenario}" in joint
        assert f"delta_gamma_{scenario}" in joint
        assert (joint[f"delta_gamma_{scenario}"] >= 0).all()


def test_rim_angle_table_uses_recomputed_focal_lengths():
    base, r1 = _inputs()
    rim = _rim_table(base, r1)
    assert list(rim["rim_angle_deg"]) == [75, 80, 85]
    assert rim["focal_m"].is_monotonic_decreasing
    assert rim["gamma_static"].is_monotonic_increasing
