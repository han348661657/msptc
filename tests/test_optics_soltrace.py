import pandas as pd
import pytest

from msptc.optics.soltrace import SolTraceAdapter, _count_intercept

def make():
    return SolTraceAdapter({"aperture_m": 5.77, "focal_m": 1.71, "sca_length_m": 150.0},
                           {"d_abs_out_m": 0.070})

def test_build_deck_contains_geometry():
    deck = make().build_deck()
    assert "5.77" in deck and "1.71" in deck
    assert "parabolic" in deck.lower() or "trough" in deck.lower()

def test_efficiency_not_implemented_until_soltrace():
    with pytest.raises(NotImplementedError, match="geometric intercept"):
        make().efficiency(0.0)


def test_count_intercept_uses_ray_rows_and_checks_closure():
    rays = pd.DataFrame({
        "stage": [1] * 10 + [2] * 8 + [2] * 2 + [3] * 2,
        "element": [1] * 10 + [-1] * 8 + [0] * 2 + [-1] * 2,
        "ray": range(22),
    })
    gamma, mirror, absorber, spill, closure = _count_intercept(rays)
    assert gamma == pytest.approx(0.8)
    assert (mirror, absorber, spill) == (10, 8, 2)
    assert closure == pytest.approx(0.0)


def test_runtime_must_be_configured_before_build():
    adapter = make()
    with pytest.raises(RuntimeError, match="SOLTRACE_API_DIR"):
        adapter.build_intercept_model({
            "sigma_sun_mrad": 2.8,
            "sigma_slope_grav_mrad": 2.5,
            "sigma_spec_mrad": 1.0,
            "sigma_track_mrad": 1.0,
        })
