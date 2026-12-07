"""Regression tests for Paper A v2 component-built 350 MW pricing and root solver."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.reprice_paper_a_350mw import (
    CFG_350_PATH,
    PHYS_CORE_DIR,
    R2_CFG_PATH,
    find_parity_roots,
    hx_unit_cost_cP,
    load_json,
    load_physical_libraries,
    price_dataframe_v2,
    validate_v2_config,
    verify_live_p3_core_350mw,
    verify_old_100mw_reproduction,
)


def _sample_salt_drain_row() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "fluid": "solar_salt",
            "strategy": "drain_refill",
            "hours": 6,
            "SM": 2.5,
            "aux_frac": 0.10,
            "rated_electric_MW": 0.340326,
            "rated_thermal_MW": 0.859125,
            "storage_kWhth": 5154.75,
            "net_MWh": 1000.0,
            "export_MWh": 1050.0,
            "purchase_CNY": 40000.0,
        }
    ])


def _sample_oil_rows() -> pd.DataFrame:
    base = {
        "fluid": "therminol_vp1",
        "strategy": "steady",
        "SM": 2.5,
        "aux_frac": 0.10,
        "rated_electric_MW": 0.298490,
        "rated_thermal_MW": 0.897993,
        "store_hot_C": 375.0,
        "store_cold_C": 305.0,
        "approach_K": 15.0,
        "net_MWh": 900.0,
        "export_MWh": 920.0,
        "purchase_CNY": 20000.0,
    }
    return pd.DataFrame([
        {**base, "hours": 0, "storage_kWhth": 0.0},
        {**base, "hours": 3, "storage_kWhth": 2693.98},
        {**base, "hours": 6, "storage_kWhth": 5387.96},
    ])


def test_every_v2_config_field_is_live_no_silent_invalidation():
    cfg = load_json(CFG_350_PATH)
    validate_v2_config(cfg)

    salt_df = _sample_salt_drain_row()
    oil_df = _sample_oil_rows()
    s0 = price_dataframe_v2(salt_df, cfg)["CAPEX_loop_CNY"].iloc[0]
    o0 = price_dataframe_v2(oil_df, cfg, ref_oil_df=oil_df)["CAPEX_loop_CNY"].iloc[1]
    l0_s = price_dataframe_v2(salt_df, cfg)["LCOE_net_CNY_MWh"].iloc[0]
    l0_o = price_dataframe_v2(oil_df, cfg, ref_oil_df=oil_df)["LCOE_net_CNY_MWh"].iloc[1]

    salt_capex_fields = [
        ("area_per_loop_m2", 3500.0),
        ("field_cost_per_m2", 1020.0),
        ("salt_raw_CNY_per_kg", 4.10),
        ("salt_melting_CNY_per_kg", 0.55),
        ("tes_salt_heel_frac", 0.12),
        ("direct_tes_non_salt_CNY_per_kWhth", 65.0),
        ("sgs_CNY_per_kW_gross", 260.0),
        ("powerblock_core_excl_sgs_CNY_per_kW_gross", 1250.0),
        ("plant_prod_bop_CNY_per_kW_gross", 1400.0),
        ("plant_indirect_other_reserve_frac", 0.10),
        ("fixed_cost_CNY", 1.0e8),
        ("drain_cold_tank_unit_CNY_per_m3", 4000.0),
        ("drain_valves_purge_CNY_per_loop", 50000.0),
        ("drain_dedicated_pump_header_CNY_per_loop", 19000.0),
    ]
    for key, val in salt_capex_fields:
        c2 = copy.deepcopy(cfg)
        c2["economics"][key] = val
        s1 = price_dataframe_v2(salt_df, c2)["CAPEX_loop_CNY"].iloc[0]
        assert abs(s1 - s0) > 1.0, f"Dead config key for salt CAPEX: {key}"

    oil_capex_fields = [
        ("salt_raw_CNY_per_kg", 4.10),
        ("tes_salt_heel_frac", 0.12),
        ("indirect_tes_non_salt_intercept_CNY_per_kWhth", 40.0),
        ("indirect_tes_non_salt_slope_CNY_per_kg", 0.90),
        ("oil_salt_hx_cP_ref_CNY_per_kWth", 250.0),
        ("oil_salt_hx_peak_load_mult", 1.065),
        ("htf_oil_inventory_addon_CNY_per_m2", 45.0),
    ]
    for key, val in oil_capex_fields:
        c2 = copy.deepcopy(cfg)
        c2["economics"][key] = val
        o1 = price_dataframe_v2(oil_df, c2, ref_oil_df=oil_df)["CAPEX_loop_CNY"].iloc[1]
        assert abs(o1 - o0) > 1.0, f"Dead config key for oil CAPEX: {key}"

    # Verify O&M changes LCOE
    c_oms = copy.deepcopy(cfg)
    c_oms["economics"]["opex_frac_salt"] = 0.018
    assert price_dataframe_v2(salt_df, c_oms)["LCOE_net_CNY_MWh"].iloc[0] > l0_s

    c_omo = copy.deepcopy(cfg)
    c_omo["economics"]["opex_frac_oil"] = 0.016
    assert price_dataframe_v2(oil_df, c_omo, ref_oil_df=oil_df)["LCOE_net_CNY_MWh"].iloc[1] > l0_o


def test_htf_reference_anchored_invariance_vs_proportional():
    cfg = load_json(CFG_350_PATH)
    oil_df = _sample_oil_rows()

    p_ref = price_dataframe_v2(oil_df, cfg, ref_oil_df=oil_df, closure_mode_override="reference_anchored")
    htf_ref = p_ref["c_htf_loop_CNY"].to_numpy()
    assert np.allclose(htf_ref, htf_ref[1]), "HTF CAPEX must remain constant across H=0,3,6 under reference_anchored mode"
    assert htf_ref[1] / p_ref["CAPEX_loop_CNY"].iloc[1] == pytest.approx(0.01, rel=1e-6)

    p_prop = price_dataframe_v2(oil_df, cfg, ref_oil_df=oil_df, closure_mode_override="proportional_per_H")
    htf_prop = p_prop["c_htf_loop_CNY"].to_numpy()
    assert htf_prop[0] < htf_prop[1] < htf_prop[2]
    assert htf_prop[1] == pytest.approx(htf_ref[1], rel=1e-9)


def test_lmtd_hx_scaling_with_approach_temperature():
    cfg = load_json(CFG_350_PATH)
    ec = cfg["economics"]
    assert hx_unit_cost_cP(15.0, ec) == pytest.approx(220.0, rel=1e-9)
    assert hx_unit_cost_cP(7.0, ec) == pytest.approx(220.0 * ((15.0 / 7.0) ** 0.75), rel=1e-9)

    df_7k = _sample_oil_rows().copy()
    df_7k["approach_K"] = 7.0
    p_7k = price_dataframe_v2(df_7k, cfg, ref_oil_df=_sample_oil_rows())
    assert p_7k["c_p_hx_CNY_kWth"].iloc[1] > 380.0


def test_hardened_parity_root_solver_edge_cases():
    # 1. Exact endpoint zero on left boundary
    r_left = find_parity_roots(np.array([200.0, 210.0, 220.0]), np.array([0.0, 5.0, 10.0]))
    assert r_left["status"] == "ROOT_FOUND"
    assert r_left["roots"] == [pytest.approx(200.0)]

    # 2. Exact endpoint zero on right boundary (previously missed bug!)
    r_right = find_parity_roots(np.array([200.0, 210.0, 220.0]), np.array([-10.0, -5.0, 0.0]))
    assert r_right["status"] == "ROOT_FOUND"
    assert r_right["roots"] == [pytest.approx(220.0)]

    # 3. Multiple roots
    r_multi = find_parity_roots(np.array([100.0, 150.0, 200.0, 250.0]), np.array([-5.0, 5.0, -5.0, -10.0]))
    assert r_multi["status"] == "MULTI_ROOT_FOUND"
    assert len(r_multi["roots"]) == 2
    assert r_multi["roots"][0] == pytest.approx(125.0)
    assert r_multi["roots"][1] == pytest.approx(175.0)

    # 4. Empty / all-inf guard
    r_inf = find_parity_roots(np.array([200.0, 220.0]), np.array([np.inf, np.inf]))
    assert r_inf["status"] == "NO_VALID_DATA"

    # 5. Single control point guard (recirc)
    r_single = find_parity_roots(np.array([238.0]), np.array([36.9]))
    assert r_single["status"] == "SINGLE_POINT_238C_OIL_CHEAPER"


def test_old_100mw_r2_reproduction_gate():
    if not (PHYS_CORE_DIR / "t1_five_policies_parity.csv").exists():
        pytest.skip("Physical archive not present")
    libs, _ = load_physical_libraries()
    cfg_r2 = load_json(R2_CFG_PATH)
    res = verify_old_100mw_reproduction(libs, cfg_r2)
    assert res["status"] == "PASSED"
    assert res["max_LCOE_err_CNY_MWh"] < 0.05


def test_live_p3_core_matches_350mw_v2():
    if not (PHYS_CORE_DIR / "t1_five_policies_parity.csv").exists():
        pytest.skip("Physical archive not present")
    libs, _ = load_physical_libraries()
    cfg_350 = load_json(CFG_350_PATH)
    res = verify_live_p3_core_350mw(libs, cfg_350)
    assert res["status"] == "PASSED"
    assert res["max_LCOE_err_CNY_MWh"] < 0.05


def test_86m_aperture_sensitivity_json_and_physics():
    json_path = Path("results/paper_a_energies_r1/p3_plant/aperture_86m_sensitivity.json")
    assert json_path.exists(), f"Missing {json_path}"
    data = load_json(json_path)

    ms = data["msptc_cases"]
    ref = ms["ref_577_70"]
    assert ref["salt_6h_lcoe_net"] == pytest.approx(552.86, abs=0.15)
    assert ref["oil_matched"]["best_lcoe_net"] == pytest.approx(538.46, abs=0.15)
    assert ref["parity"]["symmetric"]["net"]["Tmin_C"] == pytest.approx(225.80, abs=0.15)
    assert ref["parity"]["symmetric"]["exp"]["Tmin_C"] == pytest.approx(225.17, abs=0.15)

    ap80 = ms["ap86_80_matched_opt"]
    ap80_hdr = ms["ap86_80_matched_opt_const_hdr"]
    ap90 = ms["ap86_90_matched_opt"]
    ap80_c = ms["ap86_80_comm_opt"]
    ap90_c = ms["ap86_90_comm_opt"]

    assert ap80["salt_6h_fp_kWh_m2"] < ap90["salt_6h_fp_kWh_m2"] < ref["salt_6h_fp_kWh_m2"]
    assert ap80_hdr["salt_6h_fp_kWh_m2"] < ref["salt_6h_fp_kWh_m2"]
    assert ap80_c["salt_6h_fp_kWh_m2"] < ap90_c["salt_6h_fp_kWh_m2"] < ref["salt_6h_fp_kWh_m2"]

    for cname in ("ap86_80_matched_opt", "ap86_80_matched_opt_const_hdr", "ap86_90_matched_opt", "ap86_80_comm_opt", "ap86_90_comm_opt"):
        c = ms[cname]
        for pair in ("symmetric", "asymmetric_vs_577_oil"):
            for metric in ("net", "exp"):
                assert c["parity"][pair][metric]["status"] == "SALT_ALWAYS_CHEAPER"
                assert c["parity"][pair][metric]["salt_6h_238_pct_vs_oil"] < 0.0

    ps = data["pysam_350mw"]
    assert not ps.get("skipped", False)
    p577 = ps["pysam_577_70_4sca_matched"]
    p80 = ps["pysam_860_80_4sca_matched"]
    p80_6 = ps["pysam_860_80_6sca_matched"]
    p90 = ps["pysam_860_90_4sca_matched"]
    assert p80["field_fp_kWh_m2"] < p90["field_fp_kWh_m2"] < p577["field_fp_kWh_m2"]
    assert p80_6["field_fp_kWh_m2"] < p577["field_fp_kWh_m2"]
    assert ps["pysam_860_80_4sca_comm"]["field_fp_kWh_m2"] < ps["pysam_860_90_4sca_comm"]["field_fp_kWh_m2"] < p577["field_fp_kWh_m2"]

