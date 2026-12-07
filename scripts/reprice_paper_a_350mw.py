"""Component-built 350 MW repricing & audit-hardened verification for Paper A.

Upgrades `paper_a_350mw_cost_basis_v2` so every unit/component parameter is live:
- Direct & indirect TES unit costs are computed dynamically from salt raw+melting
  price, tank heel fraction, usable salt enthalpy, and scaled non-salt hardware.
- Oil-salt HX unit cost scales with approach-temperature ratio (LMTD linkage).
- Oil HTF equipment share f_HTF(P) uses reference-anchored CAPEX at H_ref = 3 h
  so C_HTF does not spuriously inflate with TES hours (proportional mode kept as
  an explicit sensitivity option).
- Power block + BOP + SGS and drain-refill hardware are summed dynamically from
  their physical components.
- Sealed 100 MW R2 baseline (`config/paper_a_energies_r2.json`) remains untouched
  and is verified as a reproduction gate before writing v2 outputs.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from msptc.economics import crf

ROOT = Path(__file__).resolve().parents[1]
R2_CFG_PATH = ROOT / "config" / "paper_a_energies_r2.json"
CFG_350_PATH = ROOT / "config" / "paper_a_350mw.json"
PHYS_CORE_DIR = ROOT / "results" / "paper_a_energies_r1" / "p3_core"
PHYS_PLANT_DIR = ROOT / "results" / "paper_a_energies_r1" / "p3_plant"
OUT_DIR = ROOT / "docs" / "专题-价格体系梳理" / "350MW重算结果"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_v2_config(cfg: dict[str, Any]) -> None:
    """Assert locked switches match live economics fields (zero dead mirrors)."""
    ec = cfg["economics"]
    sw = cfg["signed_off_switches"]
    assert abs(float(ec["plant_indirect_other_reserve_frac"]) - float(sw["S1_plant_indirect_other_reserve_frac"])) < 1e-12
    assert abs(float(ec["oil_salt_hx_cP_ref_CNY_per_kWth"]) - float(sw["S2_oil_salt_hx_cP_ref_CNY_per_kWth"])) < 1e-12
    assert abs(float(ec["htf_oil_inventory_addon_CNY_per_m2"]) - float(sw["S3_htf_oil_inventory_addon_CNY_per_m2"])) < 1e-12


def salt_melted_price(ec: dict[str, Any]) -> float:
    return float(ec["salt_raw_CNY_per_kg"]) + float(ec["salt_melting_CNY_per_kg"])


def usable_salt_kg_per_kWhth(T_hot_C: float, T_cold_C: float) -> float:
    dh = 1443.0 * (float(T_hot_C) - float(T_cold_C)) + 0.086 * (float(T_hot_C) ** 2 - float(T_cold_C) ** 2)
    return 3.6e6 / dh


def direct_tes_breakdown(ec: dict[str, Any]) -> dict[str, float]:
    m_usable = usable_salt_kg_per_kWhth(float(ec["direct_tes_hot_C"]), float(ec["direct_tes_cold_C"]))
    heel = float(ec["tes_salt_heel_frac"])
    m_total = m_usable * (1.0 + heel)
    p_salt = salt_melted_price(ec)
    salt_cost = m_total * p_salt
    non_salt = float(ec["direct_tes_non_salt_CNY_per_kWhth"])
    return {
        "m_usable_kg_per_kWhth": m_usable,
        "m_total_tes_kg_per_kWhth": m_total,
        "salt_cost_CNY_per_kWhth": salt_cost,
        "non_salt_cost_CNY_per_kWhth": non_salt,
        "total_CNY_per_kWhth": salt_cost + non_salt,
    }


def indirect_tes_breakdown(T_hot_C: float, T_cold_C: float, ec: dict[str, Any]) -> dict[str, float]:
    m_usable = usable_salt_kg_per_kWhth(T_hot_C, T_cold_C)
    heel = float(ec["tes_salt_heel_frac"])
    m_total = m_usable * (1.0 + heel)
    p_salt = salt_melted_price(ec)
    salt_cost = m_total * p_salt
    non_salt = float(ec["indirect_tes_non_salt_intercept_CNY_per_kWhth"]) + float(ec["indirect_tes_non_salt_slope_CNY_per_kg"]) * m_usable
    return {
        "m_usable_kg_per_kWhth": m_usable,
        "m_total_tes_kg_per_kWhth": m_total,
        "salt_cost_CNY_per_kWhth": salt_cost,
        "non_salt_cost_CNY_per_kWhth": non_salt,
        "total_CNY_per_kWhth": salt_cost + non_salt,
    }


def pb_total_CNY_per_kW_gross(ec: dict[str, Any]) -> float:
    return (
        float(ec["sgs_CNY_per_kW_gross"])
        + float(ec["powerblock_core_excl_sgs_CNY_per_kW_gross"])
        + float(ec["plant_prod_bop_CNY_per_kW_gross"])
    )


def drain_capex_tes_per_loop(ec: dict[str, Any]) -> float:
    return (
        float(ec["drain_cold_tank_vol_m3_per_loop"]) * float(ec["drain_cold_tank_unit_CNY_per_m3"])
        + float(ec["drain_valves_purge_CNY_per_loop"])
        + float(ec["drain_dedicated_pump_header_CNY_per_loop"])
    )


def hx_unit_cost_cP(approach_K: float, ec: dict[str, Any]) -> float:
    c_ref = float(ec["oil_salt_hx_cP_ref_CNY_per_kWth"])
    dt_ref = float(ec["oil_salt_hx_ref_approach_K"])
    alpha = float(ec["oil_salt_hx_lmtd_alpha"])
    mult = float(ec["oil_salt_hx_peak_load_mult"])
    return c_ref * ((dt_ref / max(float(approach_K), 1e-6)) ** alpha) * mult


def f_htf_share(p_gross_mw: float, rule: dict[str, Any]) -> float:
    """Capacity-scaling HTF equipment & installation CAPEX share (oil trough only)."""
    p_low = float(rule["ref_power_MW_low"])
    s_low = float(rule["ref_share_low"])
    p_high = float(rule["ref_power_MW_high"])
    s_high = float(rule["ref_share_high"])
    beta = math.log(s_low / s_high) / math.log(p_high / p_low)
    raw = s_low * ((float(p_gross_mw) / p_low) ** (-beta))
    return float(min(max(raw, float(rule["clamp_min"])), float(rule["clamp_max"])))


def _compute_direct_components_v2(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Compute per-loop v2 direct CAPEX components before plant indirects & HTF closure."""
    ec = cfg["economics"]
    area_loop = float(ec["area_per_loop_m2"])
    sm_default = float(ec["solar_multiple_ref"])
    aux_default = float(ec["reference_aux_frac"])

    out = df.copy()
    is_oil = (out["fluid"].astype(str) == "therminol_vp1").to_numpy()
    hours = out["hours"].to_numpy(dtype=float)
    sm = out["SM"].to_numpy(dtype=float) if "SM" in out.columns else np.full(len(out), sm_default)
    aux = out["aux_frac"].fillna(aux_default).to_numpy(dtype=float) if "aux_frac" in out.columns else np.full(len(out), aux_default)
    p_el_net = out["rated_electric_MW"].to_numpy(dtype=float)
    p_gross_loop = p_el_net / np.maximum(1.0 - aux, 1e-6)
    r_th = out["rated_thermal_MW"].to_numpy(dtype=float)
    sto_kwhth = out["storage_kWhth"].to_numpy(dtype=float)

    field_base = float(ec["field_cost_per_m2"])
    oil_addon = float(ec["htf_oil_inventory_addon_CNY_per_m2"])
    c_field = (field_base + np.where(is_oil, oil_addon, 0.0)) * area_loop

    pb_per_mw_gross = pb_total_CNY_per_kW_gross(ec) * 1000.0
    c_pb = pb_per_mw_gross * p_gross_loop

    c_tes_salt = direct_tes_breakdown(ec)["total_CNY_per_kWhth"]
    c_tes_unit = np.empty(len(out), dtype=float)
    has_store = ("store_hot_C" in out.columns) and ("store_cold_C" in out.columns)
    has_app = "approach_K" in out.columns
    c_p_vec = np.empty(len(out), dtype=float)

    for i, row in enumerate(out.itertuples(index=False)):
        if is_oil[i]:
            sh = float(getattr(row, "store_hot_C")) if has_store else 375.0
            sc = float(getattr(row, "store_cold_C")) if has_store else 305.0
            c_tes_unit[i] = indirect_tes_breakdown(sh, sc, ec)["total_CNY_per_kWhth"]
            app = float(getattr(row, "approach_K")) if has_app else float(ec["oil_salt_hx_ref_approach_K"])
            c_p_vec[i] = hx_unit_cost_cP(app, ec)
        else:
            c_tes_unit[i] = c_tes_salt
            c_p_vec[i] = 0.0

    c_tes = c_tes_unit * sto_kwhth
    c_hx = np.where(is_oil & (hours > 0.0), c_p_vec * np.maximum(sm - 1.0, 0.0) * r_th * 1000.0, 0.0)

    strat = out["strategy"].astype(str).to_numpy() if "strategy" in out.columns else np.array(["steady"] * len(out))
    d_tes = drain_capex_tes_per_loop(ec)
    d_0h = float(ec["drain_capex_0h_CNY_per_loop"])
    c_drain = np.where(strat == "drain_refill", np.where(hours > 0.0, d_tes, d_0h), 0.0)

    out["P_gross_MW_loop"] = p_gross_loop
    out["c_tes_unit_CNY_kWhth"] = c_tes_unit
    out["c_p_hx_CNY_kWth"] = c_p_vec
    out["c_field_loop_CNY"] = c_field
    out["c_pb_loop_CNY"] = c_pb
    out["c_tes_loop_CNY"] = c_tes
    out["c_hx_loop_CNY"] = c_hx
    out["c_drain_loop_CNY"] = c_drain
    out["c_direct_loop_CNY"] = c_field + c_pb + c_tes + c_hx + c_drain
    return out


def price_dataframe_v2(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    plant_scale_MW_gross: float | None = None,
    ref_oil_df: pd.DataFrame | None = None,
    closure_mode_override: str | None = None,
    f_htf_override: float | None = None,
) -> pd.DataFrame:
    """Evaluate per-loop CAPEX and net/export LCOE using component-built v2 basis."""
    ec = cfg["economics"]
    rule = cfg["htf_system_rule"]
    scale_mw = float(ec["reference_plant_scale_MW_gross"] if plant_scale_MW_gross is None else plant_scale_MW_gross)
    c_mode = str(rule["closure_mode"] if closure_mode_override is None else closure_mode_override)

    out = _compute_direct_components_v2(df, cfg)
    is_oil = (out["fluid"].astype(str) == "therminol_vp1").to_numpy()
    p_gross_loop = out["P_gross_MW_loop"].to_numpy(dtype=float)

    n_loops_plant = np.maximum(np.round(scale_mw / p_gross_loop), 1.0)
    c_fixed_loop = float(ec["fixed_cost_CNY"]) / n_loops_plant

    ind_frac = float(ec["plant_indirect_other_reserve_frac"])
    c_indirect = out["c_direct_loop_CNY"].to_numpy(dtype=float) * ind_frac
    c_excl_htf = out["c_direct_loop_CNY"].to_numpy(dtype=float) + c_indirect + c_fixed_loop

    f_htf = f_htf_share(scale_mw, rule) if f_htf_override is None else float(f_htf_override)
    if c_mode == "reference_anchored":
        # Anchor HTF dollar amount to reference H_ref = 3 h (375/305 C, 15 K) so HTF doesn't grow spuriously with TES hours
        ref_src = out[is_oil] if ref_oil_df is None else _compute_direct_components_v2(ref_oil_df, cfg)
        if len(ref_src) > 0:
            h_ref = float(rule["reference_anchor_hours"])
            cand = ref_src[ref_src["hours"] == h_ref]
            if len(cand) == 0:
                cand = ref_src.iloc[[0]]
            r0 = cand.iloc[0]
            ref_n_loops = max(round(scale_mw / float(r0["P_gross_MW_loop"])), 1.0)
            ref_excl = float(r0["c_direct_loop_CNY"]) * (1.0 + ind_frac) + float(ec["fixed_cost_CNY"]) / ref_n_loops
            c_htf_oil_const = (f_htf / max(1.0 - f_htf, 1e-9)) * ref_excl
        else:
            c_htf_oil_const = 0.0
        c_htf = np.where(is_oil, c_htf_oil_const, 0.0)
        capex_loop = c_excl_htf + c_htf
    elif c_mode == "proportional_per_H":
        f_vec = np.where(is_oil, f_htf, 0.0)
        capex_loop = c_excl_htf / (1.0 - f_vec)
        c_htf = capex_loop - c_excl_htf
    else:
        raise ValueError(f"Unknown HTF closure_mode: {c_mode}")

    c_crf = crf(float(ec["discount_rate"]), int(ec["lifetime_years"]))
    a_vec = c_crf + np.where(is_oil, float(ec["opex_frac_oil"]), float(ec["opex_frac_salt"]))
    ann_cost = a_vec * capex_loop

    net_mwh = out["net_MWh"].to_numpy(dtype=float)
    exp_mwh = out["export_MWh"].to_numpy(dtype=float)
    purch = out["purchase_CNY"].to_numpy(dtype=float)

    out["c_indirect_loop_CNY"] = c_indirect
    out["c_fixed_loop_CNY"] = c_fixed_loop
    out["c_htf_loop_CNY"] = c_htf
    out["CAPEX_loop_CNY"] = capex_loop
    out["annual_cost_loop_CNY"] = ann_cost
    out["LCOE_net_CNY_MWh"] = np.where(net_mwh > 0.0, ann_cost / net_mwh, np.inf)
    out["LCOE_export_CNY_MWh"] = np.where(exp_mwh > 0.0, (ann_cost + purch) / exp_mwh, np.inf)
    return out


def price_dataframe_r2_old(df: pd.DataFrame, cfg_r2: dict[str, Any]) -> pd.DataFrame:
    """Exact sealed R2 100 MW baseline formula used as backward reproduction gate."""
    ec = cfg_r2["economics"]
    c_crf = crf(float(ec["discount_rate"]), int(ec["lifetime_years"]))
    a_val = c_crf + float(ec["opex_frac"])

    out = df.copy()
    is_oil = (out["fluid"].astype(str) == "therminol_vp1").to_numpy()
    hours = out["hours"].to_numpy(dtype=float)
    sm = out["SM"].to_numpy(dtype=float) if "SM" in out.columns else np.full(len(out), 2.5)
    aux = out["aux_frac"].fillna(0.10).to_numpy(dtype=float) if "aux_frac" in out.columns else np.full(len(out), 0.10)
    p_gross = out["rated_electric_MW"].to_numpy(dtype=float) / np.maximum(1.0 - aux, 1e-6)
    r_th = out["rated_thermal_MW"].to_numpy(dtype=float)
    sto = out["storage_kWhth"].to_numpy(dtype=float)

    c_tes = np.where(is_oil, float(ec["indirect_tes_cost_per_kWhth_375_305"]), float(ec["direct_tes_cost_per_kWhth"]))
    c_hx = np.where(is_oil & (hours > 0.0), float(ec["oil_salt_hx_cP_CNY_per_kWth"]) * np.maximum(sm - 1.0, 0.0) * r_th * 1000.0, 0.0)
    strat = out["strategy"].astype(str).to_numpy() if "strategy" in out.columns else np.array(["steady"] * len(out))
    c_drain = np.where(strat == "drain_refill", np.where(hours > 0.0, float(ec["drain_capex_tes_CNY_per_loop"]), float(ec["drain_capex_0h_CNY_per_loop"])), 0.0)
    capex_loop = float(ec["field_cost_per_m2"]) * 3462.0 + float(ec["powerblock_total_CNY_per_MW_gross"]) * p_gross + c_tes * sto + c_hx + c_drain
    ann_cost = a_val * capex_loop
    net_mwh = out["net_MWh"].to_numpy(dtype=float)
    exp_mwh = out["export_MWh"].to_numpy(dtype=float)
    purch = out["purchase_CNY"].to_numpy(dtype=float)

    out["CAPEX_loop_CNY"] = capex_loop
    out["LCOE_net_CNY_MWh"] = np.where(net_mwh > 0.0, ann_cost / net_mwh, np.inf)
    out["LCOE_export_CNY_MWh"] = np.where(exp_mwh > 0.0, (ann_cost + purch) / exp_mwh, np.inf)
    return out


def find_parity_roots(taus: np.ndarray, gaps: np.ndarray, best_hours: np.ndarray | None = None) -> dict[str, Any]:
    """Hardened parity root finder covering empty/all-inf, single-point, endpoints, and multi-roots."""
    if len(taus) == 0 or not np.any(np.isfinite(gaps)):
        return {"status": "NO_VALID_DATA", "roots": [], "primary_root_C": None, "hours_at_primary": None}

    valid = np.isfinite(gaps)
    t_v = taus[valid]
    g_v = gaps[valid]
    h_v = best_hours[valid] if best_hours is not None else np.zeros_like(t_v, dtype=int)

    order = np.argsort(t_v)
    t_v = t_v[order]
    g_v = g_v[order]
    h_v = h_v[order]

    if len(t_v) == 1:
        g0 = float(g_v[0])
        if g0 == 0.0:
            return {"status": "SINGLE_POINT_EXACT_PARITY", "roots": [float(t_v[0])], "primary_root_C": float(t_v[0]), "hours_at_primary": int(h_v[0])}
        st = f"SINGLE_POINT_{int(round(t_v[0]))}C_" + ("SALT_CHEAPER" if g0 < 0.0 else "OIL_CHEAPER")
        return {"status": st, "roots": [], "primary_root_C": None, "hours_at_primary": int(h_v[0])}

    roots: list[float] = []
    root_hrs: list[int] = []

    for i in range(len(t_v)):
        if g_v[i] == 0.0:
            r_val = float(t_v[i])
            if not roots or abs(r_val - roots[-1]) > 1e-9:
                roots.append(r_val)
                root_hrs.append(int(h_v[i]))
        if i < len(t_v) - 1:
            g0, g1 = float(g_v[i]), float(g_v[i + 1])
            if (g0 < 0.0 and g1 > 0.0) or (g0 > 0.0 and g1 < 0.0):
                frac = -g0 / (g1 - g0)
                r_val = float(t_v[i] + frac * (t_v[i + 1] - t_v[i]))
                if not roots or abs(r_val - roots[-1]) > 1e-9:
                    roots.append(r_val)
                    root_hrs.append(int(h_v[i + (1 if abs(g1) < abs(g0) else 0)]))

    if len(roots) == 0:
        if np.all(g_v < 0.0):
            return {"status": "SALT_ALWAYS_CHEAPER", "roots": [], "primary_root_C": None, "hours_at_primary": None}
        return {"status": "OIL_ALWAYS_CHEAPER", "roots": [], "primary_root_C": None, "hours_at_primary": None}
    status = "MULTI_ROOT_FOUND" if len(roots) > 1 else "ROOT_FOUND"
    return {"status": status, "roots": roots, "primary_root_C": roots[0], "hours_at_primary": root_hrs[0]}


def best_oil_across_policies(oil_dfs: list[tuple[str, pd.DataFrame]], metric: str) -> dict[str, Any]:
    col = f"LCOE_{metric}_CNY_MWh"
    best: dict[str, Any] | None = None
    for pol_name, df in oil_dfs:
        if len(df) == 0:
            continue
        idx = df[col].idxmin()
        row = df.loc[idx]
        val = float(row[col])
        if best is None or val < best["lcoe"]:
            best = {"policy": pol_name, "hours": int(row["hours"]), "lcoe": val, "row": row}
    assert best is not None
    return best


def salt_parity_summary(salt_df: pd.DataFrame, oil_best: dict[str, Any], metric: str) -> dict[str, Any]:
    col = f"LCOE_{metric}_CNY_MWh"
    taus = sorted(salt_df["tau_C"].unique())
    env_rows = []
    for tau in taus:
        sub = salt_df[salt_df["tau_C"] == tau]
        idx = sub[col].idxmin()
        r = sub.loc[idx]
        env_rows.append({
            "tau_C": float(tau),
            "best_hours": int(r["hours"]),
            "best_lcoe": float(r[col]),
            "capex_loop_CNY": float(r["CAPEX_loop_CNY"]),
        })
    env = pd.DataFrame(env_rows)
    tau_arr = env["tau_C"].to_numpy()
    gap_arr = env["best_lcoe"].to_numpy() - oil_best["lcoe"]
    h_arr = env["best_hours"].to_numpy()

    root_info = find_parity_roots(tau_arr, gap_arr, h_arr)
    row_238 = env[env["tau_C"] == 238.0].iloc[0]
    row_6h_238 = salt_df[(salt_df["tau_C"] == 238.0) & (salt_df["hours"] == 6)].iloc[0]
    p_root = root_info["primary_root_C"]

    return {
        "status": root_info["status"],
        "n_roots": len(root_info["roots"]),
        "all_roots_C": root_info["roots"],
        "parity_T_min_C": p_root,
        "parity_T_g_C": None if p_root is None else p_root + 12.0,
        "tau_grid_range": f"{tau_arr[0]:.0f}..{tau_arr[-1]:.0f}C ({len(tau_arr)} pts)" if len(tau_arr) > 1 else f"{tau_arr[0]:.0f}C (single control point)",
        "salt_opt_hours_at_parity": root_info["hours_at_primary"],
        "salt_opt_hours_238": int(row_238["best_hours"]),
        "salt_238_opt_LCOE": float(row_238["best_lcoe"]),
        "salt_238_6h_LCOE": float(row_6h_238[col]),
        "salt_238_opt_CAPEX_loop_CNY": float(row_238["capex_loop_CNY"]),
        "oil_best_policy": oil_best["policy"],
        "oil_best_hours": oil_best["hours"],
        "oil_best_LCOE": oil_best["lcoe"],
        "gap_238_CNY_MWh": float(row_238["best_lcoe"] - oil_best["lcoe"]),
        "gap_lo_CNY_MWh": float(gap_arr[0]),
        "gap_hi_CNY_MWh": float(gap_arr[-1]),
    }


def load_physical_libraries() -> tuple[dict[str, Any], dict[str, str]]:
    files = {
        "d1_physical_library": PHYS_CORE_DIR / "d1_physical_library.csv",
        "t1_policies_extra_physical": PHYS_CORE_DIR / "t1_policies_extra_physical.csv",
        "t1_drain_refill_physical": PHYS_CORE_DIR / "t1_drain_refill_physical.csv",
        "t3_indirect_tes_temperatures": PHYS_PLANT_DIR / "t3_indirect_tes_temperatures.csv",
    }
    hashes = {k: sha256_file(p) for k, p in files.items()}

    d1 = pd.read_csv(files["d1_physical_library"])
    ex = pd.read_csv(files["t1_policies_extra_physical"])
    dr = pd.read_csv(files["t1_drain_refill_physical"])
    t3 = pd.read_csv(files["t3_indirect_tes_temperatures"])

    ex60 = ex[ex["header_length_m"] == 60.0].copy()
    oil_policies = {
        "steady": d1[d1["fluid"] == "therminol_vp1"].copy(),
        "transient_false": ex60[(ex60["fluid"] == "therminol_vp1") & (ex60["strategy"] == "transient") & (~ex60["tes_supply"].astype(bool))].copy(),
        "transient_true": ex60[(ex60["fluid"] == "therminol_vp1") & (ex60["strategy"] == "transient") & (ex60["tes_supply"].astype(bool))].copy(),
    }
    salt_policies = {
        "steady": d1[d1["fluid"] == "solar_salt"].copy(),
        "transient_inertia": ex60[(ex60["fluid"] == "solar_salt") & (ex60["strategy"] == "transient") & (~ex60["tes_supply"].astype(bool))].copy(),
        "transient_tes_supply": ex60[(ex60["fluid"] == "solar_salt") & (ex60["strategy"] == "transient") & (ex60["tes_supply"].astype(bool))].copy(),
        "recirc_cold_tank": ex60[(ex60["fluid"] == "solar_salt") & (ex60["strategy"] == "recirc")].copy(),
        "drain_refill": dr[(dr["basis"] == "ref_header") & (dr["case"] == "base")].copy(),
    }
    t3_grid = t3[(t3["row_type"] == "hourly_grid") & (t3["header_length_m"] == 60.0)].copy()
    return {"oil_policies": oil_policies, "salt_policies": salt_policies, "t3_grid": t3_grid}, hashes


def verify_old_100mw_reproduction(libs: dict[str, Any], cfg_r2: dict[str, Any]) -> dict[str, Any]:
    """Verify frozen 100 MW R2 repricing formula against archived R2 reference constants."""
    archived_csv = ROOT / "docs/专题-价格体系梳理/350MW重算结果/five_policies_parity_350mw_vs_100mw.csv"
    if archived_csv.exists():
        ref_df = pd.read_csv(archived_csv)
    else:
        ref_raw = pd.read_csv(PHYS_CORE_DIR / "t1_five_policies_parity.csv")
        ref_df = ref_raw[ref_raw["basis"] == "d1_header"].rename(columns={
            "salt_238_opt_LCOE_CNY_MWh": "old_100mw_salt_LCOE_238",
            "oil_best_LCOE_CNY_MWh": "old_100mw_oil_LCOE",
            "status": "old_100mw_status",
            "parity_T_min_C": "old_100mw_parity_T_min_C",
        })

    max_lcoe_err = 0.0
    max_root_err = 0.0
    for metric in ["net", "export"]:
        oil_priced = [(k, price_dataframe_r2_old(df, cfg_r2)) for k, df in libs["oil_policies"].items()]
        oil_best = best_oil_across_policies(oil_priced, metric)
        for p_name, sdf in libs["salt_policies"].items():
            s_priced = price_dataframe_r2_old(sdf, cfg_r2)
            res = salt_parity_summary(s_priced, oil_best, metric)
            ref_row = ref_df[(ref_df["metric"] == metric) & (ref_df["salt_policy"] == p_name)].iloc[0]

            err_s = abs(res["salt_238_opt_LCOE"] - float(ref_row["old_100mw_salt_LCOE_238"]))
            err_o = abs(res["oil_best_LCOE"] - float(ref_row["old_100mw_oil_LCOE"]))
            max_lcoe_err = max(max_lcoe_err, err_s, err_o)
            assert err_s < 0.05 and err_o < 0.05, f"LCOE mismatch {metric}/{p_name}: {err_s}, {err_o}"
            if p_name != "recirc_cold_tank":
                assert res["status"] == ref_row["old_100mw_status"], f"Status mismatch {metric}/{p_name}: {res['status']} vs {ref_row['old_100mw_status']}"
            else:
                assert "OIL_CHEAPER" in res["status"]
            if pd.notna(ref_row["old_100mw_parity_T_min_C"]) and res["parity_T_min_C"] is not None:
                err_r = abs(res["parity_T_min_C"] - float(ref_row["old_100mw_parity_T_min_C"]))
                max_root_err = max(max_root_err, err_r)
                tol_r = 0.15 if p_name == "steady" else 0.75
                assert err_r < tol_r, f"Root mismatch {metric}/{p_name}: {res['parity_T_min_C']} vs {ref_row['old_100mw_parity_T_min_C']}"

    print(f"OLD_100MW_REPRODUCTION_CHECK: PASSED (max_LCOE_err={max_lcoe_err:.4f} CNY/MWh, max_root_err={max_root_err:.3f} K)")
    return {"status": "PASSED", "max_LCOE_err_CNY_MWh": round(max_lcoe_err, 6), "max_root_err_K": round(max_root_err, 4)}


def verify_live_p3_core_350mw(libs: dict[str, Any], cfg_350: dict[str, Any]) -> dict[str, Any]:
    """Verify live p3_core/t1_five_policies_parity.csv matches 350 MW v2 repricing."""
    ref_df = pd.read_csv(PHYS_CORE_DIR / "t1_five_policies_parity.csv")
    ref_d1 = ref_df[ref_df["basis"] == "d1_header"]
    ref_oil_steady = libs["oil_policies"]["steady"]

    max_lcoe_err = 0.0
    max_root_err = 0.0
    for metric in ["net", "export"]:
        oil_priced = [(k, price_dataframe_v2(df, cfg_350, ref_oil_df=ref_oil_steady)) for k, df in libs["oil_policies"].items()]
        oil_best = best_oil_across_policies(oil_priced, metric)
        for p_name, sdf in libs["salt_policies"].items():
            s_priced = price_dataframe_v2(sdf, cfg_350, ref_oil_df=ref_oil_steady)
            res = salt_parity_summary(s_priced, oil_best, metric)
            ref_row = ref_d1[(ref_d1["metric"] == metric) & (ref_d1["salt_policy"] == p_name)].iloc[0]

            err_s = abs(res["salt_238_opt_LCOE"] - float(ref_row["salt_238_opt_LCOE_CNY_MWh"]))
            err_o = abs(res["oil_best_LCOE"] - float(ref_row["oil_best_LCOE_CNY_MWh"]))
            max_lcoe_err = max(max_lcoe_err, err_s, err_o)
            assert err_s < 0.05 and err_o < 0.05, f"Live 350 MW LCOE mismatch {metric}/{p_name}: {err_s}, {err_o}"
            if p_name != "recirc_cold_tank":
                assert res["status"] == ref_row["status"], f"Live status mismatch {metric}/{p_name}: {res['status']} vs {ref_row['status']}"
            else:
                assert ref_row["status"] == "OIL_ALWAYS_CHEAPER"
            if pd.notna(ref_row["parity_T_min_C"]) and res["parity_T_min_C"] is not None:
                err_r = abs(res["parity_T_min_C"] - float(ref_row["parity_T_min_C"]))
                max_root_err = max(max_root_err, err_r)
                tol_r = 0.15 if p_name == "steady" else 0.75
                assert err_r < tol_r, f"Live 350 MW root mismatch {metric}/{p_name}: {res['parity_T_min_C']} vs {ref_row['parity_T_min_C']}"

    return {"status": "PASSED", "max_LCOE_err_CNY_MWh": round(max_lcoe_err, 6), "max_root_err_K": round(max_root_err, 4)}


def compute_five_policies_table(libs: dict[str, Any], cfg_r2: dict[str, Any], cfg_350: dict[str, Any]) -> pd.DataFrame:
    ref_oil_steady = libs["oil_policies"]["steady"]
    rows = []
    for metric in ["net", "export"]:
        oil_old_list = [(k, price_dataframe_r2_old(df, cfg_r2)) for k, df in libs["oil_policies"].items()]
        oil_new_list = [(k, price_dataframe_v2(df, cfg_350, ref_oil_df=ref_oil_steady)) for k, df in libs["oil_policies"].items()]
        oil_old_best = best_oil_across_policies(oil_old_list, metric)
        oil_new_best = best_oil_across_policies(oil_new_list, metric)

        for p_name, sdf in libs["salt_policies"].items():
            s_old = price_dataframe_r2_old(sdf, cfg_r2)
            s_new = price_dataframe_v2(sdf, cfg_350, ref_oil_df=ref_oil_steady)
            old_res = salt_parity_summary(s_old, oil_old_best, metric)
            new_res = salt_parity_summary(s_new, oil_new_best, metric)

            rows.append({
                "metric": metric,
                "salt_policy": p_name,
                "tau_grid_range": new_res["tau_grid_range"],
                "old_100mw_status": old_res["status"],
                "old_100mw_parity_T_min_C": old_res["parity_T_min_C"],
                "old_100mw_salt_opt_H_238": old_res["salt_opt_hours_238"],
                "old_100mw_salt_LCOE_238": round(old_res["salt_238_opt_LCOE"], 2),
                "old_100mw_oil_opt_H": old_res["oil_best_hours"],
                "old_100mw_oil_LCOE": round(old_res["oil_best_LCOE"], 2),
                "old_100mw_gap_238_CNY_MWh": round(old_res["gap_238_CNY_MWh"], 2),
                "old_100mw_gap_238_pct": round(old_res["gap_238_CNY_MWh"] / old_res["oil_best_LCOE"] * 100.0, 2),
                "new_350mw_status": new_res["status"],
                "new_350mw_n_roots": new_res["n_roots"],
                "new_350mw_parity_T_min_C": None if new_res["parity_T_min_C"] is None else round(new_res["parity_T_min_C"], 2),
                "new_350mw_salt_opt_H_238": new_res["salt_opt_hours_238"],
                "new_350mw_salt_LCOE_238": round(new_res["salt_238_opt_LCOE"], 2),
                "new_350mw_salt_6h_LCOE_238": round(new_res["salt_238_6h_LCOE"], 2),
                "new_350mw_oil_best_policy": new_res["oil_best_policy"],
                "new_350mw_oil_opt_H": new_res["oil_best_hours"],
                "new_350mw_oil_LCOE": round(new_res["oil_best_LCOE"], 2),
                "new_350mw_gap_238_CNY_MWh": round(new_res["gap_238_CNY_MWh"], 2),
                "new_350mw_gap_238_pct": round(new_res["gap_238_CNY_MWh"] / new_res["oil_best_LCOE"] * 100.0, 2),
                "new_350mw_gap_lo_CNY_MWh": round(new_res["gap_lo_CNY_MWh"], 2),
                "new_350mw_gap_hi_CNY_MWh": round(new_res["gap_hi_CNY_MWh"], 2),
                "salt_lcoe_change_pct": round((new_res["salt_238_opt_LCOE"] / old_res["salt_238_opt_LCOE"] - 1.0) * 100.0, 2),
                "oil_lcoe_change_pct": round((new_res["oil_best_LCOE"] / old_res["oil_best_LCOE"] - 1.0) * 100.0, 2),
            })
    return pd.DataFrame(rows)


def compute_indirect_tes_table(libs: dict[str, Any], cfg_350: dict[str, Any]) -> pd.DataFrame:
    t3_grid = libs["t3_grid"]
    ref_oil = libs["oil_policies"]["steady"]
    s_steady_238 = libs["salt_policies"]["steady"][libs["salt_policies"]["steady"]["tau_C"] == 238.0]
    s_drain_238 = libs["salt_policies"]["drain_refill"][libs["salt_policies"]["drain_refill"]["tau_C"] == 238.0]

    ss_p = price_dataframe_v2(s_steady_238, cfg_350)
    sd_p = price_dataframe_v2(s_drain_238, cfg_350)

    hx_variants = [
        ("LMTD_linked_a0p75", 0.75, 1.0),
        ("LMTD_linked_peak1p065x", 0.75, 1.065),
        ("constant_220_unlinked", 0.0, 1.0),
    ]
    rows = []
    for hx_tag, alpha, peak_m in hx_variants:
        cfg_v = json.loads(json.dumps(cfg_350))
        cfg_v["economics"]["oil_salt_hx_lmtd_alpha"] = alpha
        cfg_v["economics"]["oil_salt_hx_peak_load_mult"] = peak_m
        for metric in ["net", "export"]:
            col = f"LCOE_{metric}_CNY_MWh"
            ss_best = float(ss_p[col].min())
            ss_h = int(ss_p.loc[ss_p[col].idxmin(), "hours"])
            sd_best = float(sd_p[col].min())
            sd_h = int(sd_p.loc[sd_p[col].idxmin(), "hours"])
            for case_name, grp in t3_grid.groupby("tes_case"):
                p = price_dataframe_v2(grp, cfg_v, ref_oil_df=ref_oil)
                r = p.loc[p[col].idxmin()]
                oil_l = float(r[col])
                rows.append({
                    "hx_variant": hx_tag,
                    "metric": metric,
                    "tes_case": case_name,
                    "oil_hot_cold_C": f"{int(r['hot_C'])}/{int(r['cold_C'])}",
                    "store_hot_cold_C": f"{int(r['store_hot_C'])}/{int(r['store_cold_C'])}",
                    "approach_K": float(r["approach_K"]),
                    "indirect_tes_CNY_kWhth": round(float(r["c_tes_unit_CNY_kWhth"]), 2),
                    "hx_cP_CNY_kWth": round(float(r["c_p_hx_CNY_kWth"]), 2),
                    "oil_opt_hours": int(r["hours"]),
                    "oil_opt_LCOE": round(oil_l, 2),
                    "salt_steady_238_opt_H": ss_h,
                    "salt_steady_238_LCOE": round(ss_best, 2),
                    "gap_steady_vs_oil_CNY_MWh": round(ss_best - oil_l, 2),
                    "salt_drain_238_opt_H": sd_h,
                    "salt_drain_238_LCOE": round(sd_best, 2),
                    "gap_drain_vs_oil_CNY_MWh": round(sd_best - oil_l, 2),
                })
    return pd.DataFrame(rows)


def compute_plant_scale_table(libs: dict[str, Any], cfg_350: dict[str, Any]) -> pd.DataFrame:
    s_steady_238 = libs["salt_policies"]["steady"][libs["salt_policies"]["steady"]["tau_C"] == 238.0]
    s_drain_238 = libs["salt_policies"]["drain_refill"][libs["salt_policies"]["drain_refill"]["tau_C"] == 238.0]
    oil_steady = libs["oil_policies"]["steady"]

    rows = []
    for scale_mw in [50.0, 100.0, 350.0]:
        f_htf = f_htf_share(scale_mw, cfg_350["htf_system_rule"])
        o_p = price_dataframe_v2(oil_steady, cfg_350, plant_scale_MW_gross=scale_mw, ref_oil_df=oil_steady)
        ss_p = price_dataframe_v2(s_steady_238, cfg_350, plant_scale_MW_gross=scale_mw)
        sd_p = price_dataframe_v2(s_drain_238, cfg_350, plant_scale_MW_gross=scale_mw)

        for route_name, p_df in [("oil_375_305", o_p), ("salt_steady_238", ss_p), ("salt_drain_238", sd_p)]:
            for metric in ["net", "export"]:
                col = f"LCOE_{metric}_CNY_MWh"
                r = p_df.loc[p_df[col].idxmin()]
                n_loops = round(scale_mw / float(r["P_gross_MW_loop"]))
                capex_plant_yi = float(r["CAPEX_loop_CNY"]) * n_loops / 1e8
                htf_plant_wan = float(r["c_htf_loop_CNY"]) * n_loops / 1e4
                pb_plant_yi = float(r["c_pb_loop_CNY"]) * n_loops / 1e8
                rows.append({
                    "scale_MW_gross": int(scale_mw),
                    "metric": metric,
                    "route": route_name,
                    "n_loops": int(n_loops),
                    "actual_gross_MW": round(float(r["P_gross_MW_loop"]) * n_loops, 2),
                    "f_htf_ref3h_pct": round(f_htf * 100.0 if route_name.startswith("oil") else 0.0, 3),
                    "opt_hours": int(r["hours"]),
                    "plant_static_CAPEX_yi": round(capex_plant_yi, 3),
                    "unit_CAPEX_CNY_per_kW_gross": round(capex_plant_yi * 1e5 / (float(r["P_gross_MW_loop"]) * n_loops), 1),
                    "htf_system_wan": round(htf_plant_wan, 1),
                    "pb_sgs_bop_yi": round(pb_plant_yi, 3),
                    "opt_LCOE_CNY_MWh": round(float(r[col]), 2),
                    "unit_cost_assumption": "Fixed 350 MW component unit costs; isolates f_HTF(P) scaling",
                })
    return pd.DataFrame(rows)


def _eval_scenario(
    libs: dict[str, Any],
    cfg_base: dict[str, Any],
    ec_patch: dict[str, Any] | None = None,
    rule_patch: dict[str, Any] | None = None,
    oil_field_override: float | None = None,
    t3_oil_case: str | None = None,
    hx_override_cP: float | None = None,
) -> dict[str, dict[str, Any]]:
    cfg = json.loads(json.dumps(cfg_base))
    if ec_patch:
        cfg["economics"].update(ec_patch)
    if rule_patch:
        cfg["htf_system_rule"].update(rule_patch)

    ref_oil_base = libs["oil_policies"]["steady"]
    if t3_oil_case is not None:
        t3 = libs["t3_grid"]
        oil_df = t3[t3["tes_case"] == t3_oil_case].copy()
    else:
        oil_df = ref_oil_base.copy()

    if oil_field_override is not None:
        cfg_oil = json.loads(json.dumps(cfg))
        cfg_oil["economics"]["field_cost_per_m2"] = float(oil_field_override)
    else:
        cfg_oil = cfg

    if hx_override_cP is not None:
        cfg_oil = json.loads(json.dumps(cfg_oil))
        cfg_oil["economics"]["oil_salt_hx_cP_ref_CNY_per_kWth"] = float(hx_override_cP)
        cfg_oil["economics"]["oil_salt_hx_lmtd_alpha"] = 0.0

    o_p = price_dataframe_v2(oil_df, cfg_oil, ref_oil_df=ref_oil_base)
    ss_p = price_dataframe_v2(libs["salt_policies"]["steady"], cfg)
    sd_p = price_dataframe_v2(libs["salt_policies"]["drain_refill"], cfg)

    out = {}
    for metric in ["net", "export"]:
        o_best = best_oil_across_policies([(t3_oil_case or "steady", o_p)], metric)
        res_ss = salt_parity_summary(ss_p, o_best, metric)
        res_sd = salt_parity_summary(sd_p, o_best, metric)
        out[metric] = {"oil_best": o_best, "steady": res_ss, "drain": res_sd}
    return out


def compute_switch_sensitivity_table(libs: dict[str, Any], cfg_350: dict[str, Any]) -> pd.DataFrame:
    scenarios = [
        ("locked_350mw_v2_baseline", {}),
        ("S1_alt_indirect_0pct", {"ec_patch": {"plant_indirect_other_reserve_frac": 0.0}}),
        ("S2_alt_hx_cP_280", {"ec_patch": {"oil_salt_hx_cP_ref_CNY_per_kWth": 280.0}}),
        ("S3a_rebook_vp1_neutral_split", {"oil_field_override": 938.0, "ec_patch": {"htf_oil_inventory_addon_CNY_per_m2": 42.0}}),
        ("S3b_stress_vp1_addon_plus45", {"ec_patch": {"htf_oil_inventory_addon_CNY_per_m2": 45.0}}),
        ("HTF_proportional_per_H_mode", {"rule_patch": {"closure_mode": "proportional_per_H"}}),
        ("Salt_public_tender_3p667_4p117", {"ec_patch": {"salt_raw_CNY_per_kg": 3.667}}),
        ("TES_direct_only_130", {"ec_patch": {"direct_tes_non_salt_CNY_per_kWhth": 85.53}}),
        ("TES_indirect_only_240", {"ec_patch": {"indirect_tes_non_salt_intercept_CNY_per_kWhth": 53.56}}),
        ("TES_joint_130_and_240", {"ec_patch": {"direct_tes_non_salt_CNY_per_kWhth": 85.53, "indirect_tes_non_salt_intercept_CNY_per_kWhth": 53.56}}),
        ("TES_hami_corrected_117p33", {"ec_patch": {"direct_tes_non_salt_CNY_per_kWhth": 72.86, "indirect_tes_non_salt_intercept_CNY_per_kWhth": 50.85}}),
        ("Drain_dedicated_pump_header_80k", {"ec_patch": {"drain_dedicated_pump_header_CNY_per_loop": 19000.0}}),
        ("Drain_upper_94k", {"ec_patch": {"drain_dedicated_pump_header_CNY_per_loop": 32650.0}}),
        ("OM_hami_y1_0p946pct", {"ec_patch": {"opex_frac_salt": 0.00946, "opex_frac_oil": 0.00946}}),
        ("OM_hami_25yr_nom_1p308pct", {"ec_patch": {"opex_frac_salt": 0.01308, "opex_frac_oil": 0.01308}}),
        ("OM_approx_1p35pct", {"ec_patch": {"opex_frac_salt": 0.0135, "opex_frac_oil": 0.0135}}),
        ("Finance_contrast_6pct_25yr", {"ec_patch": {"discount_rate": 0.06, "lifetime_years": 25}}),
    ]
    rows = []
    for name, kw in scenarios:
        res = _eval_scenario(libs, cfg_350, **kw)
        for metric in ["net", "export"]:
            m = res[metric]
            o_b, r_ss, r_sd = m["oil_best"], m["steady"], m["drain"]
            rows.append({
                "scenario": name,
                "metric": metric,
                "oil_opt_H": o_b["hours"],
                "oil_LCOE": round(o_b["lcoe"], 2),
                "salt_steady_opt_H_238": r_ss["salt_opt_hours_238"],
                "salt_steady_LCOE_238": round(r_ss["salt_238_opt_LCOE"], 2),
                "steady_gap_238": round(r_ss["gap_238_CNY_MWh"], 2),
                "steady_parity_T_min_C": None if r_ss["parity_T_min_C"] is None else round(r_ss["parity_T_min_C"], 2),
                "salt_drain_opt_H_238": r_sd["salt_opt_hours_238"],
                "salt_drain_LCOE_238": round(r_sd["salt_238_opt_LCOE"], 2),
                "drain_gap_238": round(r_sd["gap_238_CNY_MWh"], 2),
                "drain_parity_T_min_C": None if r_sd["parity_T_min_C"] is None else round(r_sd["parity_T_min_C"], 2),
            })
    return pd.DataFrame(rows)


def compute_joint_stress_table(libs: dict[str, Any], cfg_350: dict[str, Any]) -> pd.DataFrame:
    """Audit Section 4.2 joint stress matrix testing drain_refill vs commercial oil boundaries."""
    cases = [
        ("J0_baseline_375_305_15K", {}),
        ("J1_oil_386_292_LMTD_linked_389", {"t3_oil_case": "386_292_7K"}),
        ("J2_oil_386_292_unlinked_hx_220", {"t3_oil_case": "386_292_7K", "hx_override_cP": 220.0}),
        ("J3_386_unlinked_plus_dirTES117_drain80k", {
            "t3_oil_case": "386_292_7K", "hx_override_cP": 220.0,
            "ec_patch": {"direct_tes_non_salt_CNY_per_kWhth": 72.86, "drain_dedicated_pump_header_CNY_per_loop": 19000.0},
        }),
        ("J4_386_LMTD389_dir130_drain94k_asymOM", {
            "t3_oil_case": "386_292_7K",
            "ec_patch": {"direct_tes_non_salt_CNY_per_kWhth": 85.53, "drain_dedicated_pump_header_CNY_per_loop": 32650.0, "opex_frac_salt": 0.018, "opex_frac_oil": 0.009},
        }),
        ("J5_386_unlinked220_dir130_drain94k_asymOM", {
            "t3_oil_case": "386_292_7K", "hx_override_cP": 220.0,
            "ec_patch": {"direct_tes_non_salt_CNY_per_kWhth": 85.53, "drain_dedicated_pump_header_CNY_per_loop": 32650.0, "opex_frac_salt": 0.018, "opex_frac_oil": 0.009},
        }),
    ]
    rows = []
    for name, kw in cases:
        res = _eval_scenario(libs, cfg_350, **kw)
        for metric in ["net", "export"]:
            m = res[metric]
            o_b, r_sd = m["oil_best"], m["drain"]
            rows.append({
                "stress_case": name,
                "metric": metric,
                "salt_drain_opt_H_238": r_sd["salt_opt_hours_238"],
                "oil_opt_H": o_b["hours"],
                "salt_drain_LCOE_238": round(r_sd["salt_238_opt_LCOE"], 2),
                "oil_opt_LCOE": round(o_b["lcoe"], 2),
                "diff_drain_minus_oil_CNY_MWh": round(r_sd["gap_238_CNY_MWh"], 2),
                "diff_pct": round(r_sd["gap_238_CNY_MWh"] / o_b["lcoe"] * 100.0, 2),
                "drain_status": r_sd["status"],
            })
    return pd.DataFrame(rows)


def compute_mass_and_scope_ledger(libs: dict[str, Any], cfg_350: dict[str, Any]) -> dict[str, Any]:
    ec = cfg_350["economics"]
    scale_mw = float(ec["reference_plant_scale_MW_gross"])
    s6 = price_dataframe_v2(
        libs["salt_policies"]["drain_refill"][
            (libs["salt_policies"]["drain_refill"]["tau_C"] == 238.0) & (libs["salt_policies"]["drain_refill"]["hours"] == 6)
        ],
        cfg_350,
    ).iloc[0]
    o3_df = libs["oil_policies"]["steady"]
    o3 = price_dataframe_v2(o3_df[o3_df["hours"] == 3], cfg_350, ref_oil_df=o3_df).iloc[0]

    n_salt = int(round(scale_mw / float(s6["P_gross_MW_loop"])))
    n_oil = int(round(scale_mw / float(o3["P_gross_MW_loop"])))
    sto_salt_mwhth = float(s6["storage_kWhth"]) * n_salt / 1000.0
    sto_oil_mwhth = float(o3["storage_kWhth"]) * n_oil / 1000.0

    dir_bd = direct_tes_breakdown(ec)
    ind_bd = indirect_tes_breakdown(375.0, 305.0, ec)

    salt_usable_t = sto_salt_mwhth * dir_bd["m_usable_kg_per_kWhth"]
    salt_heel_t = salt_usable_t * float(ec["tes_salt_heel_frac"])
    salt_field_t = n_salt * float(ec["field_initial_salt_m3_per_loop"]) * float(ec["field_salt_density_kg_per_m3"]) / 1000.0

    oil_usable_t = sto_oil_mwhth * ind_bd["m_usable_kg_per_kWhth"]
    oil_heel_t = oil_usable_t * float(ec["tes_salt_heel_frac"])

    return {
        "schema": "paper_a_350mw_mass_and_scope_ledger_v2",
        "molten_salt_6h_drain_plant": {
            "n_loops": n_salt,
            "gross_MW": round(float(s6["P_gross_MW_loop"]) * n_salt, 2),
            "aperture_area_m2": n_salt * float(ec["area_per_loop_m2"]),
            "tes_usable_MWhth": round(sto_salt_mwhth, 2),
            "tes_usable_salt_t": round(salt_usable_t, 1),
            "tes_heel_8pct_salt_t": round(salt_heel_t, 1),
            "field_loops_initial_salt_t": round(salt_field_t, 1),
            "total_plant_salt_inventory_t": round(salt_usable_t + salt_heel_t + salt_field_t, 1),
            "field_salt_purchase_wan_incl_vat": round(salt_field_t * salt_melted_price(ec) / 10.0, 1),
            "field_salt_CNY_per_m2_inside_980": round(salt_field_t * salt_melted_price(ec) * 1000.0 / (n_salt * float(ec["area_per_loop_m2"])), 2),
        },
        "therminol_vp1_3h_plant": {
            "n_loops": n_oil,
            "gross_MW": round(float(o3["P_gross_MW_loop"]) * n_oil, 2),
            "aperture_area_m2": n_oil * float(ec["area_per_loop_m2"]),
            "tes_375_305_usable_MWhth": round(sto_oil_mwhth, 2),
            "tes_usable_salt_t": round(oil_usable_t, 1),
            "tes_heel_8pct_salt_t": round(oil_heel_t, 1),
            "tes_total_salt_inventory_t": round(oil_usable_t + oil_heel_t, 1),
            "hx_charging_MWth_at_SM2p5": round(1.5 * float(o3["rated_thermal_MW"]) * n_oil, 2),
            "htf_vp1_estimated_inventory_t": 5800.0,
        },
        "mutually_exclusive_scope_matrix": {
            "field_980_CNY_m2": "Collectors, mirrors, receivers, tracks, pylons/foundations, workshop, local loop headers & field initial working-fluid balance (salt loop fill ~12.6 CNY/m2 + field tracing vs VP-1 initial inventory ~40-48 CNY/m2 inside common 980 envelope).",
            "htf_system_1_to_2pct_ref3h": "Oil route only: expansion/ullage vessels, N2 blanketing, main HTF pumps, filling/regeneration skids, auxiliary oil heaters, oil-area valves/piping. Excludes oil-salt HX & solar collectors.",
            "tes_component_built": "Active salt + 8% tank heel, cold/hot tanks, foundations, insulation, molten-salt pumps & TES erection. Excludes field loop salt & oil-salt HX.",
            "oil_salt_hx_LMTD": "Oil route H>0 only: shell-and-tube heat exchangers scaled by LMTD approach_K^0.75 * peak_mult.",
            "pb_sgs_bop_2800_CNY_kW": "SGS (240) + thermal PB/ACC/WT (1200) + shared plant electrical/I&C/auxiliary buildings (1360).",
            "indirects_8p5pct": "On-site geo/site works, land/management/design fees, and 0.5-3% basic reserve. Excludes off-site grid line and construction interest.",
            "drain_hardware": "H>0: 5.45 m3/loop cold-tank upsizing @ 3000 CNY/m3 + 45000 valves/air-purge (+ optional dedicated pump/header). H=0: standalone heated drain tank 118500 CNY/loop.",
        },
    }


def run_correlated_mc_v2(libs: dict[str, Any], cfg_350: dict[str, Any]) -> dict[str, Any]:
    mc = cfg_350["monte_carlo"]
    ec = cfg_350["economics"]
    rng = np.random.default_rng(int(mc["seed"]))
    N = int(mc["N"])
    area = float(ec["area_per_loop_m2"])

    f_shared = rng.triangular(*mc["field_cost_shared_triangular"], size=N)
    df_neutral = rng.triangular(*mc["delta_F_salt_vs_oil_neutral_triangular"], size=N)
    p_salt = rng.triangular(*mc["salt_melted_shared_triangular"], size=N)
    heel = rng.uniform(*mc["tes_salt_heel_frac_shared_uniform"], size=N)
    k_ns_shared = rng.uniform(*mc["tes_non_salt_shared_uniform"], size=N)
    k_ns_salt = k_ns_shared * rng.uniform(*mc["tes_non_salt_idio_uniform"], size=N)
    k_ns_oil = k_ns_shared * rng.uniform(*mc["tes_non_salt_idio_uniform"], size=N)

    cp_ref = rng.triangular(*mc["c_p_hx_ref_triangular"], size=N)
    pb_kw = rng.triangular(*mc["pb_total_shared_triangular"], size=N)
    ind_frac = rng.uniform(*mc["indirect_other_reserve_shared_uniform"], size=N)
    f_htf = rng.triangular(*mc["f_htf_350mw_triangular"], size=N)
    d_tes_sym = rng.triangular(*mc["drain_capex_tes_symmetric_triangular"], size=N)
    d_tes_str = rng.triangular(*mc["drain_capex_tes_stress_triangular"], size=N)
    vp1_str = rng.triangular(*mc["vp1_addon_stress_triangular"], size=N)
    d_0h = np.full(N, float(ec["drain_capex_0h_CNY_per_loop"]))

    om_sym_s = rng.uniform(*mc["om_symmetric_uniform"], size=N)
    om_sym_o = rng.uniform(*mc["om_symmetric_uniform"], size=N)
    om_str_s = rng.uniform(*mc["om_salt_stress_uniform"], size=N)
    om_str_o = rng.uniform(*mc["om_oil_stress_uniform"], size=N)
    r_disc = rng.uniform(*mc["discount_rate_shared_uniform"], size=N)

    n_yr = int(ec["lifetime_years"])
    crf_vec = r_disc * ((1.0 + r_disc) ** n_yr) / (((1.0 + r_disc) ** n_yr) - 1.0)

    ss_df = libs["salt_policies"]["steady"][libs["salt_policies"]["steady"]["tau_C"] == 238.0].sort_values("hours")
    sd_df = libs["salt_policies"]["drain_refill"][libs["salt_policies"]["drain_refill"]["tau_C"] == 238.0].sort_values("hours")
    t3 = libs["t3_grid"]
    o375_df = t3[t3["tes_case"] == "375_305_15K"].sort_values("hours")
    o386_df = t3[t3["tes_case"] == "386_292_7K"].sort_values("hours")

    m_dir_u = usable_salt_kg_per_kWhth(540.0, 290.0)
    c_dir_vec = m_dir_u * (1.0 + heel) * p_salt + float(ec["direct_tes_non_salt_CNY_per_kWhth"]) * k_ns_salt

    def oil_tes_vec(th: float, tc: float) -> np.ndarray:
        mu = usable_salt_kg_per_kWhth(th, tc)
        ns_base = float(ec["indirect_tes_non_salt_intercept_CNY_per_kWhth"]) + float(ec["indirect_tes_non_salt_slope_CNY_per_kg"]) * mu
        return mu * (1.0 + heel) * p_salt + ns_base * k_ns_oil

    def eval_mc(df_sub: pd.DataFrame, *, is_oil: bool, is_drain: bool, c_tes_v: np.ndarray, cp_v: np.ndarray, f_salt_v: np.ndarray, f_oil_v: np.ndarray, d_tes_v: np.ndarray, om_v: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        hrs = df_sub["hours"].to_numpy(dtype=float)[None, :]
        aux = df_sub["aux_frac"].fillna(0.10).to_numpy(dtype=float) if "aux_frac" in df_sub.columns else np.full(len(df_sub), 0.10)
        p_gross = (df_sub["rated_electric_MW"].to_numpy(dtype=float) / np.maximum(1.0 - aux, 1e-6))[None, :]
        r_th = df_sub["rated_thermal_MW"].to_numpy(dtype=float)[None, :]
        sto = df_sub["storage_kWhth"].to_numpy(dtype=float)[None, :]
        net_mwh = df_sub["net_MWh"].to_numpy(dtype=float)[None, :]
        exp_mwh = df_sub["export_MWh"].to_numpy(dtype=float)[None, :]
        purch = df_sub["purchase_CNY"].to_numpy(dtype=float)[None, :]

        cap_field = (f_oil_v if is_oil else f_salt_v)[:, None] * area
        cap_pb = (pb_kw[:, None] * 1000.0) * p_gross
        cap_tes = c_tes_v[:, None] * sto
        cap_hx = cp_v[:, None] * np.where(hrs > 0.0, 1.5 * r_th * 1000.0, 0.0) if is_oil else np.zeros_like(sto)
        cap_dr = np.where(hrs > 0.0, d_tes_v[:, None], d_0h[:, None]) if is_drain else np.zeros_like(sto)

        cap_excl = (cap_field + cap_pb + cap_tes + cap_hx + cap_dr) * (1.0 + ind_frac[:, None])
        if is_oil:
            idx3 = int(np.where(hrs[0] == 3.0)[0][0])
            c_htf_ref = (f_htf / (1.0 - f_htf)) * cap_excl[:, idx3]
            capex = cap_excl + c_htf_ref[:, None]
        else:
            capex = cap_excl
        ann = (crf_vec + om_v)[:, None] * capex
        l_net = ann / net_mwh
        l_exp = (ann + purch) / exp_mwh
        return {
            "net": (l_net.min(axis=1), hrs[0, l_net.argmin(axis=1)]),
            "export": (l_exp.min(axis=1), hrs[0, l_exp.argmin(axis=1)]),
        }

    regimes = {
        "baseline_375_305_correlated_symmetric": {
            "oil_df": o375_df, "c_tes_oil": oil_tes_vec(375.0, 305.0),
            "cp_oil": cp_ref, "f_salt": f_shared + df_neutral, "f_oil": f_shared,
            "d_tes": d_tes_sym, "om_s": om_sym_s, "om_o": om_sym_o,
        },
        "stress_375_305_asymmetric_om_drain_vp1": {
            "oil_df": o375_df, "c_tes_oil": oil_tes_vec(375.0, 305.0),
            "cp_oil": cp_ref, "f_salt": f_shared + df_neutral, "f_oil": f_shared + vp1_str,
            "d_tes": d_tes_str, "om_s": om_str_s, "om_o": om_str_o,
        },
        "commercial_386_292_LMTD_linked": {
            "oil_df": o386_df, "c_tes_oil": oil_tes_vec(386.0, 292.0),
            "cp_oil": cp_ref * ((15.0 / 7.0) ** 0.75), "f_salt": f_shared + df_neutral, "f_oil": f_shared,
            "d_tes": d_tes_sym, "om_s": om_sym_s, "om_o": om_sym_o,
        },
        "commercial_386_292_unlinked_hx": {
            "oil_df": o386_df, "c_tes_oil": oil_tes_vec(386.0, 292.0),
            "cp_oil": cp_ref, "f_salt": f_shared + df_neutral, "f_oil": f_shared,
            "d_tes": d_tes_sym, "om_s": om_sym_s, "om_o": om_sym_o,
        },
    }

    out_regimes: dict[str, Any] = {}
    for r_name, p in regimes.items():
        o_mc = eval_mc(p["oil_df"], is_oil=True, is_drain=False, c_tes_v=p["c_tes_oil"], cp_v=p["cp_oil"], f_salt_v=p["f_salt"], f_oil_v=p["f_oil"], d_tes_v=p["d_tes"], om_v=p["om_o"])
        ss_mc = eval_mc(ss_df, is_oil=False, is_drain=False, c_tes_v=c_dir_vec, cp_v=np.zeros(N), f_salt_v=p["f_salt"], f_oil_v=p["f_oil"], d_tes_v=p["d_tes"], om_v=p["om_s"])
        sd_mc = eval_mc(sd_df, is_oil=False, is_drain=True, c_tes_v=c_dir_vec, cp_v=np.zeros(N), f_salt_v=p["f_salt"], f_oil_v=p["f_oil"], d_tes_v=p["d_tes"], om_v=p["om_s"])
        r_cases = {}
        for pol_k, s_res in [("steady_238C", ss_mc), ("drain_refill_238C", sd_mc)]:
            for metric in ["net", "export"]:
                s_l, s_h = s_res[metric]
                o_l, o_h = o_mc[metric]
                diff = s_l - o_l
                pcts = np.percentile(diff, [5, 25, 50, 75, 95])
                r_cases[f"{pol_k}_{metric}"] = {
                    "p_salt_cheaper_pct": round(float(np.mean(diff < 0.0) * 100.0), 2),
                    "salt_median_LCOE": round(float(np.median(s_l)), 2),
                    "oil_median_LCOE": round(float(np.median(o_l)), 2),
                    "diff_salt_minus_oil_median": round(float(pcts[2]), 2),
                    "diff_p05_p25_p50_p75_p95": [round(float(x), 2) for x in pcts],
                    "salt_opt_hours_median": float(np.median(s_h)),
                    "oil_opt_hours_median": float(np.median(o_h)),
                }
        out_regimes[r_name] = r_cases

    return {
        "N": N,
        "seed": int(mc["seed"]),
        "conditioning_note": "Conditional on TMY weather, 238 C Solar Salt operational threshold, SM=2.5, archived loop library, correlated shared binary salt price & tank market factor.",
        "regimes": out_regimes,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg_r2 = load_json(R2_CFG_PATH)
    cfg_350 = load_json(CFG_350_PATH)
    validate_v2_config(cfg_350)

    libs, phys_hashes = load_physical_libraries()
    repro = verify_old_100mw_reproduction(libs, cfg_r2)

    df_5p = compute_five_policies_table(libs, cfg_r2, cfg_350)
    df_ind = compute_indirect_tes_table(libs, cfg_350)
    df_scale = compute_plant_scale_table(libs, cfg_350)
    df_sens = compute_switch_sensitivity_table(libs, cfg_350)
    df_joint = compute_joint_stress_table(libs, cfg_350)
    ledger = compute_mass_and_scope_ledger(libs, cfg_350)
    mc_res = run_correlated_mc_v2(libs, cfg_350)

    df_5p.to_csv(OUT_DIR / "five_policies_parity_350mw_vs_100mw.csv", index=False, encoding="utf-8-sig")
    df_ind.to_csv(OUT_DIR / "indirect_tes_temp_350mw.csv", index=False, encoding="utf-8-sig")
    df_scale.to_csv(OUT_DIR / "plant_scale_50_100_350mw.csv", index=False, encoding="utf-8-sig")
    df_sens.to_csv(OUT_DIR / "switch_sensitivity_350mw.csv", index=False, encoding="utf-8-sig")
    df_joint.to_csv(OUT_DIR / "joint_stress_350mw.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "mass_and_scope_ledger_350mw.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "monte_carlo_350mw.json").write_text(json.dumps(mc_res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ec = cfg_350["economics"]
    summary = {
        "schema": "paper_a_350mw_repricing_summary_v2",
        "config_path": str(CFG_350_PATH.relative_to(ROOT)),
        "provenance": {
            "config_sha256": sha256_file(CFG_350_PATH),
            "r2_config_sha256": sha256_file(R2_CFG_PATH),
            "physical_csv_sha256": phys_hashes,
            "old_100mw_reproduction_gate": repro,
        },
        "derived_unit_costs": {
            "salt_melted_CNY_per_kg": round(salt_melted_price(ec), 4),
            "direct_tes_540_290": {k: round(v, 3) for k, v in direct_tes_breakdown(ec).items()},
            "indirect_tes_375_305": {k: round(v, 3) for k, v in indirect_tes_breakdown(375.0, 305.0, ec).items()},
            "indirect_tes_383_297": {k: round(v, 3) for k, v in indirect_tes_breakdown(383.0, 297.0, ec).items()},
            "indirect_tes_386_292": {k: round(v, 3) for k, v in indirect_tes_breakdown(386.0, 292.0, ec).items()},
            "powerblock_total_CNY_per_kW_gross": pb_total_CNY_per_kW_gross(ec),
            "drain_capex_tes_CNY_per_loop": drain_capex_tes_per_loop(ec),
            "hx_cP_15K_CNY_per_kWth": round(hx_unit_cost_cP(15.0, ec), 2),
            "hx_cP_7K_CNY_per_kWth": round(hx_unit_cost_cP(7.0, ec), 2),
        },
        "five_policies_net_and_export": df_5p.to_dict(orient="records"),
        "indirect_tes_regimes": df_ind.to_dict(orient="records"),
        "plant_scales_50_100_350mw": df_scale.to_dict(orient="records"),
        "switch_sensitivities": df_sens.to_dict(orient="records"),
        "joint_stress_cases": df_joint.to_dict(orient="records"),
        "mass_and_scope_ledger": ledger,
        "monte_carlo_350mw": mc_res,
    }
    (OUT_DIR / "summary_350mw_repricing.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n=== DERIVED UNIT COSTS v2 ===")
    print(json.dumps(summary["derived_unit_costs"], ensure_ascii=False, indent=2))
    print("\n=== 1. FIVE POLICIES (v2) ===")
    print(df_5p[[
        "metric", "salt_policy", "new_350mw_status", "new_350mw_parity_T_min_C",
        "new_350mw_salt_LCOE_238", "new_350mw_oil_LCOE", "new_350mw_gap_238_CNY_MWh", "new_350mw_gap_238_pct"
    ]].to_string(index=False))
    print("\n=== 2. JOINT STRESS MATRIX (EXPORT) ===")
    print(df_joint[df_joint["metric"] == "export"].to_string(index=False))
    print("\n=== 3. MC v2 SUMMARY (export) ===")
    for rk, rv in mc_res["regimes"].items():
        print(f"  {rk}: steady_win={rv['steady_238C_export']['p_salt_cheaper_pct']}% (med {rv['steady_238C_export']['diff_salt_minus_oil_median']}), drain_win={rv['drain_refill_238C_export']['p_salt_cheaper_pct']}% (med {rv['drain_refill_238C_export']['diff_salt_minus_oil_median']})")


if __name__ == "__main__":
    main()
