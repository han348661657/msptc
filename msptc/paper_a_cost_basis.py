"""Single-source 2025-2026 China 350 MW v2 component-built cost basis for Paper A."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from msptc.economics import crf
from msptc.htf import SolarSalt

ROOT = Path(__file__).resolve().parents[1]
COST_CONFIG_PATH = ROOT / "config" / "paper_a_350mw.json"
R2_CONFIG_PATH = COST_CONFIG_PATH  # Backward-compatible alias for existing callers
AREA_LOOP_M2 = 3462.0

_SALT = SolarSalt()


def _salt_enthalpy(T_hot_C: float, T_cold_C: float) -> float:
    return 1443.0 * (float(T_hot_C) - float(T_cold_C)) + 0.086 * (float(T_hot_C) ** 2 - float(T_cold_C) ** 2)


def usable_salt_kg_per_kWhth(T_hot_C: float, T_cold_C: float) -> float:
    return 3.6e6 / _salt_enthalpy(T_hot_C, T_cold_C)


def salt_melted_price(basis: dict[str, Any] | None = None) -> float:
    b = _RAW_CONFIG["economics"] if basis is None else basis
    return float(b["salt_raw_CNY_per_kg"]) + float(b["salt_melting_CNY_per_kg"])


def direct_tes_unit_cost(
    T_hot_C: float = 540.0,
    T_cold_C: float = 290.0,
    salt_price_melted: float | None = None,
    basis: dict[str, Any] | None = None,
) -> float:
    """Component-built direct two-tank TES unit cost (CNY/kWh_th, incl. tank heel)."""
    b = _RAW_CONFIG["economics"] if basis is None else basis
    p_salt = salt_melted_price(b) if salt_price_melted is None else float(salt_price_melted)
    m_usable = usable_salt_kg_per_kWhth(T_hot_C, T_cold_C)
    heel = float(b.get("tes_salt_heel_frac", 0.08))
    return float(m_usable * (1.0 + heel) * p_salt + float(b["direct_tes_non_salt_CNY_per_kWhth"]))


def indirect_tes_unit_cost(
    store_hot_C: float,
    store_cold_C: float,
    salt_price_melted: float | None = None,
    basis: dict[str, Any] | None = None,
) -> float:
    """Component-built indirect two-tank TES unit cost (CNY/kWh_th, excl. oil-salt HX, incl. 8% heel)."""
    b = _RAW_CONFIG["economics"] if basis is None else basis
    p_salt = salt_melted_price(b) if salt_price_melted is None else float(salt_price_melted)
    m_usable = usable_salt_kg_per_kWhth(float(store_hot_C), float(store_cold_C))
    heel = float(b.get("tes_salt_heel_frac", 0.08))
    c_tank = float(b["indirect_tes_non_salt_intercept_CNY_per_kWhth"]) + float(b["indirect_tes_non_salt_slope_CNY_per_kg"]) * m_usable
    return float(m_usable * (1.0 + heel) * p_salt + c_tank)


def hx_unit_cost_cP(
    approach_K: float = 15.0,
    c_p_ref: float | None = None,
    alpha: float | None = None,
    peak_mult: float | None = None,
    basis: dict[str, Any] | None = None,
) -> float:
    """LMTD-linked oil-salt heat-exchanger unit cost (CNY/kW_th)."""
    b = _RAW_CONFIG["economics"] if basis is None else basis
    c_ref = float(b["oil_salt_hx_cP_ref_CNY_per_kWth"] if c_p_ref is None else c_p_ref)
    dt_ref = float(b.get("oil_salt_hx_ref_approach_K", 15.0))
    alp = float(b.get("oil_salt_hx_lmtd_alpha", 0.75) if alpha is None else alpha)
    pm = float(b.get("oil_salt_hx_peak_load_mult", 1.0) if peak_mult is None else peak_mult)
    return float(c_ref * ((dt_ref / max(float(approach_K), 1e-6)) ** alp) * pm)


def powerblock_total_CNY_per_kW_gross(basis: dict[str, Any] | None = None) -> float:
    b = _RAW_CONFIG["economics"] if basis is None else basis
    return float(
        float(b["sgs_CNY_per_kW_gross"])
        + float(b["powerblock_core_excl_sgs_CNY_per_kW_gross"])
        + float(b["plant_prod_bop_CNY_per_kW_gross"])
    )


def f_htf_share(
    plant_scale_MW_gross: float = 350.0,
    rule: dict[str, Any] | None = None,
) -> float:
    """Capacity-scaling HTF equipment & installation share (oil trough only)."""
    rl = _RAW_CONFIG["htf_system_rule"] if rule is None else rule
    p_low = float(rl["ref_power_MW_low"])
    s_low = float(rl["ref_share_low"])
    p_high = float(rl["ref_power_MW_high"])
    s_high = float(rl["ref_share_high"])
    beta = math.log(s_low / s_high) / math.log(p_high / p_low)
    raw = s_low * ((float(plant_scale_MW_gross) / p_low) ** (-beta))
    return float(min(max(raw, float(rl["clamp_min"])), float(rl["clamp_max"])))


def htf_reference_loop_capex(
    oil_r_th_MW: float = 0.8979934037354232,
    oil_p_gross_MW: float = 0.3316559751999616,
    plant_scale_MW_gross: float = 350.0,
    basis: dict[str, Any] | None = None,
    rule: dict[str, Any] | None = None,
    c_P_hx: float | None = None,
    pb_sgs_per_MW_gross: float | None = None,
    field_cost_oil: float | None = None,
    c_tes_oil: float | None = None,
    indirect_frac: float | None = None,
    f_htf_override: float | None = None,
    fixed_cost_CNY: float | None = None,
    area_m2: float = AREA_LOOP_M2,
) -> float:
    """Reference-anchored constant HTF-island CAPEX per oil loop (anchored at H_ref=3 h, 375/305 C, 15 K)."""
    b = RECONSTRUCTED_COST_BASIS if basis is None else basis
    rl = _RAW_CONFIG["htf_system_rule"] if rule is None else rule
    h_ref = float(rl.get("reference_anchor_hours", 3.0))
    f_htf = f_htf_share(plant_scale_MW_gross, rl) if f_htf_override is None else float(f_htf_override)
    ind_f = float(b["plant_indirect_other_reserve_frac"] if indirect_frac is None else indirect_frac)

    f_oil = float(b["field_cost_per_m2"] if field_cost_oil is None else field_cost_oil) + float(b.get("htf_oil_inventory_addon_CNY_per_m2", 0.0))
    pb_g = float(b["powerblock_total_CNY_per_MW_gross"] if pb_sgs_per_MW_gross is None else pb_sgs_per_MW_gross)
    c_tes_o = indirect_tes_unit_cost(375.0, 305.0, basis=b) if c_tes_oil is None else float(c_tes_oil)
    cp = float(b["oil_salt_hx_cP_ref_CNY_per_kWth"] if c_P_hx is None else c_P_hx)

    sm = float(b.get("solar_multiple_ref", 2.5))
    sto_ref = h_ref * float(oil_r_th_MW) * 1000.0
    c_hx_ref = cp * max(sm - 1.0, 0.0) * float(oil_r_th_MW) * 1000.0 if h_ref > 0.0 else 0.0
    c_dir_ref = f_oil * float(area_m2) + pb_g * float(oil_p_gross_MW) + c_tes_o * sto_ref + c_hx_ref

    fx = float(b.get("fixed_cost_CNY", 0.0) if fixed_cost_CNY is None else fixed_cost_CNY)
    ref_n_loops = max(round(float(plant_scale_MW_gross) / max(float(oil_p_gross_MW), 1e-6)), 1.0)
    c_excl_ref = c_dir_ref * (1.0 + ind_f) + fx / ref_n_loops
    return float((f_htf / max(1.0 - f_htf, 1e-9)) * c_excl_ref)


def load_reconstructed_cost_basis() -> dict[str, Any]:
    with COST_CONFIG_PATH.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    ec = dict(raw["economics"])
    # Dynamically derived convenience mirrors kept synced with component inputs
    ec["salt_melted_CNY_per_kg"] = round(salt_melted_price(ec), 6)
    ec["direct_tes_cost_per_kWhth"] = round(direct_tes_unit_cost(basis=ec), 6)
    ec["indirect_tes_cost_per_kWhth_375_305"] = round(indirect_tes_unit_cost(375.0, 305.0, basis=ec), 6)
    ec["indirect_tes_cost_per_kWhth_383_297"] = round(indirect_tes_unit_cost(383.0, 297.0, basis=ec), 6)
    ec["indirect_tes_cost_per_kWhth_386_292"] = round(indirect_tes_unit_cost(386.0, 292.0, basis=ec), 6)
    ec["oil_salt_hx_cP_CNY_per_kWth"] = float(ec["oil_salt_hx_cP_ref_CNY_per_kWth"])
    ec["powerblock_excl_sgs_CNY_per_kW_gross"] = float(
        float(ec["powerblock_core_excl_sgs_CNY_per_kW_gross"]) + float(ec["plant_prod_bop_CNY_per_kW_gross"])
    )
    ec["powerblock_total_CNY_per_kW_gross"] = powerblock_total_CNY_per_kW_gross(ec)
    ec["powerblock_total_CNY_per_MW_gross"] = ec["powerblock_total_CNY_per_kW_gross"] * 1000.0
    ec["drain_capex_tes_CNY_per_loop"] = float(
        float(ec["drain_cold_tank_vol_m3_per_loop"]) * float(ec["drain_cold_tank_unit_CNY_per_m3"])
        + float(ec["drain_valves_purge_CNY_per_loop"])
        + float(ec["drain_dedicated_pump_header_CNY_per_loop"])
    )
    ec["opex_frac"] = float(ec["opex_frac_salt"])
    raw["economics"] = ec
    return raw


_RAW_CONFIG: dict[str, Any] = load_reconstructed_cost_basis()
RECONSTRUCTED_COST_BASIS: dict[str, Any] = _RAW_CONFIG["economics"]
HTF_SYSTEM_RULE: dict[str, Any] = _RAW_CONFIG["htf_system_rule"]
R2_MC_CONFIG: dict[str, Any] = _RAW_CONFIG["monte_carlo"]


def powerblock_capex_gross(
    rated_electric_net_MW: float,
    aux_frac: float = 0.10,
    pb_sgs_per_MW_gross: float = RECONSTRUCTED_COST_BASIS["powerblock_total_CNY_per_MW_gross"],
) -> float:
    """Power-block + SGS + production BOP CAPEX priced on generator rated gross electric power (CNY)."""
    p_gross_MW = float(rated_electric_net_MW) / max(1.0 - float(aux_frac), 1e-6)
    return p_gross_MW * float(pb_sgs_per_MW_gross)


def drain_refill_incremental_capex_per_loop(
    hours: float | int,
    cfg: dict[str, Any] | None = None,
) -> float:
    """Incremental CAPEX per loop for nightly drain-and-refill (CNY/loop)."""
    basis = RECONSTRUCTED_COST_BASIS if cfg is None else cfg
    if float(hours) > 0.0:
        if "drain_capex_tes_CNY_per_loop" in basis:
            return float(basis["drain_capex_tes_CNY_per_loop"])
        return float(
            float(basis["drain_cold_tank_vol_m3_per_loop"]) * float(basis["drain_cold_tank_unit_CNY_per_m3"])
            + float(basis["drain_valves_purge_CNY_per_loop"])
            + float(basis.get("drain_dedicated_pump_header_CNY_per_loop", 0.0))
        )
    return float(basis["drain_capex_0h_CNY_per_loop"])


def price_annual_dataframe(
    df: pd.DataFrame,
    basis: dict[str, Any] | None = None,
    *,
    c_P_hx: float | None = None,
    hx_mode: str = "power",
    c_tes_salt_override: float | None = None,
    c_tes_oil_override: float | None = None,
    field_cost_salt: float | None = None,
    field_cost_oil: float | None = None,
    pb_sgs_per_MW_gross: float | None = None,
    om_salt: float | None = None,
    om_oil: float | None = None,
    discount_rate: float | None = None,
    lifetime_years: int | None = None,
    fixed_cost_CNY: float = 0.0,
    n_loops: float = 1.0,
    area_m2: float = AREA_LOOP_M2,
    drain_capex_tes_per_loop: float | None = None,
    drain_capex_0h_per_loop: float | None = None,
    indirect_frac_override: float | None = None,
    plant_scale_MW_gross: float | None = None,
    use_lmtd_hx: bool = True,
) -> pd.DataFrame:
    """Price any annual simulation DataFrame consistently under the 350 MW v2 cost basis."""
    b = RECONSTRUCTED_COST_BASIS if basis is None else basis
    r = float(b["discount_rate"] if discount_rate is None else discount_rate)
    n = int(b["lifetime_years"] if lifetime_years is None else lifetime_years)
    c_crf = crf(r, n)
    om_s_val = float(b.get("opex_frac_salt", b["opex_frac"]) if om_salt is None else om_salt)
    om_o_val = float(b.get("opex_frac_oil", b["opex_frac"]) if om_oil is None else om_oil)
    a_salt = c_crf + om_s_val
    a_oil = c_crf + om_o_val

    f_salt = float(b["field_cost_per_m2"] if field_cost_salt is None else field_cost_salt)
    f_oil = float(b["field_cost_per_m2"] if field_cost_oil is None else field_cost_oil) + float(b.get("htf_oil_inventory_addon_CNY_per_m2", 0.0))
    pb_g = float(b["powerblock_total_CNY_per_MW_gross"] if pb_sgs_per_MW_gross is None else pb_sgs_per_MW_gross)
    cp_ref = float(b.get("oil_salt_hx_cP_ref_CNY_per_kWth", b["oil_salt_hx_cP_CNY_per_kWth"]) if c_P_hx is None else c_P_hx)

    out = df.copy()
    is_oil = out["fluid"].astype(str) == "therminol_vp1"
    hours = out["hours"].astype(float).to_numpy()
    sm = out["SM"].astype(float).to_numpy() if "SM" in out.columns else np.full(len(out), float(b.get("solar_multiple_ref", 2.5)))
    aux = out["aux_frac"].fillna(0.10).astype(float).to_numpy() if "aux_frac" in out.columns else np.full(len(out), 0.10)
    p_net_mw = out["rated_electric_MW"].astype(float).to_numpy()
    p_gross_mw = p_net_mw / np.maximum(1.0 - aux, 1e-6)
    r_th_mw = out["rated_thermal_MW"].astype(float).to_numpy()
    sto_kwhth = out["storage_kWhth"].astype(float).to_numpy()

    c_tes = np.empty(len(out), dtype=np.float64)
    c_p_vec = np.empty(len(out), dtype=np.float64)
    has_store = ("store_hot_C" in out.columns) and ("store_cold_C" in out.columns)
    has_app = "approach_K" in out.columns
    for i, row in enumerate(out.itertuples(index=False)):
        if is_oil.iloc[i]:
            if c_tes_oil_override is not None:
                c_tes[i] = float(c_tes_oil_override)
            elif has_store:
                c_tes[i] = indirect_tes_unit_cost(float(row.store_hot_C), float(row.store_cold_C), basis=b)
            else:
                c_tes[i] = indirect_tes_unit_cost(375.0, 305.0, basis=b)
            app = float(row.approach_K) if (use_lmtd_hx and has_app) else float(b.get("oil_salt_hx_ref_approach_K", 15.0))
            c_p_vec[i] = hx_unit_cost_cP(app, c_p_ref=cp_ref, basis=b) if use_lmtd_hx else cp_ref
        else:
            c_tes[i] = float(direct_tes_unit_cost(basis=b) if c_tes_salt_override is None else c_tes_salt_override)
            c_p_vec[i] = 0.0

    hx_loop = np.zeros(len(out), dtype=np.float64)
    if hx_mode == "power":
        hx_loop = np.where(is_oil.to_numpy() & (hours > 0.0), c_p_vec * np.maximum(sm - 1.0, 0.0) * r_th_mw * 1000.0, 0.0)
    elif hx_mode == "capacity":
        hx_loop = np.where(is_oil.to_numpy(), 140.0 * sto_kwhth, 0.0)

    strat = out["strategy"].astype(str).to_numpy() if "strategy" in out.columns else np.array(["steady"] * len(out))
    d_tes = float(drain_refill_incremental_capex_per_loop(6, b) if drain_capex_tes_per_loop is None else drain_capex_tes_per_loop)
    d_0h = float(b["drain_capex_0h_CNY_per_loop"] if drain_capex_0h_per_loop is None else drain_capex_0h_per_loop)
    drain_loop = np.where(strat == "drain_refill", np.where(hours > 0.0, d_tes, d_0h), 0.0)

    f_cost = np.where(is_oil.to_numpy(), f_oil, f_salt)
    a_vec = np.where(is_oil.to_numpy(), a_oil, a_salt)

    ind_f = float(b["plant_indirect_other_reserve_frac"] if indirect_frac_override is None else indirect_frac_override)
    scale_mw = float(b["reference_plant_scale_MW_gross"] if plant_scale_MW_gross is None else plant_scale_MW_gross)

    # Reference-anchored constant HTF-island CAPEX per oil loop (based on H_ref=3 h, 375/305 C, 15 K)
    oil_rows = out[is_oil]
    if len(oil_rows) > 0:
        o_rth0 = float(oil_rows["rated_thermal_MW"].iloc[0])
        o_aux0 = float(oil_rows["aux_frac"].fillna(0.10).iloc[0]) if "aux_frac" in oil_rows.columns else 0.10
        o_pg0 = float(oil_rows["rated_electric_MW"].iloc[0]) / max(1.0 - o_aux0, 1e-6)
        c_htf_oil_const = htf_reference_loop_capex(
            oil_r_th_MW=o_rth0,
            oil_p_gross_MW=o_pg0,
            plant_scale_MW_gross=scale_mw,
            basis=b,
            c_P_hx=cp_ref,
            pb_sgs_per_MW_gross=pb_g,
            field_cost_oil=float(b["field_cost_per_m2"] if field_cost_oil is None else field_cost_oil),
            c_tes_oil=c_tes_oil_override,
            indirect_frac=ind_f,
            area_m2=area_m2,
        )
    else:
        c_htf_oil_const = 0.0

    capex_direct_loop = f_cost * area_m2 + pb_g * p_gross_mw + c_tes * sto_kwhth + hx_loop + drain_loop
    capex_excl_htf_loop = capex_direct_loop * (1.0 + ind_f)
    htf_loop = np.where(is_oil.to_numpy(), c_htf_oil_const, 0.0)
    capex_loop = capex_excl_htf_loop + htf_loop

    capex_total = capex_loop * float(n_loops) + float(fixed_cost_CNY)
    annual_cost = a_vec * capex_total

    net_mwh = out["net_MWh"].astype(float).to_numpy() * float(n_loops)
    exp_mwh = out["export_MWh"].astype(float).to_numpy() * float(n_loops)
    purch = out["purchase_CNY"].astype(float).to_numpy() * float(n_loops)

    out["P_gross_MW_loop"] = p_gross_mw
    out["CAPEX_eval_CNY"] = capex_total
    out["annual_cost_eval_CNY"] = annual_cost
    out["LCOE_net_eval"] = np.where(net_mwh > 0.0, annual_cost / net_mwh, np.inf)
    out["LCOE_export_eval"] = np.where(exp_mwh > 0.0, (annual_cost + purch) / exp_mwh, np.inf)
    return out
