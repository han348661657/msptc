"""8.6 m large-aperture (80 mm & 90 mm receiver) sensitivity and PySAM 350 MW check for Paper A.

Preserves Paper A's matched 5.77 m / PTR70 baseline and quantifies how upgrading to a
commercial 8.6 m collector (with 80 mm or 90 mm molten-salt receivers) shifts specific
freeze-protection electricity, LCOE, and steady-maintenance oil-salt parity temperatures
under both symmetric (8.6 m vs 8.6 m) and asymmetric (8.6 m salt vs 5.77 m oil) pairings.

Usage (repository root):
    python3 -m scripts.run_paper_a_86m_sensitivity
"""
from __future__ import annotations

from copy import deepcopy
import json
from multiprocessing import Pool
from pathlib import Path
import subprocess
import time
import warnings

import pandas as pd
from scipy.optimize import brentq

from msptc.io import load_config
from msptc.paper_a_cost_basis import price_annual_dataframe
from msptc.paper_a_revision import ControlledField, annual
from msptc.weather import load_tmy3
from scripts.run_paper_a_r1_p3_plant import CachedField
from scripts.run_paper_a_revision import field_series, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results/paper_a_energies_r1/p3_plant/aperture_86m_sensitivity.json"
CACHE_DIR = ROOT / "results/paper_a_energies_r1/cache"
WEATHER_PATH = ROOT / "data/CHN_QH_GEERMU_TMY3.csv"
PYSAM_PYTHON = Path("/Users/henry/venvs/pysam/bin/python")
PYSAM_WEATHER = ROOT / "results/paper_a_energies_r1/p3_validation_lit/golmud_sam.csv"
REF_OIL_PKL = CACHE_DIR / "plant_recycle_vp1_390_290_cr320_sm25.pkl"

ELEVATION = 2801.0
SEGMENTS = 16
GUARD_K = 12.0
SALT_HOT_C = 540.0
OIL_HOT_C = 390.0
OIL_MIN_C = 12.0
HOURS_GRID = list(range(13))
MEDIAN_HEADER = {"length_m": 60.0, "U_W_mK": 0.4, "inventory_m3": 3.0}
ROOT_TOL_C = 0.01

KEEP_COLS = [
    "net_MWh", "export_MWh", "import_MWh", "purchase_CNY", "revenue_CNY",
    "storage_kWhth", "rated_thermal_MW", "rated_electric_MW",
    "receiver_heat_MWh", "tank_heat_MWh", "tes_freeze_MWh", "recirc_tes_MWh",
    "pump_MWh", "startup_MWh", "tank_loss_MWh", "charge_MWh", "discharge_MWh",
    "dumped_MWh", "hx_unstored_MWh", "generated_MWh", "cooling_MWh",
    "max_tes_residual_J", "max_field_energy_residual_J",
]


def _geom_defs(cfg_base: dict) -> dict[str, dict]:
    def make(aperture_m, focal_m, sca_length_m, n_sca, d_abs_in_m, d_abs_out_m,
             d_glass_in_m, d_glass_out_m, reflectance, intercept):
        cfg = deepcopy(cfg_base)
        cfg["collector"]["aperture_m"] = float(aperture_m)
        cfg["collector"]["focal_m"] = float(focal_m)
        cfg["collector"]["sca_length_m"] = float(sca_length_m)
        cfg["collector"]["n_sca"] = int(n_sca)
        cfg["receiver"]["d_abs_in_m"] = float(d_abs_in_m)
        cfg["receiver"]["d_abs_out_m"] = float(d_abs_out_m)
        cfg["receiver"]["d_glass_in_m"] = float(d_glass_in_m)
        cfg["receiver"]["d_glass_out_m"] = float(d_glass_out_m)
        cfg["optics"]["reflectance"] = float(reflectance)
        cfg["optics"]["intercept"] = float(intercept)
        cfg["optics"]["intercept_model"] = "fixed"
        return cfg

    return {
        "g577_70_matched": make(5.77, 1.71, 150.0, 4, 0.066, 0.070, 0.114, 0.120, 0.935, 0.920),
        "g860_80_matched": make(8.60, 2.56, 183.0, 4, 0.072, 0.080, 0.1296, 0.135, 0.935, 0.920),
        "g860_90_matched": make(8.60, 2.56, 183.0, 4, 0.082, 0.090, 0.139, 0.145, 0.935, 0.920),
        "g860_80_comm":    make(8.60, 2.56, 183.0, 4, 0.072, 0.080, 0.1296, 0.135, 0.940, 0.966),
        "g860_90_comm":    make(8.60, 2.56, 183.0, 4, 0.082, 0.090, 0.139, 0.145, 0.940, 0.980),
    }


def _load_ctx():
    cfg_base = load_config(str(ROOT / "config/default.json"))
    tmy = load_tmy3(str(WEATHER_PATH))
    site = {**cfg_base["site"], **tmy.site}
    records = [(r.dt_utc, r.dni, r.t_amb_C, r.wind) for r in tmy.records]
    return cfg_base, site, records, _geom_defs(cfg_base)


def _oil_pkl(gtag: str) -> Path:
    if gtag == "g577_70_matched" and REF_OIL_PKL.exists():
        return REF_OIL_PKL
    return CACHE_DIR / f"ap86_recycle_{gtag}_sm25.pkl"


def _seed_oil_worker(gtag: str) -> tuple[str, float, int]:
    pkl = _oil_pkl(gtag)
    if pkl.exists():
        return gtag, 0.0, -1
    t0 = time.perf_counter()
    _, site, records, gdefs = _load_ctx()
    cfg = gdefs[gtag]
    raw_field = ControlledField(cfg, "therminol_vp1", OIL_HOT_C, ELEVATION, segments=SEGMENTS)
    w = field_series(raw_field, records, site, CACHE_DIR / f"ap86_{gtag}_therminol_vp1.npz")
    cf = CachedField(raw_field, w, site)
    rat = raw_field.point(900, 0, 25, 3).Q_W / 2.5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        annual(
            cfg, cf, w, site,
            hours=12, strategy="steady", minimum_C=OIL_MIN_C, guard=GUARD_K,
            tes_supply=False, detailed=False, rated_thermal_W=rat,
            recycle_charge_return=True, solar_multiple=2.5, header=MEDIAN_HEADER,
        )
    cf.save_extra(pkl, 290.0)
    return gtag, round(time.perf_counter() - t0, 1), len(cf._cache)


def _oil_hour_worker(task: tuple[str, str, dict, int]) -> tuple[str, dict]:
    cname, gtag, header, h = task
    _, site, records, gdefs = _load_ctx()
    cfg = gdefs[gtag]
    raw_field = ControlledField(cfg, "therminol_vp1", OIL_HOT_C, ELEVATION, segments=SEGMENTS)
    w = field_series(raw_field, records, site, CACHE_DIR / f"ap86_{gtag}_therminol_vp1.npz")
    cf = CachedField(raw_field, w, site, _oil_pkl(gtag))
    rat = raw_field.point(900, 0, 25, 3).Q_W / 2.5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r, _ = annual(
            cfg, cf, w, site,
            hours=int(h), strategy="steady", minimum_C=OIL_MIN_C, guard=GUARD_K,
            tes_supply=False, detailed=False, rated_thermal_W=rat,
            recycle_charge_return=True, solar_multiple=2.5, header=header,
        )
    assert r["max_tes_residual_J"] < 1e-4
    assert r["max_field_energy_residual_J"] < 1e4
    row = {
        "fluid": "therminol_vp1", "hours": int(h), "strategy": "steady", "SM": 2.5, "aux_frac": 0.10,
        "area_m2": float(raw_field.coll.aperture_m * raw_field.coll.L_total),
    }
    row.update({k: float(r[k]) for k in KEEP_COLS})
    return cname, row


def _eval_salt_worker(task: tuple[str, str, dict, dict[str, dict]]) -> tuple[str, dict]:
    cname, gtag, header, oil_targets = task
    _, site, records, gdefs = _load_ctx()
    cfg = gdefs[gtag]
    raw_field = ControlledField(cfg, "solar_salt", SALT_HOT_C, ELEVATION, segments=SEGMENTS)
    w = field_series(raw_field, records, site, CACHE_DIR / f"ap86_{gtag}_solar_salt.npz")
    cf = CachedField(raw_field, w, site)
    rat = raw_field.point(900, 0, 25, 3).Q_W / 2.5
    area_m2 = float(raw_field.coll.aperture_m * raw_field.coll.L_total)
    cache_tau: dict[float, pd.DataFrame] = {}

    def salt_df_at(tau: float) -> pd.DataFrame:
        key = round(float(tau), 6)
        if key not in cache_tau:
            rows = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                for h in HOURS_GRID:
                    r, _ = annual(
                        cfg, cf, w, site,
                        hours=int(h), strategy="steady", minimum_C=float(tau), guard=GUARD_K,
                        tes_supply=False, detailed=False, rated_thermal_W=rat,
                        recycle_charge_return=False, solar_multiple=2.5, header=header,
                    )
                    assert r["max_tes_residual_J"] < 1e-4
                    assert r["max_field_energy_residual_J"] < 1e4
                    row = {"fluid": "solar_salt", "hours": int(h), "strategy": "steady", "SM": 2.5, "aux_frac": 0.10}
                    row.update({k: float(r[k]) for k in KEEP_COLS})
                    rows.append(row)
            cache_tau[key] = price_annual_dataframe(pd.DataFrame(rows), area_m2=area_m2, plant_scale_MW_gross=350.0)
        return cache_tau[key]

    def best_at(tau: float, metric: str) -> tuple[float, int, pd.Series]:
        df = salt_df_at(tau)
        col = "LCOE_net_eval" if metric == "net" else "LCOE_export_eval"
        idx = int(df[col].idxmin())
        return float(df.loc[idx, col]), int(df.loc[idx, "hours"]), df.loc[idx]

    df238 = salt_df_at(238.0)
    row_6h = df238.loc[df238["hours"] == 6].iloc[0]
    best238_net, best238_net_h, _ = best_at(238.0, "net")
    best238_exp, best238_exp_h, _ = best_at(238.0, "exp")

    parity = {}
    for pair_name, oil_ref in oil_targets.items():
        pair_res = {}
        for metric, oil_key in [("net", "best_lcoe_net"), ("exp", "best_lcoe_exp")]:
            target = float(oil_ref[oil_key])
            g_lo = best_at(90.0, metric)[0] - target
            g_hi = best_at(240.0, metric)[0] - target
            if g_lo == 0.0:
                status, t_star = "ROOT_FOUND", 90.0
            elif g_hi == 0.0:
                status, t_star = "ROOT_FOUND", 240.0
            elif g_lo * g_hi > 0:
                status = "SALT_ALWAYS_CHEAPER" if g_hi < 0 else "OIL_ALWAYS_CHEAPER"
                t_star = None
            else:
                status = "ROOT_FOUND"
                t_star = float(brentq(lambda t: best_at(t, metric)[0] - target, 90.0, 240.0, xtol=ROOT_TOL_C))
            l238 = best238_net if metric == "net" else best238_exp
            l6h = float(row_6h["LCOE_net_eval"]) if metric == "net" else float(row_6h["LCOE_export_eval"])
            pair_res[metric] = {
                "status": status,
                "Tmin_C": t_star,
                "Tg_C": (t_star + GUARD_K) if t_star is not None else None,
                "oil_best_lcoe": target,
                "salt_best238_pct_vs_oil": (l238 / target - 1.0) * 100.0,
                "salt_6h_238_pct_vs_oil": (l6h / target - 1.0) * 100.0,
            }
        parity[pair_name] = pair_res

    fp_mwh = float(row_6h["receiver_heat_MWh"])
    return cname, {
        "area_m2": area_m2,
        "length_m": float(cf.coll.L_total),
        "header": header,
        "salt_6h_lcoe_net": float(row_6h["LCOE_net_eval"]),
        "salt_6h_lcoe_exp": float(row_6h["LCOE_export_eval"]),
        "salt_6h_fp_MWh": fp_mwh,
        "salt_6h_fp_kWh_m2": fp_mwh * 1e3 / area_m2,
        "salt_6h_net_MWh": float(row_6h["net_MWh"]),
        "salt_6h_net_kWh_m2": float(row_6h["net_MWh"]) * 1e3 / area_m2,
        "salt_238_best_net_h": best238_net_h,
        "salt_238_best_lcoe_net": best238_net,
        "salt_238_best_exp_h": best238_exp_h,
        "salt_238_best_lcoe_exp": best238_exp,
        "parity": parity,
    }


def _run_pysam_subprocess() -> dict:
    if not PYSAM_PYTHON.exists() or not PYSAM_WEATHER.exists():
        return {"skipped": True, "reason": "PySAM venv or weather CSV missing"}
    code = r'''
import json, math, PySAM.TroughPhysical as tp

weather_file = %r
deg2rad = 180.0 / math.pi
iam = (1.0, -5.25097e-4 * deg2rad, -2.859621e-5 * deg2rad**2)

def run_case(label, W_ap, L_sca, n_sca, A_sca, focal, row_dist, d2, d3, d4, d5,
             rho, gamma, tracking, dirt_hce, shadowing, m_min, m_max, d_loss):
    m = tp.default("PhysicalTroughSingleOwner")
    m.Weather.file_name = weather_file
    m.SolarField.Fluid = 18
    m.TES.store_fluid = 18
    m.SolarField.T_loop_in_des = 290.0
    m.SolarField.T_loop_out = 540.0
    m.SolarField.T_fp = 250.0
    m.SolarField.I_bn_des = 900.0
    m.Controller.use_solar_mult_or_aperture_area = 0
    m.Controller.specified_solar_multiple = 2.5
    m.Powerblock.P_ref = 350.0
    m.Powerblock.eta_ref = 0.4401
    m.Powerblock.CT = 2
    m.TES.tshours = 6.0
    m.TES.cold_tank_Thtr = 250.0
    m.TES.hot_tank_Thtr = 290.0
    m.Controller.T_tank_hot_inlet_min = 400.0
    m.TES.tes_pb_T_charge_min = 381.0

    m.SolarField.W_aperture = (W_ap,) * 4
    m.SolarField.L_SCA = (L_sca,) * 4
    col_per = 12.0 if abs(W_ap - 5.77) < 0.05 else 10.0
    m.SolarField.ColperSCA = (col_per,) * 4
    m.SolarField.L_aperture = (L_sca / col_per,) * 4
    m.SolarField.A_aperture = (A_sca,) * 4
    m.SolarField.Ave_Focal_Length = (focal,) * 4
    m.SolarField.Distance_SCA = (0.0 if abs(W_ap - 5.77) < 0.05 else 1.0,) * 4
    ctrl = [float(n_sca)]
    for i in range(n_sca):
        ctrl.extend([1.0, 1.0, float(n_sca - i)])
    m.Controller.trough_loop_control = tuple(ctrl)
    m.SolarField.Row_Distance = row_dist

    m.SolarField.Rho_mirror_clean = (rho,) * 4
    m.SolarField.GeomEffects = (gamma,) * 4
    m.SolarField.TrackingError = (tracking,) * 4
    m.SolarField.Error = (1.0,) * 4
    m.SolarField.Dirt_mirror = (0.95,) * 4
    m.SolarField.Dirt_HCE = ((dirt_hce,) * 4,) * 4
    m.SolarField.Tau_envelope = ((0.96,) * 4,) * 4
    m.SolarField.alpha_abs = ((0.955,) * 4,) * 4
    m.SolarField.D_2 = ((d2,) * 4,) * 4
    m.SolarField.D_3 = ((d3,) * 4,) * 4
    m.SolarField.D_4 = ((d4,) * 4,) * 4
    m.SolarField.D_5 = ((d5,) * 4,) * 4
    m.SolarField.EPSILON_4 = ((0.89,) * 4,) * 4
    m.SolarField.HCE_FieldFrac = ((1.0, 0.0, 0.0, 0.0),) * 4
    m.SolarField.Shadowing = ((shadowing,) * 4,) * 4
    m.SolarField.IAM_matrix = (iam, iam, iam, iam)
    m.SolarField.m_dot_htfmin = m_min
    m.SolarField.m_dot_htfmax = m_max
    m.SolarField.Design_loss = ((d_loss, 1500.0, 1800.0, 0.0),) * 4

    m.execute(0)
    o = m.Outputs
    A = float(o.total_aperture)
    return {
        "label": label,
        "W_aperture_m": W_ap,
        "D3_mm": round(d3 * 1000.0, 1),
        "n_sca": n_sca,
        "L_sca_m": L_sca,
        "A_sca_m2": A_sca,
        "nLoops": int(o.nLoops),
        "SM_actual": float(o.solar_mult),
        "total_aperture_m2": A,
        "net_kWhe_m2": float(o.annual_energy) / A,
        "field_fp_kWh_m2": float(o.annual_field_freeze_protection) / A,
        "rec_loss_kWh_m2": sum(o.q_dot_rec_thermal_loss) * 1e3 / A,
        "pipe_loss_kWh_m2": sum(o.q_dot_piping_loss) * 1e3 / A,
    }

out = run_case(*%s)
print(json.dumps(out))
'''
    specs = [
        ("pysam_577_70_4sca_matched", 5.77, 150.0, 4, 865.5, 1.71, 15.0, 0.066, 0.070, 0.114, 0.120, 0.935, 0.920, 1.00, 1.00, 1.000, 1.0, 12.0, 190.0),
        ("pysam_860_80_4sca_matched", 8.60, 183.0, 4, 1492.5, 2.56, 23.0, 0.072, 0.080, 0.1296, 0.135, 0.935, 0.920, 1.00, 1.00, 1.000, 2.0, 25.0, 230.0),
        ("pysam_860_80_6sca_matched", 8.60, 183.0, 6, 1492.5, 2.56, 23.0, 0.072, 0.080, 0.1296, 0.135, 0.935, 0.920, 1.00, 1.00, 1.000, 3.0, 35.0, 210.0),
        ("pysam_860_90_4sca_matched", 8.60, 183.0, 4, 1492.5, 2.56, 23.0, 0.084, 0.090, 0.1390, 0.145, 0.935, 0.920, 1.00, 1.00, 1.000, 2.0, 25.0, 250.0),
        ("pysam_860_80_4sca_comm",    8.60, 183.0, 4, 1492.5, 2.56, 23.0, 0.072, 0.080, 0.1296, 0.135, 0.940, 0.966, 0.99, 0.98, 0.962, 2.0, 25.0, 230.0),
        ("pysam_860_80_6sca_comm",    8.60, 183.0, 6, 1492.5, 2.56, 23.0, 0.072, 0.080, 0.1296, 0.135, 0.940, 0.966, 0.99, 0.98, 0.962, 2.0, 25.0, 230.0),
        ("pysam_860_90_4sca_comm",    8.60, 183.0, 4, 1492.5, 2.56, 23.0, 0.084, 0.090, 0.1390, 0.145, 0.940, 0.980, 0.99, 0.98, 0.962, 2.0, 25.0, 250.0),
    ]
    out = {}
    for s in specs:
        res = subprocess.run(
            [str(PYSAM_PYTHON), "-c", code % ("results/paper_a_energies_r1/p3_validation_lit/golmud_sam.csv", repr(s))],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        v = json.loads(res.stdout.strip().splitlines()[-1])
        out[s[0]] = v
        print(
            f"[PySAM] {s[0]:28s}: nLoops={v['nLoops']}, net={v['net_kWhe_m2']:.2f} kWh_e/m2, "
            f"fp={v['field_fp_kWh_m2']:.2f} kWh/m2, rec_loss={v['rec_loss_kWh_m2']:.2f} kWh/m2",
            flush=True,
        )
    return out


def run_all() -> dict:
    t0 = time.perf_counter()
    _, site, records, gdefs = _load_ctx()

    # Step 1: ensure 8760h .npz caches (already fast if present)
    for gtag, cfg in gdefs.items():
        for fluid, hot in [("solar_salt", SALT_HOT_C), ("therminol_vp1", OIL_HOT_C)]:
            rf = ControlledField(cfg, fluid, hot, ELEVATION, segments=SEGMENTS)
            field_series(rf, records, site, CACHE_DIR / f"ap86_{gtag}_{fluid}.npz")

    # Step 2: seed oil recycle caches in parallel (h=12)
    gtags_oil = list(gdefs.keys())
    print("[Step 2] Seeding oil recycle .pkl caches...", flush=True)
    with Pool(processes=5) as pool:
        for gtag, dt_s, n_ent in pool.imap_unordered(_seed_oil_worker, gtags_oil):
            print(f"  seed {gtag}: dt={dt_s}s, entries={n_ent}", flush=True)

    area_86 = 8.60 * 183.0 * 4.0
    const_hdr = {
        "length_m": MEDIAN_HEADER["length_m"] * (area_86 / 3462.0),
        "U_W_mK": MEDIAN_HEADER["U_W_mK"],
        "inventory_m3": MEDIAN_HEADER["inventory_m3"] * (area_86 / 3462.0),
    }

    case_defs = [
        ("ref_577_70", "g577_70_matched", MEDIAN_HEADER),
        ("ap86_80_matched_opt", "g860_80_matched", MEDIAN_HEADER),
        ("ap86_80_matched_opt_const_hdr", "g860_80_matched", const_hdr),
        ("ap86_90_matched_opt", "g860_90_matched", MEDIAN_HEADER),
        ("ap86_80_comm_opt", "g860_80_comm", MEDIAN_HEADER),
        ("ap86_90_comm_opt", "g860_90_comm", MEDIAN_HEADER),
    ]

    # Cache annual physical rows so the oil curves can be priced for each finance case.
    oil_cache_json = CACHE_DIR / "ap86_oil_physical_curves.json"
    if oil_cache_json.exists():
        oil_grouped = json.loads(oil_cache_json.read_text(encoding="utf-8"))
        print(f"[Step 3] Loaded cached oil physical curves from {oil_cache_json}", flush=True)
    else:
        oil_tasks = [(cname, gtag, hdr, h) for cname, gtag, hdr in case_defs for h in HOURS_GRID]
        print(f"[Step 3] Running {len(oil_tasks)} oil annual tasks (workers=6)...", flush=True)
        oil_grouped = {cname: [] for cname, _, _ in case_defs}
        t_oil = time.perf_counter()
        with Pool(processes=6) as pool:
            for done, (cname, row) in enumerate(pool.imap_unordered(_oil_hour_worker, oil_tasks), 1):
                oil_grouped[cname].append(row)
                if done % 13 == 0 or done == len(oil_tasks):
                    print(f"  oil progress: {done}/{len(oil_tasks)} ({time.perf_counter()-t_oil:.1f}s)", flush=True)
        write_json(oil_cache_json, oil_grouped)

    oil_curves = {}
    for cname, _, _ in case_defs:
        df_raw = pd.DataFrame(sorted(oil_grouped[cname], key=lambda r: r["hours"]))
        a_m2 = float(df_raw["area_m2"].iloc[0])
        df = price_annual_dataframe(df_raw, area_m2=a_m2, plant_scale_MW_gross=350.0)
        idx_net = int(df["LCOE_net_eval"].idxmin())
        idx_exp = int(df["LCOE_export_eval"].idxmin())
        oil_curves[cname] = {
            "area_m2": a_m2,
            "best_h_net": int(df.loc[idx_net, "hours"]),
            "best_lcoe_net": float(df.loc[idx_net, "LCOE_net_eval"]),
            "best_h_exp": int(df.loc[idx_exp, "hours"]),
            "best_lcoe_exp": float(df.loc[idx_exp, "LCOE_export_eval"]),
            "3h_fp_MWh": float(df.loc[df["hours"] == 3, "receiver_heat_MWh"].iloc[0]),
        }

    # Step 4: evaluate all 6 salt + parity cases in parallel across 6 workers
    oil_ref_577 = oil_curves["ref_577_70"]
    salt_tasks = []
    for cname, gtag, hdr in case_defs:
        targets = {"symmetric": oil_curves[cname]}
        if cname != "ref_577_70":
            targets["asymmetric_vs_577_oil"] = oil_ref_577
        salt_tasks.append((cname, gtag, hdr, targets))

    print(f"[Step 4] Solving salt parity across {len(salt_tasks)} cases (workers=6)...", flush=True)
    msptc_cases = {}
    with Pool(processes=6) as pool:
        for cname, res in pool.imap_unordered(_eval_salt_worker, salt_tasks):
            res["oil_matched"] = oil_curves[cname]
            msptc_cases[cname] = res
            print(
                f"[msptc] {cname:30s}: A={res['area_m2']:.1f} m2, fp={res['salt_6h_fp_kWh_m2']:.2f} kWh/m2, "
                f"salt_6h={res['salt_6h_lcoe_net']:.2f}/{res['salt_6h_lcoe_exp']:.2f}, "
                f"sym_oil={oil_curves[cname]['best_lcoe_net']:.2f}/{oil_curves[cname]['best_lcoe_exp']:.2f}, "
                f"sym_Tmin={res['parity']['symmetric']['net']['Tmin_C']}/{res['parity']['symmetric']['exp']['Tmin_C']}",
                flush=True,
            )

    # Order deterministically
    msptc_cases = {cname: msptc_cases[cname] for cname, _, _ in case_defs}

    print("[Step 5] Running PySAM 7.1.1 350 MW cross-check...", flush=True)
    pysam_res = _run_pysam_subprocess()
    if not pysam_res.get("skipped"):
        for k, v in pysam_res.items():
            print(
                f"[PySAM] {k:28s}: nLoops={v['nLoops']}, net={v['net_kWhe_m2']:.2f} kWh_e/m2, "
                f"fp={v['field_fp_kWh_m2']:.2f} kWh/m2, rec_loss={v['rec_loss_kWh_m2']:.2f} kWh/m2",
                flush=True,
            )

    payload = {
        "cost_basis": "350 MW v2",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "msptc_cases": msptc_cases,
        "pysam_350mw": pysam_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUT_JSON, payload)
    print(f"Wrote {OUT_JSON} in {payload['elapsed_s']}s")
    return payload


if __name__ == "__main__":
    run_all()
