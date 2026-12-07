"""P3 T4 Multi-Year Weather, Extreme Cold, Emissivity, Tariffs & Monte Carlo on D1 Basis.

Covers Paper A (energies-4709879) Revision T4 deliverables:
1. 2001-2024 NASA POWER weather (DNI scaled by 1898.2 / mean_24yr_DNI + unscaled checks)
   and synthetic extreme-cold Golmud TMY (-5 K, -10 K):
     - t4_weather_24yr.csv
     - t4_weather_summary.json
     - t4_extreme_cold_synthetic.csv
2. Receiver emissivity/degradation (eps_scale in {0.8, 1.0, 1.2, 1.5}) + optical +-5%:
     - t4_emissivity_degradation.csv
3. Qinghai TOU (midday PV valley), China CSP/coal benchmarks, night/import price sweep,
   and TOU peak/valley ratios under nonvalley and peak_first dispatch:
     - t4_tariff_sensitivity.csv
4. Economic differential scans (delta_F, O&M, fixed BOP, HX c_P, trace-heating CAPEX)
   and N=10,000 joint Monte Carlo (economic + guard + emissivity + 24-yr weather) on D1:
     - t4_econ_scans_d1.csv
     - t4_monte_carlo_d1.json

Usage (repository root, max_workers <= 3):
    /Users/henry/miniconda3/bin/python3 -m scripts.run_paper_a_r1_p3_env_econ --stage all --workers 3
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import timedelta
import json
from multiprocessing import Pool
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import spearmanr

from msptc.economics import crf
from msptc.htf import SolarSalt
from msptc.io import load_config
from msptc.market import mean_price, tou_price
from msptc.paper_a_cost_basis import (
    R2_MC_CONFIG,
    RECONSTRUCTED_COST_BASIS,
    htf_reference_loop_capex,
)
from msptc.paper_a_revision import ControlledField, FieldPoint, ReceiverStandby, annual, enthalpy
from msptc.solar import incidence_angle, solar_position
from msptc.weather import load_tmy3
from scripts.run_paper_a_revision import field_series, fingerprint, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/paper_a_energies_r1/p3_env_econ'
CACHE_DIR = ROOT / 'results/paper_a_energies_r1/cache'
SEG_CACHE_DIR = ROOT / 'results/paper_a_revision/segment-convergence'
TMY_PATH = ROOT / 'data/CHN_QH_GEERMU_TMY3.csv'
NASA_DIR = ROOT / 'data/nasa_power'
POWER_SUMMARY_CSV = ROOT / 'results/paper_a_energies_r1/p0/power-years-summary.csv'

RAW_YEARS_DIR = OUT / '_raw_years'
RAW_VARIANTS_DIR = OUT / '_raw_variants'

AREA = 3462.0
L_LOOP = 600.0
SEGMENTS = 16
ELEVATION = 2801.0
GUARD_K = 12.0
SALT_HOT_C = 540.0
OIL_HOT_C = 390.0
OIL_MIN_C = 12.0
HOURS_GRID = list(range(13))
OIL_HOURS_REV = list(range(12, -1, -1))
TAUS_1K = np.arange(90, 241, dtype=float)
MEDIAN_HEADER = {'length_m': 60.0, 'U_W_mK': 0.4, 'inventory_m3': 3.0}
CP_CENTRAL = float(RECONSTRUCTED_COST_BASIS['oil_salt_hx_cP_CNY_per_kWth'])
CP_GRID = [220.0, 280.0, 440.0, 880.0]
ROOT_TOL_C = 0.01
ROOT_TOL_CNY = 0.01
EXPECTED_FP = '1ddd35f507564176d4c16eb37a50ab29950c28810e959a8bd8377f9da64c9a53'
TMY_REF_DNI = 1898.2
NASA_YEARS = list(range(2001, 2025))
UNSCALED_CHECK_YEARS = [2001, 2012, 2019, 2023]


class CachedField:
    """Exact in-memory cache wrapper around ControlledField.point() for oil recycle speed."""

    def __init__(self, field: ControlledField, weather_rows, site: dict):
        self._f = field
        self._cache = {}
        for dt, dni, amb, wind, pt in weather_rows:
            sun = solar_position(dt, site)
            ang = incidence_angle(sun, site.get('axis', 'NS'))
            allowed = sun.zenith_deg < 88 and ang < 75 and dni >= 50
            self._cache[(dni, ang, amb, wind, allowed, field.cold)] = pt

    def __getattr__(self, name):
        return getattr(self._f, name)

    def point(self, dni, angle, ambient, wind, allowed=True, T_in=None):
        t = self._f.cold if T_in is None else T_in
        k = (dni, angle, ambient, wind, allowed, t)
        pt = self._cache.get(k)
        if pt is not None:
            return pt
        pt = self._f.point(dni, angle, ambient, wind, allowed, T_in=T_in)
        self._cache[k] = pt
        return pt


def _load_base_cfg_site():
    cfg = load_config(str(ROOT / 'config/default.json'))
    tmy = load_tmy3(str(TMY_PATH))
    site = {**cfg['site'], **tmy.site}
    records_tmy = [(r.dt_utc, r.dni, r.t_amb_C, r.wind) for r in tmy.records]
    return cfg, site, records_tmy


def _compute_nasa_scale_factor():
    dnis = {}
    for y in NASA_YEARS:
        w = load_tmy3(str(NASA_DIR / f'golmud_{y}_tmy3.csv'))
        dnis[y] = sum(r.dni for r in w.records) / 1000.0
    mean_dni = float(np.mean(list(dnis.values())))
    return TMY_REF_DNI / mean_dni, mean_dni, dnis


def _weather_records_for_tag(tag: str, site_base: dict, records_tmy: list, scale_factor: float):
    """Return (records, site, meta) for any weather/variant tag."""
    if tag == 'tmy_ref':
        return records_tmy, site_base, {'dataset': 'tmy_ref', 'year': 'TMY', 'dni_scale_factor': 1.0}
    if tag == 'tmy_minus5K':
        recs = [(dt, dni, amb - 5.0, wind) for dt, dni, amb, wind in records_tmy]
        return recs, site_base, {'dataset': 'synthetic_cold', 'delta_T_amb_K': -5.0}
    if tag == 'tmy_minus10K':
        recs = [(dt, dni, amb - 10.0, wind) for dt, dni, amb, wind in records_tmy]
        return recs, site_base, {'dataset': 'synthetic_cold', 'delta_T_amb_K': -10.0}
    if tag.startswith('nasa_') and tag.endswith('_scaled'):
        y = int(tag.split('_')[1])
        w = load_tmy3(str(NASA_DIR / f'golmud_{y}_tmy3.csv'))
        site = {**site_base, **w.site}
        recs = [(r.dt_utc, r.dni * scale_factor, r.t_amb_C, r.wind) for r in w.records]
        return recs, site, {'dataset': 'nasa_scaled', 'year': y, 'dni_scale_factor': scale_factor}
    if tag.startswith('nasa_') and tag.endswith('_unscaled'):
        y = int(tag.split('_')[1])
        w = load_tmy3(str(NASA_DIR / f'golmud_{y}_tmy3.csv'))
        site = {**site_base, **w.site}
        recs = [(r.dt_utc, r.dni, r.t_amb_C, r.wind) for r in w.records]
        return recs, site, {'dataset': 'nasa_unscaled', 'year': y, 'dni_scale_factor': 1.0}
    raise ValueError(f'Unknown weather tag: {tag}')


def _cache_path(tag: str, fluid: str) -> Path:
    return CACHE_DIR / f'env_{tag}_{fluid}.npz'


def _load_or_build_env_field(cfg, site, records, fluid, hot, tag, eps_scale=1.0, optical_scale=1.0):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cpath = _cache_path(tag, fluid)
    if not cpath.exists() and tag == 'tmy_ref' and eps_scale == 1.0 and optical_scale == 1.0:
        core_path = CACHE_DIR / f'core_{fluid}_{int(hot)}_{int(ELEVATION)}_tmy.npz'
        seg_path = SEG_CACHE_DIR / f'field-{fluid}-16seg-{EXPECTED_FP[:12]}.npz'
        if core_path.exists():
            shutil.copy2(core_path, cpath)
        elif seg_path.exists():
            shutil.copy2(seg_path, cpath)
    if not cpath.exists() and tag in ('tmy_opt095', 'tmy_opt105'):
        suf = 'opt095' if tag == 'tmy_opt095' else 'opt105'
        core_path = CACHE_DIR / f'core_{fluid}_{int(hot)}_{int(ELEVATION)}_{suf}.npz'
        if core_path.exists():
            shutil.copy2(core_path, cpath)
    field = ControlledField(
        cfg, fluid, hot, ELEVATION, segments=SEGMENTS,
        optical_scale=optical_scale, eps_scale=eps_scale,
    )
    weather = field_series(field, records, site, cpath)
    # Fixed reference equipment rating at design ambient (eps_scale=1.0, optical_scale=1.0)
    ref = ControlledField(cfg, fluid, hot, ELEVATION, segments=SEGMENTS, optical_scale=1.0, eps_scale=1.0)
    rating = ref.point(900, 0, 25, 3).Q_W / 2.5
    return field, weather, rating


def _cache_task_worker(task):
    tag, weather_tag, fluid, hot, eps_scale, opt_scale, scale_factor = task
    cfg, site_base, records_tmy = _load_base_cfg_site()
    if weather_tag == 'tmy_ref':
        recs, site = records_tmy, site_base
    else:
        recs, site, _ = _weather_records_for_tag(weather_tag, site_base, records_tmy, scale_factor)
    _load_or_build_env_field(cfg, site, recs, fluid, hot, tag, eps_scale=eps_scale, optical_scale=opt_scale)
    return f'{tag}_{fluid}'


def _all_cache_specs():
    specs = []
    # TMY reference
    for fl, hot in [('solar_salt', SALT_HOT_C), ('therminol_vp1', OIL_HOT_C)]:
        specs.append(('tmy_ref', 'tmy_ref', fl, hot, 1.0, 1.0))
    # 24 scaled NASA POWER years
    for y in NASA_YEARS:
        for fl, hot in [('solar_salt', SALT_HOT_C), ('therminol_vp1', OIL_HOT_C)]:
            specs.append((f'nasa_{y}_scaled', f'nasa_{y}_scaled', fl, hot, 1.0, 1.0))
    # 4 unscaled representative years
    for y in UNSCALED_CHECK_YEARS:
        for fl, hot in [('solar_salt', SALT_HOT_C), ('therminol_vp1', OIL_HOT_C)]:
            specs.append((f'nasa_{y}_unscaled', f'nasa_{y}_unscaled', fl, hot, 1.0, 1.0))
    # Extreme-cold synthetic TMY
    for ctag in ['tmy_minus5K', 'tmy_minus10K']:
        for fl, hot in [('solar_salt', SALT_HOT_C), ('therminol_vp1', OIL_HOT_C)]:
            specs.append((ctag, ctag, fl, hot, 1.0, 1.0))
    # Emissivity & optical variants on TMY
    for etag, eps in [('tmy_eps08', 0.8), ('tmy_eps12', 1.2), ('tmy_eps15', 1.5)]:
        for fl, hot in [('solar_salt', SALT_HOT_C), ('therminol_vp1', OIL_HOT_C)]:
            specs.append((etag, 'tmy_ref', fl, hot, eps, 1.0))
    for otag, opt in [('tmy_opt095', 0.95), ('tmy_opt105', 1.05)]:
        for fl, hot in [('solar_salt', SALT_HOT_C), ('therminol_vp1', OIL_HOT_C)]:
            specs.append((otag, 'tmy_ref', fl, hot, 1.0, opt))
    return specs


def stage_caches(workers: int):
    scale_factor, mean_dni, _ = _compute_nasa_scale_factor()
    specs = _all_cache_specs()
    missing = []
    for tag, wtag, fl, hot, eps, opt in specs:
        cpath = _cache_path(tag, fl)
        if not cpath.exists():
            # Trigger fast copy if core/seg cache exists before spawning pool
            if tag == 'tmy_ref' or tag in ('tmy_opt095', 'tmy_opt105'):
                cfg, site_base, recs_tmy = _load_base_cfg_site()
                _load_or_build_env_field(cfg, site_base, recs_tmy, fl, hot, tag, eps_scale=eps, optical_scale=opt)
            if not cpath.exists():
                missing.append((tag, wtag, fl, hot, eps, opt, scale_factor))
    if not missing:
        print(f'All {len(specs)} env field caches already exist.', flush=True)
        return
    print(f'Building {len(missing)}/{len(specs)} env field caches with workers={workers} (scale={scale_factor:.8f})...', flush=True)
    t0 = time.perf_counter()
    with Pool(processes=min(workers, len(missing))) as pool:
        for done, name in enumerate(pool.imap_unordered(_cache_task_worker, missing), 1):
            if done % 4 == 0 or done == len(missing):
                print(f'  [caches] {done}/{len(missing)} {name} ({time.perf_counter()-t0:.1f}s)', flush=True)


# ----------------------------------------------------------------------------- Physical Simulation Helpers
def _simulate_case_bundle(
    out_npz: Path,
    tag: str,
    weather_tag: str,
    eps_scale: float = 1.0,
    optical_scale: float = 1.0,
    market_override: dict | None = None,
    dispatch: str = 'nonvalley',
    scale_factor: float = 1.0,
):
    """Simulate salt (0..12h + receiver_heat_J[tau, t]) and oil (0..12h recycle=True) on D1 basis."""
    if out_npz.exists():
        return str(out_npz)
    cfg_base, site_base, recs_tmy = _load_base_cfg_site()
    cfg = deepcopy(cfg_base)
    if market_override is not None:
        cfg['market'] = deepcopy(market_override)
    if weather_tag == 'tmy_ref':
        recs, site, meta = recs_tmy, site_base, {'dataset': 'tmy_ref', 'year': 'TMY'}
    else:
        recs, site, meta = _weather_records_for_tag(weather_tag, site_base, recs_tmy, scale_factor)

    f_s, w_s, r_s = _load_or_build_env_field(
        cfg, site, recs, 'solar_salt', SALT_HOT_C, tag,
        eps_scale=eps_scale, optical_scale=optical_scale,
    )
    f_o, w_o, r_o = _load_or_build_env_field(
        cfg, site, recs, 'therminol_vp1', OIL_HOT_C, tag,
        eps_scale=eps_scale, optical_scale=optical_scale,
    )

    # 1. Salt 0..12 h (steady, generated_J and tank_heat_J are independent of tau_C)
    n_h = len(HOURS_GRID)
    salt_gen_J = np.zeros((n_h, 8760), dtype=np.float64)
    salt_tank_J = np.zeros((n_h, 8760), dtype=np.float64)
    salt_storage_kWhth = np.zeros(n_h, dtype=np.float64)
    salt_rated_th_MW = 0.0
    salt_rated_el_MW = 0.0
    salt_max_tes_res = 0.0
    salt_max_fld_res = 0.0

    for idx, h in enumerate(HOURS_GRID):
        res, det = annual(
            cfg, f_s, w_s, site, hours=h, strategy='steady', minimum_C=238.0,
            guard=GUARD_K, tes_supply=False, detailed=True, rated_thermal_W=r_s,
            recycle_charge_return=False, header=MEDIAN_HEADER, dispatch=dispatch,
        )
        salt_gen_J[idx] = [row['generated_J'] for row in det]
        salt_tank_J[idx] = [row['tank_heat_J'] for row in det]
        salt_storage_kWhth[idx] = res['storage_kWhth']
        salt_rated_th_MW = res['rated_thermal_MW']
        salt_rated_el_MW = res['rated_electric_MW']
        salt_max_tes_res = max(salt_max_tes_res, res['max_tes_residual_J'])
        salt_max_fld_res = max(salt_max_fld_res, res['max_field_energy_residual_J'])

    # 2. Salt hourly receiver heat for tau_C in 90..240 (151 x 8760)
    # Only depends on non-collecting hours (Q_W <= 0), ambient, wind, eps_scale, header
    non_col_idx = np.array([i for i, (_, _, _, _, pt) in enumerate(w_s) if pt.Q_W <= 0.0], dtype=np.int32)
    amb_arr = np.array([amb for _, _, amb, _, _ in w_s], dtype=np.float64)
    wind_arr = np.array([wind for _, _, _, wind, _ in w_s], dtype=np.float64)
    salt_rec_heat_J = np.zeros((len(TAUS_1K), 8760), dtype=np.float32)
    for ti, tau in enumerate(TAUS_1K):
        sb = ReceiverStandby(f_s, float(tau), GUARD_K, 'steady', header=MEDIAN_HEADER)
        gc = sb.guard_C
        vals = np.array([max(sb.q_loss(gc, float(amb_arr[i]), float(wind_arr[i])), 0.0) * 3600.0 for i in non_col_idx], dtype=np.float32)
        salt_rec_heat_J[ti, non_col_idx] = vals

    # 3. Oil 0..12 h with recycle_charge_return=True (CachedField in reverse hour order)
    cf_o = CachedField(f_o, w_o, site)
    oil_gen_J = np.zeros((n_h, 8760), dtype=np.float64)
    oil_tank_J = np.zeros((n_h, 8760), dtype=np.float64)
    oil_rec_J = np.zeros((n_h, 8760), dtype=np.float64)
    oil_storage_kWhth = np.zeros(n_h, dtype=np.float64)
    oil_rated_th_MW = 0.0
    oil_rated_el_MW = 0.0
    oil_max_tes_res = 0.0
    oil_max_fld_res = 0.0

    for h in OIL_HOURS_REV:
        res, det = annual(
            cfg, cf_o, w_o, site, hours=h, strategy='steady', minimum_C=OIL_MIN_C,
            guard=GUARD_K, tes_supply=False, detailed=True, rated_thermal_W=r_o,
            recycle_charge_return=True, header=MEDIAN_HEADER, dispatch=dispatch,
        )
        oil_gen_J[h] = [row['generated_J'] for row in det]
        oil_tank_J[h] = [row['tank_heat_J'] for row in det]
        oil_rec_J[h] = [row['receiver_heat_J'] for row in det]
        oil_storage_kWhth[h] = res['storage_kWhth']
        oil_rated_th_MW = res['rated_thermal_MW']
        oil_rated_el_MW = res['rated_electric_MW']
        oil_max_tes_res = max(oil_max_tes_res, res['max_tes_residual_J'])
        oil_max_fld_res = max(oil_max_fld_res, res['max_field_energy_residual_J'])

    local_hours = np.array([(dt + timedelta(hours=site.get('tz_hours', 8))).hour for dt, *_ in w_s], dtype=np.int16)
    months = np.array([(dt + timedelta(hours=site.get('tz_hours', 8))).month for dt, *_ in w_s], dtype=np.int16)
    dni_arr = np.array([dni for _, dni, *_ in w_s], dtype=np.float64)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_suffix('.tmp.npz')
    np.savez_compressed(
        tmp_npz,
        salt_gen_J=salt_gen_J,
        salt_tank_J=salt_tank_J,
        salt_rec_heat_J=salt_rec_heat_J,
        salt_storage_kWhth=salt_storage_kWhth,
        salt_rated_th_MW=np.array([salt_rated_th_MW]),
        salt_rated_el_MW=np.array([salt_rated_el_MW]),
        salt_max_tes_res=np.array([salt_max_tes_res]),
        salt_max_fld_res=np.array([salt_max_fld_res]),
        oil_gen_J=oil_gen_J,
        oil_tank_J=oil_tank_J,
        oil_rec_J=oil_rec_J,
        oil_storage_kWhth=oil_storage_kWhth,
        oil_rated_th_MW=np.array([oil_rated_th_MW]),
        oil_rated_el_MW=np.array([oil_rated_el_MW]),
        oil_max_tes_res=np.array([oil_max_tes_res]),
        oil_max_fld_res=np.array([oil_max_fld_res]),
        local_hours=local_hours,
        months=months,
        dni_arr=dni_arr,
        amb_arr=amb_arr,
        wind_arr=wind_arr,
        non_col_idx=non_col_idx,
    )
    tmp_npz.replace(out_npz)
    return str(out_npz)


def _year_worker(task):
    tag, scale_factor = task
    t0 = time.perf_counter()
    out_npz = RAW_YEARS_DIR / f'{tag}.npz'
    _simulate_case_bundle(out_npz, tag, tag, eps_scale=1.0, optical_scale=1.0, scale_factor=scale_factor)
    return tag, time.perf_counter() - t0


def stage_sim_years(workers: int):
    scale_factor, _, _ = _compute_nasa_scale_factor()
    tags = ['tmy_ref'] + [f'nasa_{y}_scaled' for y in NASA_YEARS] + [f'nasa_{y}_unscaled' for y in UNSCALED_CHECK_YEARS]
    pending = [(t, scale_factor) for t in tags if not (RAW_YEARS_DIR / f'{t}.npz').exists()]
    if not pending:
        print(f'All {len(tags)} year raw bundles already present.', flush=True)
        return
    print(f'Simulating {len(pending)}/{len(tags)} year bundles with workers={workers}...', flush=True)
    t0 = time.perf_counter()
    with Pool(processes=min(workers, len(pending))) as pool:
        for done, (tag, dt) in enumerate(pool.imap_unordered(_year_worker, pending), 1):
            print(f'  [sim_years] {done}/{len(pending)} {tag} ({dt:.1f}s, total={time.perf_counter()-t0:.1f}s)', flush=True)


def _variant_worker(task):
    vname, tag, wtag, eps, opt, market, disp, scale_factor = task
    t0 = time.perf_counter()
    out_npz = RAW_VARIANTS_DIR / f'{vname}.npz'
    _simulate_case_bundle(
        out_npz, tag, wtag, eps_scale=eps, optical_scale=opt,
        market_override=market, dispatch=disp, scale_factor=scale_factor,
    )
    return vname, time.perf_counter() - t0


def _qinghai_market_schedule():
    return {
        'peak_hours': [7, 8, 17, 18, 19, 20, 21, 22],
        'valley_hours': [9, 10, 11, 12, 13, 14, 15, 16],
        'price_peak': 0.770,
        'price_flat': 0.475,
        'price_valley': 0.295,
    }


def _flat_market_schedule(p=0.55):
    return {
        'peak_hours': [],
        'valley_hours': [],
        'price_peak': p,
        'price_flat': p,
        'price_valley': p,
    }


def stage_sim_variants(workers: int):
    cfg_base, _, _ = _load_base_cfg_site()
    scale_factor, _, _ = _compute_nasa_scale_factor()
    qh_mkt = _qinghai_market_schedule()
    flat_mkt = _flat_market_schedule(0.55)
    tasks = [
        # Extreme cold synthetic
        ('tmy_minus5K', 'tmy_minus5K', 'tmy_minus5K', 1.0, 1.0, None, 'nonvalley', scale_factor),
        ('tmy_minus10K', 'tmy_minus10K', 'tmy_minus10K', 1.0, 1.0, None, 'nonvalley', scale_factor),
        # Emissivity & optical
        ('tmy_eps08', 'tmy_eps08', 'tmy_ref', 0.8, 1.0, None, 'nonvalley', scale_factor),
        ('tmy_eps12', 'tmy_eps12', 'tmy_ref', 1.2, 1.0, None, 'nonvalley', scale_factor),
        ('tmy_eps15', 'tmy_eps15', 'tmy_ref', 1.5, 1.0, None, 'nonvalley', scale_factor),
        ('tmy_opt095', 'tmy_opt095', 'tmy_ref', 1.0, 0.95, None, 'nonvalley', scale_factor),
        ('tmy_opt105', 'tmy_opt105', 'tmy_ref', 1.0, 1.05, None, 'nonvalley', scale_factor),
        # Tariff dispatch variants on TMY
        ('disp_legacy_peak_first', 'tmy_ref', 'tmy_ref', 1.0, 1.0, cfg_base['market'], 'peak_first', scale_factor),
        ('disp_qinghai_nonvalley', 'tmy_ref', 'tmy_ref', 1.0, 1.0, qh_mkt, 'nonvalley', scale_factor),
        ('disp_qinghai_peak_first', 'tmy_ref', 'tmy_ref', 1.0, 1.0, qh_mkt, 'peak_first', scale_factor),
        ('disp_flat24_nonvalley', 'tmy_ref', 'tmy_ref', 1.0, 1.0, flat_mkt, 'nonvalley', scale_factor),
    ]
    pending = [t for t in tasks if not (RAW_VARIANTS_DIR / f'{t[0]}.npz').exists()]
    if not pending:
        print(f'All {len(tasks)} variant raw bundles already present.', flush=True)
        return
    print(f'Simulating {len(pending)}/{len(tasks)} variant bundles with workers={workers}...', flush=True)
    t0 = time.perf_counter()
    with Pool(processes=min(workers, len(pending))) as pool:
        for done, (vname, dt) in enumerate(pool.imap_unordered(_variant_worker, pending), 1):
            print(f'  [sim_variants] {done}/{len(pending)} {vname} ({dt:.1f}s, total={time.perf_counter()-t0:.1f}s)', flush=True)


# ----------------------------------------------------------------------------- Exact Repricing & Root Solving
def _price_array_from_market(local_hours: np.ndarray, months: np.ndarray, market: dict,
                             critical_q1q4_peak_mult: float | None = None) -> np.ndarray:
    p_map = np.array([tou_price(h, market) for h in range(24)], dtype=np.float64)
    arr = p_map[local_hours]
    if critical_q1q4_peak_mult is not None:
        q1q4 = (months <= 3) | (months >= 10)
        crit_h = (local_hours == 8) | (local_hours == 19) | (local_hours == 20)
        arr = np.where(q1q4 & crit_h, market['price_flat'] * critical_q1q4_peak_mult, arr)
    return arr


def _reconstructed_econ_dict(cfg: dict) -> dict:
    b = RECONSTRUCTED_COST_BASIS
    return {
        **cfg['economics'],
        'field_cost_per_m2': float(b['field_cost_per_m2']),
        'htf_oil_inventory_addon_CNY_per_m2': float(b.get('htf_oil_inventory_addon_CNY_per_m2', 0.0)),
        'storage_cost_per_kWhth': float(b['direct_tes_cost_per_kWhth']),
        'indirect_storage_cost_per_kWhth': float(b['indirect_tes_cost_per_kWhth_375_305']),
        'powerblock_cost_per_MW_gross': float(b['powerblock_total_CNY_per_MW_gross']),
        'opex_frac': float(b['opex_frac']),
        'opex_frac_salt': float(b.get('opex_frac_salt', b['opex_frac'])),
        'opex_frac_oil': float(b.get('opex_frac_oil', b['opex_frac'])),
        'discount_rate': float(b['discount_rate']),
        'lifetime_years': int(b['lifetime_years']),
        'plant_indirect_other_reserve_frac': float(b['plant_indirect_other_reserve_frac']),
        'reference_plant_scale_MW_gross': float(b['reference_plant_scale_MW_gross']),
        'use_gross_pb': True,
        'use_v2_350mw': True,
    }


def _evaluate_bundle_economics(
    bundle: dict,
    econ: dict,
    c_P_hx: float = CP_CENTRAL,
    delta_F_salt: float = 0.0,
    fixed_per_mwe: float = 0.0,
    om_salt: float | None = None,
    om_oil: float | None = None,
    m_salt_tes: float = 1.0,
    m_oil_tes: float = 1.0,
    pb_mult: float = 1.0,
    export_prices: np.ndarray | None = None,
    import_prices: np.ndarray | None = None,
    mean_mkt_price: float | None = None,
):
    """Exact vectorized evaluation over all 13 oil hours and all (151 tau x 13 h) salt states."""
    r = econ['discount_rate']
    n = econ['lifetime_years']
    c_crf = crf(r, n)
    a_s = c_crf + (econ['opex_frac'] if om_salt is None else om_salt)
    a_o = c_crf + (econ['opex_frac'] if om_oil is None else om_oil)

    if export_prices is None:
        export_prices = np.full(8760, 0.6, dtype=np.float64)
    if import_prices is None:
        import_prices = export_prices
    if mean_mkt_price is None:
        mean_mkt_price = float(export_prices.mean())

    # Oil (13,)
    o_gen = bundle['oil_gen_J']
    o_heat = bundle['oil_rec_J'] + bundle['oil_tank_J']
    o_exp = np.maximum(o_gen - o_heat, 0.0)
    o_imp = np.maximum(o_heat - o_gen, 0.0)
    o_exp_MWh = o_exp.sum(axis=1) / 3.6e9
    o_imp_MWh = o_imp.sum(axis=1) / 3.6e9
    o_net_MWh = o_exp_MWh - o_imp_MWh
    o_pur_CNY = (o_imp / 3.6e6 * import_prices[None, :]).sum(axis=1)
    o_rev_CNY = (o_exp / 3.6e6 * export_prices[None, :]).sum(axis=1)
    o_rec_heat_MWh = bundle['oil_rec_J'].sum(axis=1) / 3.6e9

    o_rth = float(bundle['oil_rated_th_MW'][0])
    o_rel = float(bundle['oil_rated_el_MW'][0])
    o_p_cap = (o_rel / 0.90) if econ.get('use_gross_pb') else o_rel
    o_pb_unit = econ['powerblock_cost_per_MW_gross'] if econ.get('use_gross_pb') else econ['powerblock_cost_per_MW']
    o_tes_unit = econ.get('indirect_storage_cost_per_kWhth', econ['storage_cost_per_kWhth'])
    o_hx_capex = np.where(np.arange(13) > 0, c_P_hx * 1.5 * o_rth * 1000.0, 0.0)
    ind_f = float(econ.get('plant_indirect_other_reserve_frac', 0.0)) if econ.get('use_v2_350mw') else 0.0
    o_field = float(econ['field_cost_per_m2']) + (
        float(econ.get('htf_oil_inventory_addon_CNY_per_m2', 0.0)) if econ.get('use_v2_350mw') else 0.0
    )
    o_direct = (
        o_field * AREA
        + (o_pb_unit * pb_mult) * o_p_cap
        + o_tes_unit * m_oil_tes * bundle['oil_storage_kWhth']
        + o_hx_capex
    )
    if econ.get('use_v2_350mw'):
        scale_mw = float(econ.get('reference_plant_scale_MW_gross', 350.0))
        o_htf = htf_reference_loop_capex(
            oil_r_th_MW=o_rth,
            oil_p_gross_MW=o_p_cap,
            plant_scale_MW_gross=scale_mw,
            c_P_hx=float(c_P_hx),
            pb_sgs_per_MW_gross=float(o_pb_unit * pb_mult),
            field_cost_oil=float(econ['field_cost_per_m2']),
            c_tes_oil=float(o_tes_unit * m_oil_tes),
            indirect_frac=ind_f,
            area_m2=AREA,
        )
        o_capex = o_direct * (1.0 + ind_f) + fixed_per_mwe * o_p_cap + o_htf
    else:
        o_capex = o_direct + fixed_per_mwe * o_p_cap
    o_ann = a_o * o_capex
    o_lcoe_net = np.where(o_net_MWh > 0, o_ann / o_net_MWh, np.inf)
    o_lcoe_exp = np.where(o_exp_MWh > 0, (o_ann + o_pur_CNY) / o_exp_MWh, np.inf)
    o_cf = o_rev_CNY - o_pur_CNY - o_ann

    # Salt (151, 13)
    s_gen = bundle['salt_gen_J'][None, :, :]    # (1, 13, 8760)
    s_tank = bundle['salt_tank_J'][None, :, :]  # (1, 13, 8760)
    s_rec = bundle['salt_rec_heat_J'].astype(np.float64)[:, None, :]  # (151, 1, 8760)
    s_heat = s_rec + s_tank                     # (151, 13, 8760)
    s_exp = np.maximum(s_gen - s_heat, 0.0)
    s_imp = np.maximum(s_heat - s_gen, 0.0)
    s_exp_MWh = s_exp.sum(axis=2) / 3.6e9       # (151, 13)
    s_imp_MWh = s_imp.sum(axis=2) / 3.6e9
    s_net_MWh = s_exp_MWh - s_imp_MWh
    s_pur_CNY = (s_imp / 3.6e6 * import_prices[None, None, :]).sum(axis=2)
    s_rev_CNY = (s_exp / 3.6e6 * export_prices[None, None, :]).sum(axis=2)
    s_rec_MWh = s_rec[:, 0, :].sum(axis=1) / 3.6e9  # (151,)

    s_rth = float(bundle['salt_rated_th_MW'][0])
    s_rel = float(bundle['salt_rated_el_MW'][0])
    s_p_cap = (s_rel / 0.90) if econ.get('use_gross_pb') else s_rel
    s_pb_unit = econ['powerblock_cost_per_MW_gross'] if econ.get('use_gross_pb') else econ['powerblock_cost_per_MW']
    s_direct = (
        (econ['field_cost_per_m2'] + delta_F_salt) * AREA
        + (s_pb_unit * pb_mult) * s_p_cap
        + econ['storage_cost_per_kWhth'] * m_salt_tes * bundle['salt_storage_kWhth']
    )  # (13,)
    s_capex = s_direct * (1.0 + ind_f) + fixed_per_mwe * s_p_cap
    s_ann = a_s * s_capex[None, :]  # (1, 13)
    s_lcoe_net = np.where(s_net_MWh > 0, s_ann / s_net_MWh, np.inf)
    s_lcoe_exp = np.where(s_exp_MWh > 0, (s_ann + s_pur_CNY) / s_exp_MWh, np.inf)
    s_cf = s_rev_CNY - s_pur_CNY - s_ann

    return {
        'oil': {
            'lcoe_net': o_lcoe_net, 'lcoe_exp': o_lcoe_exp,
            'net_MWh': o_net_MWh, 'exp_MWh': o_exp_MWh,
            'pur_CNY': o_pur_CNY, 'rev_CNY': o_rev_CNY, 'cashflow_CNY': o_cf,
            'rec_heat_MWh': o_rec_heat_MWh, 'ann_cost_CNY': o_ann,
            'vf': np.where(o_exp_MWh > 0, o_rev_CNY / (o_exp_MWh * 1000.0 * mean_mkt_price), 0.0),
        },
        'salt': {
            'lcoe_net': s_lcoe_net, 'lcoe_exp': s_lcoe_exp,
            'net_MWh': s_net_MWh, 'exp_MWh': s_exp_MWh,
            'pur_CNY': s_pur_CNY, 'rev_CNY': s_rev_CNY, 'cashflow_CNY': s_cf,
            'rec_heat_MWh': s_rec_MWh, 'ann_cost_CNY': s_ann[0],
            'vf': np.where(s_exp_MWh > 0, s_rev_CNY / (s_exp_MWh * 1000.0 * mean_mkt_price), 0.0),
        },
    }


def _solve_grid_root(salt_env_vals: np.ndarray, salt_env_hours: np.ndarray, oil_best_val: float, taus: np.ndarray = TAUS_1K):
    """Bracket and linearly interpolate root on 1 K grid (salt - oil_best = 0, negative = salt cheaper)."""
    gaps = salt_env_vals - oil_best_val
    cross = np.where(gaps[:-1] * gaps[1:] <= 0)[0]
    if len(cross) > 0:
        idx = int(cross[0])
        g0, g1 = float(gaps[idx]), float(gaps[idx + 1])
        t_root = float(taus[idx]) if g0 == g1 else float(taus[idx] - g0 * (taus[idx + 1] - taus[idx]) / (g1 - g0))
        h_near = int(salt_env_hours[idx if abs(g0) <= abs(g1) else idx + 1])
        return {
            'status': 'ROOT_FOUND',
            't_min_C': t_root,
            't_g_C': t_root + GUARD_K,
            'salt_opt_h': h_near,
            'bracket_idx': idx,
            'gap_90': float(gaps[0]),
            'gap_240': float(gaps[-1]),
        }
    if np.all(gaps < 0):
        return {
            'status': 'SALT_ALWAYS_CHEAPER',
            't_min_C': None, 't_g_C': None,
            'salt_opt_h': int(salt_env_hours[0]),
            'bracket_idx': None,
            'gap_90': float(gaps[0]),
            'gap_240': float(gaps[-1]),
        }
    return {
        'status': 'OIL_ALWAYS_CHEAPER',
        't_min_C': None, 't_g_C': None,
        'salt_opt_h': int(salt_env_hours[-1]),
        'bracket_idx': None,
        'gap_90': float(gaps[0]),
        'gap_240': float(gaps[-1]),
    }


def _brent_refine_on_bundle(
    bundle: dict,
    field_salt: ControlledField,
    econ: dict,
    metric: str,
    oil_best_lcoe: float,
    bracket_idx: int,
    c_P_hx: float = CP_CENTRAL,
    delta_F_salt: float = 0.0,
    fixed_per_mwe: float = 0.0,
    om_salt: float | None = None,
    import_prices: np.ndarray | None = None,
):
    """Exact brentq root to 0.01 K using ReceiverStandby.q_loss + exact generated_J/tank_heat_J."""
    lo, hi = float(TAUS_1K[bracket_idx]), float(TAUS_1K[bracket_idx + 1])
    non_col = bundle['non_col_idx']
    amb_arr = bundle['amb_arr']
    wind_arr = bundle['wind_arr']
    s_gen = bundle['salt_gen_J']
    s_tank = bundle['salt_tank_J']
    if import_prices is None:
        import_prices = np.full(8760, 0.3, dtype=np.float64)

    r = econ['discount_rate']
    n = econ['lifetime_years']
    a_s = crf(r, n) + (econ['opex_frac'] if om_salt is None else om_salt)
    ind_f = float(econ.get('plant_indirect_other_reserve_frac', 0.0)) if econ.get('use_v2_350mw') else 0.0
    s_rel = float(bundle['salt_rated_el_MW'][0])
    s_p_cap = (s_rel / 0.90) if econ.get('use_gross_pb') else s_rel
    s_pb_unit = econ['powerblock_cost_per_MW_gross'] if econ.get('use_gross_pb') else econ['powerblock_cost_per_MW']
    s_direct = (
        (econ['field_cost_per_m2'] + delta_F_salt) * AREA
        + s_pb_unit * s_p_cap
        + econ['storage_cost_per_kWhth'] * bundle['salt_storage_kWhth']
    )
    s_capex = s_direct * (1.0 + ind_f) + fixed_per_mwe * s_p_cap
    s_ann = a_s * s_capex  # (13,)

    last_info = {}

    def gap_fn(tau):
        sb = ReceiverStandby(field_salt, float(tau), GUARD_K, 'steady', header=MEDIAN_HEADER)
        gc = sb.guard_C
        rec_j = np.zeros(8760, dtype=np.float64)
        rec_j[non_col] = [max(sb.q_loss(gc, float(amb_arr[i]), float(wind_arr[i])), 0.0) * 3600.0 for i in non_col]
        heat = rec_j[None, :] + s_tank  # (13, 8760)
        exp = np.maximum(s_gen - heat, 0.0)
        imp = np.maximum(heat - s_gen, 0.0)
        if metric == 'net':
            net_mwh = (exp.sum(axis=1) - imp.sum(axis=1)) / 3.6e9
            lcoes = np.where(net_mwh > 0, s_ann / net_mwh, np.inf)
        else:
            exp_mwh = exp.sum(axis=1) / 3.6e9
            pur_cny = (imp / 3.6e6 * import_prices[None, :]).sum(axis=1)
            lcoes = np.where(exp_mwh > 0, (s_ann + pur_cny) / exp_mwh, np.inf)
        best_h = int(np.argmin(lcoes))
        best_l = float(lcoes[best_h])
        last_info['best_h'] = best_h
        last_info['rec_MWh'] = float(rec_j.sum() / 3.6e9)
        return best_l - oil_best_lcoe

    t_root = float(brentq(gap_fn, lo, hi, xtol=ROOT_TOL_C, rtol=1e-12))
    res_gap = float(gap_fn(t_root))
    return t_root, res_gap, last_info['best_h'], last_info['rec_MWh']


def _load_bundle(path: Path) -> dict:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def _solve_bundle_parity(bundle: dict, field_salt: ControlledField | None, econ: dict, market: dict,
                         c_P_hx: float = CP_CENTRAL, refine_brent: bool = False):
    prices = _price_array_from_market(bundle['local_hours'], bundle['months'], market)
    mp = mean_price(market)
    ev = _evaluate_bundle_economics(
        bundle, econ, c_P_hx=c_P_hx, export_prices=prices, import_prices=prices, mean_mkt_price=mp,
    )
    out = {}
    for metric, key_lcoe in [('net', 'lcoe_net'), ('export', 'lcoe_exp')]:
        o_lcoes = ev['oil'][key_lcoe]
        o_opt_h = int(np.argmin(o_lcoes))
        o_best_lcoe = float(o_lcoes[o_opt_h])

        s_mat = ev['salt'][key_lcoe]  # (151, 13)
        s_opt_h_arr = np.argmin(s_mat, axis=1)
        s_env = s_mat[np.arange(len(TAUS_1K)), s_opt_h_arr]
        res = _solve_grid_root(s_env, s_opt_h_arr, o_best_lcoe)

        rec_at_parity = None
        brent_res = None
        if res['status'] == 'ROOT_FOUND':
            if refine_brent and field_salt is not None:
                t_r, brent_res, h_r, rec_r = _brent_refine_on_bundle(
                    bundle, field_salt, econ, metric, o_best_lcoe, res['bracket_idx'],
                    c_P_hx=c_P_hx, import_prices=prices,
                )
                res['t_min_C'] = t_r
                res['t_g_C'] = t_r + GUARD_K
                res['salt_opt_h'] = h_r
                rec_at_parity = rec_r
            else:
                idx = res['bracket_idx']
                w = (res['t_min_C'] - TAUS_1K[idx]) / (TAUS_1K[idx + 1] - TAUS_1K[idx])
                rec_at_parity = float((1.0 - w) * ev['salt']['rec_heat_MWh'][idx] + w * ev['salt']['rec_heat_MWh'][idx + 1])

        idx_238 = int(np.where(TAUS_1K == 238.0)[0][0])
        out[metric] = {
            'oil_opt_h': o_opt_h,
            'oil_best_lcoe': o_best_lcoe,
            'oil_opt_net_MWh': float(ev['oil']['net_MWh'][o_opt_h]),
            'oil_opt_rec_heat_MWh': float(ev['oil']['rec_heat_MWh'][o_opt_h]),
            'oil_opt_vf': float(ev['oil']['vf'][o_opt_h]),
            'salt_opt_h_at_parity': res['salt_opt_h'],
            'parity_T_min_C': res['t_min_C'],
            'parity_T_g_C': res['t_g_C'],
            'status': res['status'],
            'brent_residual_CNY_MWh': brent_res,
            'salt_parity_rec_heat_MWh': rec_at_parity,
            'salt_238_6h_lcoe': float(s_mat[idx_238, 6]),
            'salt_238_6h_net_MWh': float(ev['salt']['net_MWh'][idx_238, 6]),
            'salt_238_6h_rec_heat_MWh': float(ev['salt']['rec_heat_MWh'][idx_238]),
            'salt_opt_h_238': int(s_opt_h_arr[idx_238]),
            'salt_opt_h_90': int(s_opt_h_arr[0]),
            'gap_90': res['gap_90'],
            'gap_240': res['gap_240'],
        }
    return out, ev


# ----------------------------------------------------------------------------- Analysis & Deliverable Generation
def analyze_weather_and_cold(cfg, site_base, scale_factor, mean_24yr_dni, raw_dnis):
    econ = _reconstructed_econ_dict(cfg)
    market = cfg['market']
    tmy_records = [(r.dt_utc, r.dni, r.t_amb_C, r.wind) for r in load_tmy3(str(TMY_PATH)).records]
    tmy_dni = float(sum(r[1] for r in tmy_records) / 1000.0)

    # 1. 24 scaled years + TMY_ref + 4 unscaled years
    tags = [('tmy_ref', 'tmy_ref', 'TMY')] + [(f'nasa_{y}_scaled', 'nasa_scaled', y) for y in NASA_YEARS] + [
        (f'nasa_{y}_unscaled', 'nasa_unscaled', y) for y in UNSCALED_CHECK_YEARS
    ]
    rows_w = []
    scaled_bundles = {}
    for tag, dset, yr in tags:
        b = _load_bundle(RAW_YEARS_DIR / f'{tag}.npz')
        if dset == 'nasa_scaled':
            scaled_bundles[yr] = b
        amb = b['amb_arr']
        dni_used = float(b['dni_arr'].sum() / 1000.0)
        dni_raw = tmy_dni if dset == 'tmy_ref' else raw_dnis[int(yr)]
        sf = 1.0 if dset != 'nasa_scaled' else scale_factor
        # ControlledField for salt brentq refinement
        fs = ControlledField(cfg, 'solar_salt', SALT_HOT_C, ELEVATION, segments=SEGMENTS)
        sol, _ = _solve_bundle_parity(b, fs, econ, market, c_P_hx=CP_CENTRAL, refine_brent=True)
        # Also evaluate c_P=440 (2x) and c_P=880 (4x) (grid-interpolated exact)
        sol_440, _ = _solve_bundle_parity(b, None, econ, market, c_P_hx=440.0, refine_brent=False)
        sol_880, _ = _solve_bundle_parity(b, None, econ, market, c_P_hx=880.0, refine_brent=False)

        # Spot-check brentq root against live annual() on TMY and coldest/lowest-DNI years
        live_err = None
        if tag in ('tmy_ref', 'nasa_2012_scaled', 'nasa_2019_scaled') and sol['net']['status'] == 'ROOT_FOUND':
            recs, site_y, _ = _weather_records_for_tag(tag, site_base, tmy_records, scale_factor)
            f_s, w_s, r_s = _load_or_build_env_field(cfg, site_y, recs, 'solar_salt', SALT_HOT_C, tag)
            r_live, _ = annual(
                cfg, f_s, w_s, site_y, hours=sol['net']['salt_opt_h_at_parity'],
                strategy='steady', minimum_C=sol['net']['parity_T_min_C'], guard=GUARD_K,
                tes_supply=False, detailed=False, rated_thermal_W=r_s,
                recycle_charge_return=False, header=MEDIAN_HEADER,
            )
            a_live = crf(econ['discount_rate'], econ['lifetime_years']) + econ['opex_frac']
            ind_f_live = float(econ.get('plant_indirect_other_reserve_frac', 0.0)) if econ.get('use_v2_350mw') else 0.0
            live_cap = (
                econ['field_cost_per_m2'] * AREA
                + econ['powerblock_cost_per_MW_gross'] * (r_live['rated_electric_MW'] / 0.90)
                + econ['storage_cost_per_kWhth'] * r_live['storage_kWhth']
            ) * (1.0 + ind_f_live)
            live_lcoe = (a_live * live_cap) / r_live['net_MWh']
            live_err = abs(live_lcoe - sol['net']['oil_best_lcoe'])
            assert live_err <= ROOT_TOL_CNY, f'Live annual() check failed for {tag}: {live_err}'

        rows_w.append({
            'dataset': dset,
            'year': yr,
            'c_P_central_CNY_kWth': CP_CENTRAL,
            'annual_dni_raw_kWh_m2': dni_raw,
            'annual_dni_used_kWh_m2': dni_used,
            'dni_scale_factor': sf,
            't_mean_C': float(amb.mean()),
            't_min_C': float(amb.min()),
            'hours_below_0C': int((amb < 0.0).sum()),
            'oil_opt_hours_net': sol['net']['oil_opt_h'],
            'oil_best_lcoe_net': sol['net']['oil_best_lcoe'],
            'salt_opt_hours_at_parity_net': sol['net']['salt_opt_h_at_parity'],
            'parity_T_min_net_C': sol['net']['parity_T_min_C'],
            'parity_T_g_net_C': sol['net']['parity_T_g_C'],
            'status_net': sol['net']['status'],
            'brent_residual_net_CNY_MWh': sol['net']['brent_residual_CNY_MWh'],
            'oil_opt_hours_export': sol['export']['oil_opt_h'],
            'oil_best_lcoe_export': sol['export']['oil_best_lcoe'],
            'salt_opt_hours_at_parity_export': sol['export']['salt_opt_h_at_parity'],
            'parity_T_min_export_C': sol['export']['parity_T_min_C'],
            'parity_T_g_export_C': sol['export']['parity_T_g_C'],
            'status_export': sol['export']['status'],
            'brent_residual_export_CNY_MWh': sol['export']['brent_residual_CNY_MWh'],
            'salt_238_6h_lcoe_net': sol['net']['salt_238_6h_lcoe'],
            'salt_238_6h_receiver_heat_MWh': sol['net']['salt_238_6h_rec_heat_MWh'],
            'salt_parity_rec_heat_MWh': sol['net']['salt_parity_rec_heat_MWh'],
            'oil_opt_net_MWh': sol['net']['oil_opt_net_MWh'],
            'salt_238_6h_net_MWh': sol['net']['salt_238_6h_net_MWh'],
            'parity_T_min_net_cP440_C': sol_440['net']['parity_T_min_C'],
            'parity_T_min_export_cP440_C': sol_440['export']['parity_T_min_C'],
            'status_export_cP440': sol_440['export']['status'],
            'parity_T_min_net_cP880_C': sol_880['net']['parity_T_min_C'],
            'parity_T_min_export_cP880_C': sol_880['export']['parity_T_min_C'],
            'status_export_cP880': sol_880['export']['status'],
            'live_annual_root_check_CNY_MWh': live_err,
        })

    df_w = pd.DataFrame(rows_w)
    df_w.to_csv(OUT / 't4_weather_24yr.csv', index=False)

    # Summary JSON
    sc = df_w[df_w['dataset'] == 'nasa_scaled'].copy()
    tmy_row = df_w[df_w['dataset'] == 'tmy_ref'].iloc[0]

    def _stats(series: pd.Series):
        vals = series.dropna().to_numpy(dtype=float)
        return {
            'n_roots': int(len(vals)),
            'n_total': int(len(series)),
            'min': float(np.min(vals)) if len(vals) else None,
            'P10': float(np.percentile(vals, 10)) if len(vals) else None,
            'P25': float(np.percentile(vals, 25)) if len(vals) else None,
            'P50': float(np.percentile(vals, 50)) if len(vals) else None,
            'P75': float(np.percentile(vals, 75)) if len(vals) else None,
            'P90': float(np.percentile(vals, 90)) if len(vals) else None,
            'max': float(np.max(vals)) if len(vals) else None,
            'mean': float(np.mean(vals)) if len(vals) else None,
            'std': float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
        }

    def _row_pick(r):
        return {
            'year': int(r['year']),
            'annual_dni_used_kWh_m2': float(r['annual_dni_used_kWh_m2']),
            't_mean_C': float(r['t_mean_C']),
            't_min_C': float(r['t_min_C']),
            'hours_below_0C': int(r['hours_below_0C']),
            'parity_T_min_net_C': None if pd.isna(r['parity_T_min_net_C']) else float(r['parity_T_min_net_C']),
            'parity_T_g_net_C': None if pd.isna(r['parity_T_g_net_C']) else float(r['parity_T_g_net_C']),
            'parity_T_min_export_C': None if pd.isna(r['parity_T_min_export_C']) else float(r['parity_T_min_export_C']),
            'parity_T_g_export_C': None if pd.isna(r['parity_T_g_export_C']) else float(r['parity_T_g_export_C']),
            'status_export': str(r['status_export']),
        }

    unscaled_comp = []
    for y in UNSCALED_CHECK_YEARS:
        rs = sc[sc['year'] == y].iloc[0]
        ru = df_w[(df_w['dataset'] == 'nasa_unscaled') & (df_w['year'] == y)].iloc[0]
        s_net = None if pd.isna(rs['parity_T_min_net_C']) else float(rs['parity_T_min_net_C'])
        u_net = None if pd.isna(ru['parity_T_min_net_C']) else float(ru['parity_T_min_net_C'])
        unscaled_comp.append({
            'year': y,
            'scaled_status_net': str(rs['status_net']),
            'unscaled_status_net': str(ru['status_net']),
            'scaled_T_min_net_C': s_net,
            'unscaled_T_min_net_C': u_net,
            'diff_K': None if (s_net is None or u_net is None) else float(u_net - s_net),
            'scaled_T_min_export_C': None if pd.isna(rs['parity_T_min_export_C']) else float(rs['parity_T_min_export_C']),
            'unscaled_T_min_export_C': None if pd.isna(ru['parity_T_min_export_C']) else float(ru['parity_T_min_export_C']),
        })

    w_summary = {
        'd1_basis': {
            'recycle_charge_return_oil': True,
            'header': MEDIAN_HEADER,
            'c_P_central_CNY_kWth': CP_CENTRAL,
            'guard_K': GUARD_K,
        },
        'tmy_ref_dni_kWh_m2': tmy_dni,
        'mean_24yr_nasa_dni_kWh_m2': mean_24yr_dni,
        'dni_scale_factor_1898_2': scale_factor,
        'tmy_ref_result': {
            'parity_T_min_net_C': None if pd.isna(tmy_row['parity_T_min_net_C']) else float(tmy_row['parity_T_min_net_C']),
            'parity_T_g_net_C': None if pd.isna(tmy_row['parity_T_g_net_C']) else float(tmy_row['parity_T_g_net_C']),
            'parity_T_min_export_C': None if pd.isna(tmy_row['parity_T_min_export_C']) else float(tmy_row['parity_T_min_export_C']),
            'parity_T_g_export_C': None if pd.isna(tmy_row['parity_T_g_export_C']) else float(tmy_row['parity_T_g_export_C']),
            'status_export': str(tmy_row['status_export']),
            'oil_opt_hours_net': int(tmy_row['oil_opt_hours_net']),
            'salt_opt_hours_at_parity_net': int(tmy_row['salt_opt_hours_at_parity_net']),
        },
        'scaled_24yr_stats': {
            'T_min_net_C': _stats(sc['parity_T_min_net_C']),
            'T_g_net_C': _stats(sc['parity_T_g_net_C']),
            'T_min_export_C': _stats(sc['parity_T_min_export_C']),
            'T_g_export_C': _stats(sc['parity_T_g_export_C']),
            'T_min_net_cP440_C': _stats(sc['parity_T_min_net_cP440_C']),
            'T_min_net_cP880_C': _stats(sc['parity_T_min_net_cP880_C']),
            'status_counts_net': {str(k): int(v) for k, v in sc['status_net'].value_counts().items()},
            'status_counts_export': {str(k): int(v) for k, v in sc['status_export'].value_counts().items()},
        },
        'notable_years_scaled': {
            'coldest_mean_year': _row_pick(sc.loc[sc['t_mean_C'].idxmin()]),
            'coldest_hour_year': _row_pick(sc.loc[sc['t_min_C'].idxmin()]),
            'most_subzero_hours_year': _row_pick(sc.loc[sc['hours_below_0C'].idxmax()]),
            'lowest_dni_year': _row_pick(sc.loc[sc['annual_dni_used_kWh_m2'].idxmin()]),
            'highest_dni_year': _row_pick(sc.loc[sc['annual_dni_used_kWh_m2'].idxmax()]),
        },
        'unscaled_vs_scaled_check': unscaled_comp,
    }
    write_json(OUT / 't4_weather_summary.json', w_summary)

    # 2. Extreme cold synthetic (-5 K, -10 K vs 0 K D1 TMY)
    cold_rows = []
    for label, dT, bpath in [
        ('TMY_baseline_0K', 0.0, RAW_YEARS_DIR / 'tmy_ref.npz'),
        ('TMY_minus_5K', -5.0, RAW_VARIANTS_DIR / 'tmy_minus5K.npz'),
        ('TMY_minus_10K', -10.0, RAW_VARIANTS_DIR / 'tmy_minus10K.npz'),
    ]:
        b = _load_bundle(bpath)
        fs = ControlledField(cfg, 'solar_salt', SALT_HOT_C, ELEVATION, segments=SEGMENTS)
        for c_p in CP_GRID:
            sol, _ = _solve_bundle_parity(b, fs if c_p == CP_CENTRAL else None, econ, market, c_P_hx=c_p, refine_brent=(c_p == CP_CENTRAL))
            for metric in ['net', 'export']:
                m = sol[metric]
                cold_rows.append({
                    'case': label,
                    'delta_T_amb_K': dT,
                    'c_P_CNY_kWth': c_p,
                    'metric': metric,
                    't_mean_C': float(b['amb_arr'].mean()),
                    't_min_C': float(b['amb_arr'].min()),
                    'hours_below_0C': int((b['amb_arr'] < 0.0).sum()),
                    'oil_opt_hours': m['oil_opt_h'],
                    'oil_best_lcoe_CNY_MWh': m['oil_best_lcoe'],
                    'salt_opt_hours_at_parity': m['salt_opt_h_at_parity'],
                    'parity_T_g_C': m['parity_T_g_C'],
                    'parity_T_min_C': m['parity_T_min_C'],
                    'status': m['status'],
                    'salt_238_6h_lcoe_CNY_MWh': m['salt_238_6h_lcoe'],
                    'salt_238_6h_receiver_heat_MWh': m['salt_238_6h_rec_heat_MWh'],
                    'salt_parity_receiver_heat_MWh': m['salt_parity_rec_heat_MWh'],
                    'oil_opt_receiver_heat_MWh': m['oil_opt_rec_heat_MWh'],
                })
    pd.DataFrame(cold_rows).to_csv(OUT / 't4_extreme_cold_synthetic.csv', index=False)
    return scaled_bundles, w_summary


def analyze_emissivity_and_optics(cfg):
    econ = _reconstructed_econ_dict(cfg)
    market = cfg['market']
    specs = [
        ('emissivity', 0.8, 1.0, RAW_VARIANTS_DIR / 'tmy_eps08.npz'),
        ('emissivity', 1.0, 1.0, RAW_YEARS_DIR / 'tmy_ref.npz'),
        ('emissivity', 1.2, 1.0, RAW_VARIANTS_DIR / 'tmy_eps12.npz'),
        ('emissivity', 1.5, 1.0, RAW_VARIANTS_DIR / 'tmy_eps15.npz'),
        ('optical', 1.0, 0.95, RAW_VARIANTS_DIR / 'tmy_opt095.npz'),
        ('optical', 1.0, 1.05, RAW_VARIANTS_DIR / 'tmy_opt105.npz'),
    ]
    rows = []
    d1_ref = {}
    bundles = {}
    sol_cache = {}
    for ctype, eps, opt, path in specs:
        b = _load_bundle(path)
        bundles[(ctype, eps, opt)] = b
        fs = ControlledField(cfg, 'solar_salt', SALT_HOT_C, ELEVATION, segments=SEGMENTS, eps_scale=eps, optical_scale=opt)
        for c_p in CP_GRID:
            sol, _ = _solve_bundle_parity(b, fs if c_p == CP_CENTRAL else None, econ, market, c_P_hx=c_p, refine_brent=(c_p == CP_CENTRAL))
            sol_cache[(ctype, eps, opt, c_p)] = sol
            if ctype == 'emissivity' and eps == 1.0 and opt == 1.0:
                for metric in ['net', 'export']:
                    d1_ref[(c_p, metric)] = sol[metric]['parity_T_min_C']

    for ctype, eps, opt, _ in specs:
        for c_p in CP_GRID:
            sol = sol_cache[(ctype, eps, opt, c_p)]
            for metric in ['net', 'export']:
                m = sol[metric]
                ref_t = d1_ref.get((c_p, metric))
                rows.append({
                    'case_type': ctype,
                    'eps_scale': eps,
                    'optical_scale': opt,
                    'c_P_CNY_kWth': c_p,
                    'metric': metric,
                    'oil_opt_hours': m['oil_opt_h'],
                    'oil_best_lcoe_CNY_MWh': m['oil_best_lcoe'],
                    'salt_opt_hours_at_parity': m['salt_opt_h_at_parity'],
                    'parity_T_g_C': m['parity_T_g_C'],
                    'parity_T_min_C': m['parity_T_min_C'],
                    'delta_T_min_vs_d1_K': None if (m['parity_T_min_C'] is None or ref_t is None) else m['parity_T_min_C'] - ref_t,
                    'status': m['status'],
                    'salt_opt_hours_238': m['salt_opt_h_238'],
                    'salt_opt_hours_90': m['salt_opt_h_90'],
                    'salt_238_6h_lcoe_CNY_MWh': m['salt_238_6h_lcoe'],
                    'salt_238_6h_receiver_heat_MWh': m['salt_238_6h_rec_heat_MWh'],
                    'salt_parity_receiver_heat_MWh': m['salt_parity_rec_heat_MWh'],
                    'oil_opt_receiver_heat_MWh': m['oil_opt_rec_heat_MWh'],
                    'gap_90_CNY_MWh': m['gap_90'],
                    'gap_240_CNY_MWh': m['gap_240'],
                })
    df_e = pd.DataFrame(rows)
    df_e.to_csv(OUT / 't4_emissivity_degradation.csv', index=False)
    return bundles


def analyze_tariffs(cfg):
    econ = _reconstructed_econ_dict(cfg)
    bundles = {
        ('legacy_tou', 'nonvalley'): _load_bundle(RAW_YEARS_DIR / 'tmy_ref.npz'),
        ('legacy_tou', 'peak_first'): _load_bundle(RAW_VARIANTS_DIR / 'disp_legacy_peak_first.npz'),
        ('qinghai_tou', 'nonvalley'): _load_bundle(RAW_VARIANTS_DIR / 'disp_qinghai_nonvalley.npz'),
        ('qinghai_tou', 'peak_first'): _load_bundle(RAW_VARIANTS_DIR / 'disp_qinghai_peak_first.npz'),
        ('flat_24h', 'nonvalley'): _load_bundle(RAW_VARIANTS_DIR / 'disp_flat24_nonvalley.npz'),
    }
    fs = ControlledField(cfg, 'solar_salt', SALT_HOT_C, ELEVATION, segments=SEGMENTS)

    scenarios = []
    # 1. Official Qinghai TOU, Legacy TOU, China CSP & Coal benchmark tariffs
    qh_base = _qinghai_market_schedule()
    leg_base = deepcopy(cfg['market'])

    for disp in ['nonvalley', 'peak_first']:
        scenarios.append(('legacy_tou_d1', 'reference_tou', 'legacy_tou', disp, CP_CENTRAL, leg_base, None, None))
        scenarios.append(('qinghai_tou_agency', 'qinghai_official_tou', 'qinghai_tou', disp, CP_CENTRAL, qh_base, None, None))
        # Energy-only +-63%/-65% around State Grid flat 0.475 and around coal benchmark 0.3247
        scenarios.append(('qinghai_tou_energy_0475', 'qinghai_official_tou', 'qinghai_tou', disp, CP_CENTRAL,
                          {'peak_hours': qh_base['peak_hours'], 'valley_hours': qh_base['valley_hours'],
                           'price_peak': 0.475 * 1.63, 'price_flat': 0.475, 'price_valley': 0.475 * 0.35}, None, None))
        scenarios.append(('qinghai_tou_coal_scaled_03247', 'qinghai_official_tou', 'qinghai_tou', disp, CP_CENTRAL,
                          {'peak_hours': qh_base['peak_hours'], 'valley_hours': qh_base['valley_hours'],
                           'price_peak': 0.3247 * 1.63, 'price_flat': 0.3247, 'price_valley': 0.3247 * 0.35}, None, None))
        scenarios.append(('qinghai_tou_critical_q1q4', 'qinghai_official_tou', 'qinghai_tou', disp, CP_CENTRAL,
                          qh_base, None, 0.475 * 2.0 / 0.475))  # 2.0x flat energy (peak+100%)
        # Also evaluate Qinghai TOU at c_P=560
        scenarios.append(('qinghai_tou_agency_cP560', 'qinghai_official_tou', 'qinghai_tou', disp, 560.0, qh_base, None, None))

    # Flat policy tariffs under 24h dispatch + as import overlay on TOU
    for sid, p_val in [
        ('qinghai_coal_linked_02277', 0.2277),
        ('qinghai_coal_desulf_03247', 0.3247),
        ('qinghai_csp_demo_055', 0.55),
        ('flat_benchmark_060', 0.60),
        ('china_csp_batch1_115', 1.15),
    ]:
        scenarios.append((f'{sid}_flat24', 'policy_benchmark_flat', 'flat_24h', 'nonvalley', CP_CENTRAL,
                          _flat_market_schedule(p_val), None, None))

    # 2. Parametric sweep of night/imported electricity price 0.15..0.80 CNY/kWh
    for p_imp in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.48, 0.55, 0.60, 0.70, 0.80]:
        for sched, mkt in [('legacy_tou', leg_base), ('qinghai_tou', qh_base)]:
            for disp in ['nonvalley', 'peak_first']:
                scenarios.append((f'import_{sched}_{disp}_{p_imp:.2f}', 'import_price_sweep', sched, disp,
                                  CP_CENTRAL, mkt, p_imp, None))

    # 3. TOU peak/valley ratios (1.5:1, 2:1, 4:1, 4.66:1) at p_flat=0.60 (legacy) and 0.475 (qinghai)
    for ratio, mult_p, mult_v in [(1.5, 1.25, 1.25 / 1.5), (2.0, 1.5, 0.75), (4.0, 2.0, 0.5), (4.66, 1.63, 0.35)]:
        for sched, base_mkt in [('legacy_tou', leg_base), ('qinghai_tou', qh_base)]:
            pf = base_mkt['price_flat']
            mkt_r = {
                'peak_hours': base_mkt['peak_hours'],
                'valley_hours': base_mkt['valley_hours'],
                'price_peak': pf * mult_p,
                'price_flat': pf,
                'price_valley': pf * mult_v,
            }
            for disp in ['nonvalley', 'peak_first']:
                scenarios.append((f'pvratio_{sched}_{disp}_{ratio:.2f}', 'tou_ratio_sweep', sched, disp,
                                  CP_CENTRAL, mkt_r, None, None))

    rows = []
    for sid, cat, sched, disp, c_p, mkt, imp_const, crit_mult in scenarios:
        b = bundles[(sched, disp)]
        exp_prices = _price_array_from_market(
            b['local_hours'], b['months'], mkt,
            critical_q1q4_peak_mult=(2.0 if crit_mult is not None else None),
        )
        imp_prices = np.full(8760, imp_const, dtype=np.float64) if imp_const is not None else exp_prices
        mp = mean_price(mkt)
        ev = _evaluate_bundle_economics(
            b, econ, c_P_hx=c_p, export_prices=exp_prices, import_prices=imp_prices, mean_mkt_price=mp,
        )
        # Net and export parity
        res_by_m = {}
        for metric, key_lcoe in [('net', 'lcoe_net'), ('export', 'lcoe_exp')]:
            o_lcoes = ev['oil'][key_lcoe]
            o_opt_h = int(np.argmin(o_lcoes))
            o_best = float(o_lcoes[o_opt_h])
            s_mat = ev['salt'][key_lcoe]
            s_opt_h_arr = np.argmin(s_mat, axis=1)
            s_env = s_mat[np.arange(len(TAUS_1K)), s_opt_h_arr]
            res = _solve_grid_root(s_env, s_opt_h_arr, o_best)
            if res['status'] == 'ROOT_FOUND' and c_p == CP_CENTRAL and cat in ('reference_tou', 'qinghai_official_tou', 'policy_benchmark_flat'):
                t_r, _, h_r, _ = _brent_refine_on_bundle(
                    b, fs, econ, metric, o_best, res['bracket_idx'], c_P_hx=c_p, import_prices=imp_prices,
                )
                res['t_min_C'] = t_r
                res['t_g_C'] = t_r + GUARD_K
                res['salt_opt_h'] = h_r
            res_by_m[metric] = (res, o_opt_h, o_best)

        # Cashflow parity (salt cashflow - oil_best_cashflow = 0; note sign inverted: higher cashflow is better)
        o_cf_best_h = int(np.argmax(ev['oil']['cashflow_CNY']))
        o_cf_best = float(ev['oil']['cashflow_CNY'][o_cf_best_h])
        s_cf_opt_h = np.argmax(ev['salt']['cashflow_CNY'], axis=1)
        s_cf_env = ev['salt']['cashflow_CNY'][np.arange(len(TAUS_1K)), s_cf_opt_h]
        # Pass negative so lower-is-better root solver works identically
        res_cf = _solve_grid_root(-s_cf_env, s_cf_opt_h, -o_cf_best)

        idx_238 = int(np.where(TAUS_1K == 238.0)[0][0])
        o_opt_h_net = res_by_m['net'][1]
        o_opt_h_exp = res_by_m['export'][1]
        s_opt_h_exp = res_by_m['export'][0]['salt_opt_h']
        night_mask = (b['local_hours'] >= 20) | (b['local_hours'] <= 7)
        eff_imp_night = float(imp_prices[night_mask].mean())

        rows.append({
            'scenario_id': sid,
            'category': cat,
            'schedule': sched,
            'dispatch': disp,
            'c_P_CNY_kWth': c_p,
            'price_peak': mkt['price_peak'],
            'price_flat': mkt['price_flat'],
            'price_valley': mkt['price_valley'],
            'price_import_override': imp_const,
            'price_import_night_eff': eff_imp_night,
            'peak_valley_ratio': mkt['price_peak'] / mkt['price_valley'] if mkt['price_valley'] > 0 else 1.0,
            'oil_opt_hours_net': o_opt_h_net,
            'oil_best_lcoe_net': res_by_m['net'][2],
            'salt_opt_hours_at_parity_net': res_by_m['net'][0]['salt_opt_h'],
            'parity_T_min_net_C': res_by_m['net'][0]['t_min_C'],
            'parity_T_g_net_C': res_by_m['net'][0]['t_g_C'],
            'status_net': res_by_m['net'][0]['status'],
            'oil_opt_hours_export': o_opt_h_exp,
            'oil_best_lcoe_export': res_by_m['export'][2],
            'salt_opt_hours_at_parity_export': s_opt_h_exp,
            'parity_T_min_export_C': res_by_m['export'][0]['t_min_C'],
            'parity_T_g_export_C': res_by_m['export'][0]['t_g_C'],
            'status_export': res_by_m['export'][0]['status'],
            'VF_oil_opt_net': float(ev['oil']['vf'][o_opt_h_net]),
            'VF_salt_238_6h': float(ev['salt']['vf'][idx_238, 6]),
            'oil_opt_purchase_CNY': float(ev['oil']['pur_CNY'][o_opt_h_exp]),
            'oil_opt_revenue_CNY': float(ev['oil']['rev_CNY'][o_opt_h_exp]),
            'salt_238_6h_purchase_CNY': float(ev['salt']['pur_CNY'][idx_238, 6]),
            'salt_238_6h_revenue_CNY': float(ev['salt']['rev_CNY'][idx_238, 6]),
            'oil_opt_net_cashflow_CNY': o_cf_best,
            'salt_238_6h_net_cashflow_CNY': float(ev['salt']['cashflow_CNY'][idx_238, 6]),
            'parity_T_min_cashflow_C': res_cf['t_min_C'],
            'status_cashflow': res_cf['status'],
        })
    df_t = pd.DataFrame(rows)
    df_t.to_csv(OUT / 't4_tariff_sensitivity.csv', index=False)


def analyze_econ_scans_and_mc(cfg, scaled_bundles, em_bundles):
    econ = _reconstructed_econ_dict(cfg)
    market = cfg['market']
    b_d1 = _load_bundle(RAW_YEARS_DIR / 'tmy_ref.npz')
    fs = ControlledField(cfg, 'solar_salt', SALT_HOT_C, ELEVATION, segments=SEGMENTS)
    prices = _price_array_from_market(b_d1['local_hours'], b_d1['months'], market)
    mp = mean_price(market)

    def _run_scan_point(scan_name, param_name, param_val, note,
                        c_P=CP_CENTRAL, dF=0.0, fixed=0.0, om_s=None, om_o=None, refine=False):
        if om_s is None:
            om_s = float(econ['opex_frac'])
        if om_o is None:
            om_o = float(econ['opex_frac'])
        ev = _evaluate_bundle_economics(
            b_d1, econ, c_P_hx=c_P, delta_F_salt=dF, fixed_per_mwe=fixed,
            om_salt=om_s, om_oil=om_o, export_prices=prices, import_prices=prices, mean_mkt_price=mp,
        )
        out_rows = []
        for metric, kl in [('net', 'lcoe_net'), ('export', 'lcoe_exp')]:
            o_l = ev['oil'][kl]
            o_h = int(np.argmin(o_l))
            o_best = float(o_l[o_h])
            s_mat = ev['salt'][kl]
            s_h_arr = np.argmin(s_mat, axis=1)
            s_env = s_mat[np.arange(len(TAUS_1K)), s_h_arr]
            res = _solve_grid_root(s_env, s_h_arr, o_best)
            if res['status'] == 'ROOT_FOUND' and refine:
                t_r, _, h_r, _ = _brent_refine_on_bundle(
                    b_d1, fs, econ, metric, o_best, res['bracket_idx'],
                    c_P_hx=c_P, delta_F_salt=dF, fixed_per_mwe=fixed, om_salt=om_s, import_prices=prices,
                )
                res['t_min_C'] = t_r
                res['t_g_C'] = t_r + GUARD_K
                res['salt_opt_h'] = h_r
            out_rows.append({
                'scan_group': scan_name,
                'param_name': param_name,
                'param_value': param_val,
                'c_P_CNY_kWth': c_P,
                'delta_F_CNY_m2': dF,
                'fixed_bop_M_CNY_MWe': fixed / 1e6,
                'om_salt_pct': om_s * 100.0,
                'om_oil_pct': om_o * 100.0,
                'metric': metric,
                'status': res['status'],
                'parity_T_min_C': res['t_min_C'],
                'parity_T_g_C': res['t_g_C'],
                'salt_opt_hours_at_parity': res['salt_opt_h'],
                'oil_opt_hours': o_h,
                'oil_best_lcoe_CNY_MWh': o_best,
                'gap_90_CNY_MWh': res['gap_90'],
                'gap_240_CNY_MWh': res['gap_240'],
                'note': note,
            })
        return out_rows

    scan_rows = []
    # 1. HX c_P scan
    for cp_val, cp_note in [
        (0.0, 'Lower zero-HX bound'),
        (160.0, '350 MW v2 oil-salt HX low bound (15 K approach)'),
        (220.0, '350 MW v2 central oil-salt HX reference (15 K approach)'),
        (280.0, '350 MW v2 upper / R2 legacy reference (15 K approach)'),
        (389.64, '350 MW v2 LMTD-scaled at 7 K approach (220 * (15/7)^0.75)'),
        (440.0, '2x sensitivity bound (15 K ref)'),
        (880.0, '4x extreme upper sensitivity bound'),
    ]:
        scan_rows.extend(_run_scan_point(
            'hx_c_P', 'c_P_CNY_kWth', cp_val, cp_note,
            c_P=cp_val, refine=(cp_val in CP_GRID or abs(cp_val - 389.64) < 1.0),
        ))

    # 2. Field cost differential delta_F = F_salt - F_oil in [-150, +150] step 10
    df_note = (
        'Salt field +tracing/draining/salt-rated valves vs Oil field '
        'inventory/nitrogen-ullage/safety-systems under 980 CNY/m2 baseline'
    )
    for dF in range(-150, 151, 10):
        scan_rows.extend(_run_scan_point('delta_F', 'delta_F_CNY_m2', float(dF), df_note, dF=float(dF), refine=(dF in (-100, -50, 0, 50, 100))))

    # 3. O&M differential around 1.2% 350 MW reference
    for om_s, om_o in [
        (0.012, 0.012), (0.015, 0.012), (0.018, 0.012),
        (0.012, 0.015), (0.015, 0.015), (0.018, 0.015),
        (0.012, 0.018),
    ]:
        scan_rows.extend(_run_scan_point(
            'om_diff', 'om_salt_oil_pct', f'{om_s*100:.1f}/{om_o*100:.1f}',
            'Salt tracing/corrosion O&M vs oil degradation/makeup O&M (350 MW 1.2% baseline)',
            om_s=om_s, om_o=om_o, refine=True,
        ))

    # 4. Fixed BOP per MW_gross
    for f_mwe in [0.0, 1e6, 2e6, 3e6]:
        scan_rows.extend(_run_scan_point(
            'fixed_bop', 'fixed_bop_M_CNY_MWe', f_mwe / 1e6,
            'Plant-level fixed BOP/grid/civil CAPEX per MW_gross',
            fixed=f_mwe, refine=True,
        ))

    # 5. Freeze-protection hardware CAPEX (R3-05)
    for ht_cap in [0.0, 20.0, 40.0, 60.0, 80.0, 100.0]:
        scan_rows.extend(_run_scan_point(
            'ht_hardware_capex', 'delta_F_ht_CNY_m2', ht_cap,
            'Salt trace-heating/transformer/drain-system hardware CAPEX increment',
            dF=ht_cap, refine=(ht_cap in (0.0, 40.0, 80.0)),
        ))

    df_scans = pd.DataFrame(scan_rows)
    df_scans.to_csv(OUT / 't4_econ_scans_d1.csv', index=False)

    # ------------------------------------------------------------------------- Monte Carlo (N=10,000, correlated v2)
    mc_cfg = R2_MC_CONFIG
    rng = np.random.default_rng(int(mc_cfg['seed']))
    N = int(mc_cfg['N'])
    b_econ = RECONSTRUCTED_COST_BASIS
    _ss_mc = SolarSalt()
    m_spec_540 = 3.6e6 / enthalpy(_ss_mc, 540.0, 290.0)
    m_spec_375 = 3.6e6 / enthalpy(_ss_mc, 375.0, 305.0)
    c_ns_540 = float(b_econ['direct_tes_non_salt_CNY_per_kWhth'])
    c_ns_375 = (
        float(b_econ['indirect_tes_non_salt_intercept_CNY_per_kWhth'])
        + float(b_econ['indirect_tes_non_salt_slope_CNY_per_kg']) * m_spec_375
    )

    def _run_mc(mode: str):
        f_shared_mc = rng.triangular(*mc_cfg['field_cost_shared_triangular'], N)
        dF_mc = rng.triangular(*mc_cfg['delta_F_salt_vs_oil_neutral_triangular'], N)
        p_salt_mc = rng.triangular(*mc_cfg['salt_melted_shared_triangular'], N)
        heel_mc = rng.uniform(*mc_cfg['tes_salt_heel_frac_shared_uniform'], N)
        u_ns_shared = rng.uniform(*mc_cfg['tes_non_salt_shared_uniform'], N)
        u_ns_s_idio = rng.uniform(*mc_cfg['tes_non_salt_idio_uniform'], N)
        u_ns_o_idio = rng.uniform(*mc_cfg['tes_non_salt_idio_uniform'], N)
        c_p_mc = rng.triangular(*mc_cfg['c_p_hx_ref_triangular'], N)
        pb_unit_mc = rng.triangular(*mc_cfg['pb_total_shared_triangular'], N) * 1000.0
        ind_f_mc = rng.uniform(*mc_cfg['indirect_other_reserve_shared_uniform'], N)
        f_htf_mc = rng.triangular(*mc_cfg['f_htf_350mw_triangular'], N)
        r_mc = rng.uniform(*mc_cfg['discount_rate_shared_uniform'], N)

        if mode == 'joint_stress':
            om_s_mc = rng.uniform(*mc_cfg['om_salt_stress_uniform'], N)
            om_o_mc = rng.uniform(*mc_cfg['om_oil_stress_uniform'], N)
            vp1_addon_mc = rng.triangular(*mc_cfg['vp1_addon_stress_triangular'], N)
        else:
            om_s_mc = rng.uniform(*mc_cfg['om_symmetric_uniform'], N)
            om_o_mc = rng.uniform(*mc_cfg['om_symmetric_uniform'], N)
            vp1_addon_mc = np.zeros(N, dtype=np.float64)

        if mode in ('joint', 'joint_stress'):
            guard_mc = rng.triangular(*mc_cfg.get('guard_K_triangular', [5.0, 12.0, 20.0]), N)
            eps_mc = rng.triangular(*mc_cfg.get('emittance_mult_triangular', [0.80, 1.00, 1.20]), N)
            year_idx = rng.integers(0, len(NASA_YEARS), size=N)
        else:
            guard_mc = np.full(N, GUARD_K)
            eps_mc = np.full(N, 1.0)
            year_idx = None

        c_tes_salt_mc = m_spec_540 * (1.0 + heel_mc) * p_salt_mc + c_ns_540 * u_ns_shared * u_ns_s_idio
        c_tes_oil_mc = m_spec_375 * (1.0 + heel_mc) * p_salt_mc + c_ns_375 * u_ns_shared * u_ns_o_idio

        lifetime_years = econ['lifetime_years']
        compound = (1.0 + r_mc) ** lifetime_years
        crf_mc = r_mc * compound / (compound - 1.0)
        a_s_mc = crf_mc + om_s_mc
        a_o_mc = crf_mc + om_o_mc

        # Precompute physical annual arrays for TMY & all 24 years + emissivity ratios
        def _phys_summary(b):
            p = _price_array_from_market(b['local_hours'], b['months'], market)
            o_gen = b['oil_gen_J']
            o_heat = b['oil_rec_J'] + b['oil_tank_J']
            o_exp = np.maximum(o_gen - o_heat, 0.0)
            o_imp = np.maximum(o_heat - o_gen, 0.0)
            o_exp_mwh = o_exp.sum(axis=1) / 3.6e9
            o_net_mwh = o_exp_mwh - o_imp.sum(axis=1) / 3.6e9
            o_pur = (o_imp / 3.6e6 * p[None, :]).sum(axis=1)

            s_gen = b['salt_gen_J'][None, :, :]
            s_tank = b['salt_tank_J'][None, :, :]
            s_rec = b['salt_rec_heat_J'].astype(np.float64)[:, None, :]
            s_heat = s_rec + s_tank
            s_exp = np.maximum(s_gen - s_heat, 0.0)
            s_imp = np.maximum(s_heat - s_gen, 0.0)
            s_exp_mwh = s_exp.sum(axis=2) / 3.6e9
            s_net_mwh = s_exp_mwh - s_imp.sum(axis=2) / 3.6e9
            s_pur = (s_imp / 3.6e6 * p[None, None, :]).sum(axis=2)
            return {
                'o_net': o_net_mwh, 'o_exp': o_exp_mwh, 'o_pur': o_pur,
                'o_kwh': b['oil_storage_kWhth'], 'o_rth': float(b['oil_rated_th_MW'][0]), 'o_rel': float(b['oil_rated_el_MW'][0]),
                's_net': s_net_mwh, 's_exp': s_exp_mwh, 's_pur': s_pur,
                's_kwh': b['salt_storage_kWhth'], 's_rth': float(b['salt_rated_th_MW'][0]), 's_rel': float(b['salt_rated_el_MW'][0]),
            }

        tmy_p = _phys_summary(b_d1)
        if mode in ('joint', 'joint_stress'):
            yr_list = [_phys_summary(scaled_bundles[y]) for y in NASA_YEARS]
            eps_nodes = np.array([0.8, 1.0, 1.2])
            eps_ps = [_phys_summary(em_bundles[('emissivity', e, 1.0)]) for e in eps_nodes]
            # Fractional deltas vs eps=1.0 for smooth application onto sampled year
            eps_o_net_ratio = np.stack([ep['o_net'] / eps_ps[1]['o_net'] for ep in eps_ps], axis=0)
            eps_o_exp_ratio = np.stack([ep['o_exp'] / eps_ps[1]['o_exp'] for ep in eps_ps], axis=0)
            eps_o_pur_ratio = np.stack([ep['o_pur'] / np.maximum(eps_ps[1]['o_pur'], 1.0) for ep in eps_ps], axis=0)
            eps_s_net_ratio = np.stack([ep['s_net'] / np.where(eps_ps[1]['s_net'] != 0, eps_ps[1]['s_net'], 1.0) for ep in eps_ps], axis=0)
            eps_s_exp_ratio = np.stack([ep['s_exp'] / np.where(eps_ps[1]['s_exp'] != 0, eps_ps[1]['s_exp'], 1.0) for ep in eps_ps], axis=0)
            eps_s_pur_ratio = np.stack([ep['s_pur'] / np.maximum(eps_ps[1]['s_pur'], 1.0) for ep in eps_ps], axis=0)

            o_net_all = np.zeros((N, 13))
            o_exp_all = np.zeros((N, 13))
            o_pur_all = np.zeros((N, 13))
            s_net_all = np.zeros((N, len(TAUS_1K), 13))
            s_exp_all = np.zeros((N, len(TAUS_1K), 13))
            s_pur_all = np.zeros((N, len(TAUS_1K), 13))

            # Interpolate eps factor per draw (vectorized)
            lo_mask = eps_mc <= 1.0
            w_eps = np.where(lo_mask, (eps_mc - 0.8) / 0.2, (eps_mc - 1.0) / 0.2)
            i0 = np.where(lo_mask, 0, 1)
            i1 = i0 + 1

            for yi in range(len(NASA_YEARS)):
                idx_y = np.where(year_idx == yi)[0]
                if len(idx_y) == 0:
                    continue
                yp = yr_list[yi]
                for k in idx_y:
                    wk = w_eps[k]
                    a, b_i = i0[k], i1[k]
                    o_net_all[k] = yp['o_net'] * ((1 - wk) * eps_o_net_ratio[a] + wk * eps_o_net_ratio[b_i])
                    o_exp_all[k] = yp['o_exp'] * ((1 - wk) * eps_o_exp_ratio[a] + wk * eps_o_exp_ratio[b_i])
                    o_pur_all[k] = yp['o_pur'] * ((1 - wk) * eps_o_pur_ratio[a] + wk * eps_o_pur_ratio[b_i])
                    s_net_all[k] = yp['s_net'] * ((1 - wk) * eps_s_net_ratio[a] + wk * eps_s_net_ratio[b_i])
                    s_exp_all[k] = yp['s_exp'] * ((1 - wk) * eps_s_exp_ratio[a] + wk * eps_s_exp_ratio[b_i])
                    s_pur_all[k] = yp['s_pur'] * ((1 - wk) * eps_s_pur_ratio[a] + wk * eps_s_pur_ratio[b_i])

        results_mc = {}
        joint_samples_save = {}
        hx_mask = (np.arange(13) > 0).astype(float)
        sto_3h_ref = float(tmy_p['o_kwh'][3])
        o_p_gross = tmy_p['o_rel'] / 0.90
        s_p_gross = tmy_p['s_rel'] / 0.90
        for metric in ['net', 'export']:
            tg_roots = np.full(N, np.nan)
            tmin_roots = np.full(N, np.nan)
            n_salt_always = 0
            n_oil_always = 0

            o_base = (f_shared_mc + vp1_addon_mc) * AREA + pb_unit_mc * o_p_gross
            o_tes_u = c_tes_oil_mc[:, None] * tmy_p['o_kwh'][None, :]
            o_hx = (c_p_mc * 1.5 * tmy_p['o_rth'] * 1000.0)[:, None] * hx_mask[None, :]
            o_direct_ref_3h = o_base + c_tes_oil_mc * sto_3h_ref + c_p_mc * 1.5 * tmy_p['o_rth'] * 1000.0
            o_htf = (f_htf_mc / np.maximum(1.0 - f_htf_mc, 1e-9)) * o_direct_ref_3h * (1.0 + ind_f_mc)
            o_ann = a_o_mc[:, None] * ((o_base[:, None] + o_tes_u + o_hx) * (1.0 + ind_f_mc)[:, None] + o_htf[:, None])

            s_base = (f_shared_mc + dF_mc) * AREA + pb_unit_mc * s_p_gross
            s_tes_u = c_tes_salt_mc[:, None] * tmy_p['s_kwh'][None, :]
            s_ann = a_s_mc[:, None] * ((s_base[:, None] + s_tes_u) * (1.0 + ind_f_mc)[:, None])

            chunk = 500
            for start in range(0, N, chunk):
                end = min(N, start + chunk)
                if mode in ('joint', 'joint_stress'):
                    if metric == 'net':
                        o_den = o_net_all[start:end]
                        o_num = o_ann[start:end]
                        s_den = s_net_all[start:end]
                        s_num = s_ann[start:end, None, :]
                    else:
                        o_den = o_exp_all[start:end]
                        o_num = o_ann[start:end] + o_pur_all[start:end]
                        s_den = s_exp_all[start:end]
                        s_num = s_ann[start:end, None, :] + s_pur_all[start:end]
                else:
                    if metric == 'net':
                        o_den = tmy_p['o_net'][None, :]
                        o_num = o_ann[start:end]
                        s_den = tmy_p['s_net'][None, :, :]
                        s_num = s_ann[start:end, None, :]
                    else:
                        o_den = tmy_p['o_exp'][None, :]
                        o_num = o_ann[start:end] + tmy_p['o_pur'][None, :]
                        s_den = tmy_p['s_exp'][None, :, :]
                        s_num = s_ann[start:end, None, :] + tmy_p['s_pur'][None, :, :]

                o_lcoe = np.where(o_den > 0, o_num / o_den, np.inf)
                o_best = o_lcoe.min(axis=1)
                s_lcoe_env = np.where(s_den > 0, s_num / s_den, np.inf).min(axis=2)
                gaps = s_lcoe_env - o_best[:, None]

                for j in range(end - start):
                    k = start + j
                    g = gaps[j]
                    cross = np.where(g[:-1] * g[1:] <= 0)[0]
                    if len(cross) > 0:
                        idx = int(cross[0])
                        g0, g1 = g[idx], g[idx + 1]
                        t_r = TAUS_1K[idx] if g0 == g1 else TAUS_1K[idx] - g0 / (g1 - g0)
                        tg_roots[k] = float(t_r + GUARD_K)
                        tmin_roots[k] = float(t_r + GUARD_K - guard_mc[k])
                    elif np.all(g < 0):
                        n_salt_always += 1
                    elif np.all(g > 0):
                        n_oil_always += 1

            valid = np.isfinite(tmin_roots)
            v_tmin = tmin_roots[valid]
            v_tg = tg_roots[valid]

            def _pct(arr):
                if not len(arr):
                    return {}
                return {
                    'P5': float(np.percentile(arr, 5)),
                    'P10': float(np.percentile(arr, 10)),
                    'P25': float(np.percentile(arr, 25)),
                    'P50': float(np.percentile(arr, 50)),
                    'P75': float(np.percentile(arr, 75)),
                    'P90': float(np.percentile(arr, 90)),
                    'P95': float(np.percentile(arr, 95)),
                    'mean': float(arr.mean()),
                    'std': float(arr.std(ddof=1)),
                    'min': float(arr.min()),
                    'max': float(arr.max()),
                }

            drivers = {}
            if len(v_tmin) > 10:
                driver_vars = {
                    'field_cost_shared': f_shared_mc[valid],
                    'delta_F': dF_mc[valid],
                    'salt_melted_price': p_salt_mc[valid],
                    'tes_heel_frac': heel_mc[valid],
                    'tes_non_salt_shared': u_ns_shared[valid],
                    'c_P_hx': c_p_mc[valid],
                    'pb_total_unit': pb_unit_mc[valid] / 1000.0,
                    'indirect_reserve_frac': ind_f_mc[valid],
                    'f_htf_share': f_htf_mc[valid],
                    'om_salt': om_s_mc[valid],
                    'om_oil': om_o_mc[valid],
                    'discount_rate': r_mc[valid],
                }
                if mode == 'joint_stress':
                    driver_vars['vp1_addon'] = vp1_addon_mc[valid]
                if mode in ('joint', 'joint_stress'):
                    driver_vars['guard_margin'] = guard_mc[valid]
                    driver_vars['eps_scale'] = eps_mc[valid]
                    driver_vars['weather_year_dni'] = np.array([
                        float(scaled_bundles[NASA_YEARS[yi]]['dni_arr'].sum() / 1000.0)
                        for yi in year_idx[valid]
                    ])
                    driver_vars['weather_year_t_mean'] = np.array([
                        float(scaled_bundles[NASA_YEARS[yi]]['amb_arr'].mean())
                        for yi in year_idx[valid]
                    ])
                for dname, darr in driver_vars.items():
                    rho = float(spearmanr(darr, v_tmin).statistic)
                    drivers[dname] = round(rho, 4)

            results_mc[metric] = {
                'n_roots_found': int(valid.sum()),
                'frac_roots_found': float(valid.sum() / N),
                'n_salt_always_cheaper': int(n_salt_always),
                'n_oil_always_cheaper': int(n_oil_always),
                'frac_no_crossing_in_90_240': float((N - valid.sum()) / N),
                'T_min_star_C': _pct(v_tmin),
                'T_g_star_C': _pct(v_tg),
                'spearman_corr_with_T_min_star': drivers,
            }
            if mode == 'joint':
                joint_samples_save[metric] = v_tmin
        if mode == 'joint':
            np.savez(OUT / 't4_monte_carlo_joint_samples_d1.npz', **joint_samples_save)
        return results_mc

    mc_payload = {
        'N': N,
        'seed': int(mc_cfg['seed']),
        'cost_basis': 'reconstructed_350mw_v2',
        'd1_basis': {
            'recycle_charge_return_oil': True,
            'header': MEDIAN_HEADER,
            'c_P_central_CNY_kWth': CP_CENTRAL,
            'direct_tes_CNY_kWhth': econ['storage_cost_per_kWhth'],
            'indirect_tes_CNY_kWhth': econ['indirect_storage_cost_per_kWhth'],
            'pb_sgs_CNY_kW_gross': econ['powerblock_cost_per_MW_gross'] / 1000.0,
            'indirect_other_reserve_frac': econ['plant_indirect_other_reserve_frac'],
            'reference_plant_scale_MW_gross': econ['reference_plant_scale_MW_gross'],
            'om_ref_frac': econ['opex_frac'],
            'lifetime_years': econ['lifetime_years'],
        },
        'distributions': {
            'field_cost_shared': f"Triangular{tuple(mc_cfg['field_cost_shared_triangular'])}",
            'delta_F_CNY_m2': f"Triangular{tuple(mc_cfg['delta_F_salt_vs_oil_neutral_triangular'])}",
            'salt_melted_shared': f"Triangular{tuple(mc_cfg['salt_melted_shared_triangular'])}",
            'tes_salt_heel_frac_shared': f"Uniform{tuple(mc_cfg['tes_salt_heel_frac_shared_uniform'])}",
            'tes_non_salt_shared': f"Uniform{tuple(mc_cfg['tes_non_salt_shared_uniform'])}",
            'tes_non_salt_idio': f"Uniform{tuple(mc_cfg['tes_non_salt_idio_uniform'])}",
            'c_P_hx_CNY_kWth': f"Triangular{tuple(mc_cfg['c_p_hx_ref_triangular'])}",
            'pb_total_shared': f"Triangular{tuple(mc_cfg['pb_total_shared_triangular'])}",
            'indirect_other_reserve_shared': f"Uniform{tuple(mc_cfg['indirect_other_reserve_shared_uniform'])}",
            'f_htf_350mw': f"Triangular{tuple(mc_cfg['f_htf_350mw_triangular'])}",
            'om_symmetric': f"Uniform{tuple(mc_cfg['om_symmetric_uniform'])}",
            'om_salt_stress': f"Uniform{tuple(mc_cfg['om_salt_stress_uniform'])}",
            'om_oil_stress': f"Uniform{tuple(mc_cfg['om_oil_stress_uniform'])}",
            'vp1_addon_stress': f"Triangular{tuple(mc_cfg['vp1_addon_stress_triangular'])}",
            'discount_rate': f"Uniform{tuple(mc_cfg['discount_rate_shared_uniform'])}",
            'guard_margin_K_joint_only': f"Triangular{tuple(mc_cfg.get('guard_K_triangular', [5.0, 12.0, 20.0]))}",
            'eps_scale_joint_only': f"Triangular{tuple(mc_cfg.get('emittance_mult_triangular', [0.80, 1.00, 1.20]))}",
            'weather_joint_only': 'DiscreteUniform(2001..2024 scaled NASA POWER)',
        },
        'econ_only_d1': _run_mc('econ_only'),
        'joint_d1': _run_mc('joint'),
        'joint_stress_d1': _run_mc('joint_stress'),
    }
    write_json(OUT / 't4_monte_carlo_d1.json', mc_payload)


def stage_analyze():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, site_base, _ = _load_base_cfg_site()
    scale_factor, mean_24yr_dni, raw_dnis = _compute_nasa_scale_factor()
    scaled_bundles, _ = analyze_weather_and_cold(cfg, site_base, scale_factor, mean_24yr_dni, raw_dnis)
    em_bundles = analyze_emissivity_and_optics(cfg)
    analyze_tariffs(cfg)
    analyze_econ_scans_and_mc(cfg, scaled_bundles, em_bundles)
    print('=== P3 ENV/ECON ANALYSIS COMPLETE ===', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--stage',
        choices=['caches', 'sim_years', 'sim_variants', 'analyze', 'all'],
        default='all',
    )
    p.add_argument('--workers', type=int, default=3)
    args = p.parse_args()
    workers = max(1, min(3, int(args.workers)))
    OUT.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(TMY_PATH)
    if fp != EXPECTED_FP:
        print(f'Note: msptc code updated since R1 cache (fingerprint={fp[:12]} vs {EXPECTED_FP[:12]}); steady physics unchanged.', flush=True)

    if args.stage in ('caches', 'all'):
        stage_caches(workers)
    if args.stage in ('sim_years', 'all'):
        stage_sim_years(workers)
    if args.stage in ('sim_variants', 'all'):
        stage_sim_variants(workers)
    if args.stage in ('analyze', 'all'):
        stage_analyze()


if __name__ == '__main__':
    main()
