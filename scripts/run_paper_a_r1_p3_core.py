"""P3 Core Simulations & D1 Reference Scenario Library for Paper A (energies-4709879).

Produces all P3 Core deliverables under results/paper_a_energies_r1/p3_core/ and
field caches under results/paper_a_energies_r1/cache/core_*.npz.

Usage (repository root, with max_workers<=3):
    /Users/henry/miniconda3/bin/python3 -m scripts.run_paper_a_r1_p3_core --stage all --workers 3
    /Users/henry/miniconda3/bin/python3 -m scripts.run_paper_a_r1_p3_core --stage pricing --c-p-lit 350.0 --workers 3
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from multiprocessing import Pool
import os
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from msptc.economics import crf
from msptc.io import load_config
from msptc.paper_a_cost_basis import RECONSTRUCTED_COST_BASIS, htf_reference_loop_capex
from msptc.paper_a_revision import ControlledField, DrainConfig, FieldPoint, ReceiverStandby, annual
from msptc.solar import dni_clear_sky, incidence_angle, solar_position
from msptc.weather import load_tmy3
from scripts.run_paper_a_cost_sensitivity import MULT
from scripts.run_paper_a_revision import field_series, fingerprint, write_json
from scripts.run_system_annual import _clearsky_records

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/paper_a_energies_r1/p3_core'
CACHE_DIR = ROOT / 'results/paper_a_energies_r1/cache'
CELLS_DIR = OUT / '_cells'
WEATHER_PATH = ROOT / 'data/CHN_QH_GEERMU_TMY3.csv'
WP3_LIB_CSV = ROOT / 'results/paper_a_revision/wp3/wp3-physical-library.csv'
SEG_CACHE_DIR = ROOT / 'results/paper_a_revision/segment-convergence'

EXPECTED_FP = '1ddd35f507564176d4c16eb37a50ab29950c28810e959a8bd8377f9da64c9a53'
MEDIAN_HEADER = {'length_m': 60.0, 'U_W_mK': 0.4, 'inventory_m3': 3.0}

AREA = 3462.0
L_LOOP = 600.0
SEGMENTS = 16
ELEVATION = 2801.0
GUARD_K = 12.0
SALT_HOT_C = 540.0
OIL_HOT_C = 390.0
OIL_MIN_C = 12.0
HOURS_GRID = list(range(13))
COARSE_HOURS = [0, 3, 6, 9, 12]
TAUS_1K = [float(t) for t in range(90, 241)]
TAUS_COARSE = sorted(set(range(90, 241, 5)) | {110.0, 126.0, 160.0, 200.0, 220.0, 238.0})
ROOT_TOL_C = 0.01
ROOT_TOL_CNY = 0.01

KEEP_COLS = [
    'net_MWh', 'export_MWh', 'import_MWh', 'purchase_CNY', 'revenue_CNY',
    'storage_kWhth', 'rated_thermal_MW', 'rated_electric_MW',
    'CAPEX_CNY', 'annual_cost_CNY', 'LCOE_net_CNY_MWh', 'LCOE_export_CNY_MWh',
    'VF', 'eta_annual', 'eta_exergy',
    'receiver_heat_MWh', 'tank_heat_MWh', 'tes_freeze_MWh', 'recirc_tes_MWh',
    'pump_MWh', 'startup_MWh', 'tank_loss_MWh', 'charge_MWh', 'discharge_MWh',
    'dumped_MWh', 'hx_unstored_MWh', 'generated_MWh', 'cooling_MWh',
    'max_tes_residual_J', 'max_field_energy_residual_J',
    'inventory_gap_MWhth', 'system_inventory_gap_MWhth',
]

_G = {}


def _load_tmy_and_site():
    cfg = load_config(str(ROOT / 'config/default.json'))
    tmy = load_tmy3(str(WEATHER_PATH))
    site = {**cfg['site'], **tmy.site}
    records_tmy = [(r.dt_utc, r.dni, r.t_amb_C, r.wind) for r in tmy.records]
    return cfg, site, records_tmy


def _clear_records(site):
    return [
        (
            dt,
            dni_clear_sky(solar_position(dt, site).zenith_deg, site)
            if solar_position(dt, site).zenith_deg < 88 else 0.0,
            amb,
            wind,
        )
        for dt, _, amb, wind in _clearsky_records(2023, 10, 3)
    ]


def _cache_path(tag: str) -> Path:
    return CACHE_DIR / f'core_{tag}.npz'


def _attach_point_memo(field, weather, site):
    """Exact pure-function memoization for field.point on a fixed ControlledField instance."""
    if getattr(field, '_memo_attached', False):
        return field
    orig_point = field.point
    memo = {}
    for dt_utc, dni, ambient, wind, pt in weather:
        sun = solar_position(dt_utc, site)
        angle = incidence_angle(sun, site.get('axis', 'NS'))
        allowed = sun.zenith_deg < 88 and angle < 75 and dni >= 50
        memo[(float(dni), float(angle), float(ambient), float(wind), bool(allowed), float(field.cold))] = pt

    def memo_point(dni, angle, ambient, wind, allowed=True, T_in=None):
        tin = field.cold if T_in is None else float(T_in)
        key = (float(dni), float(angle), float(ambient), float(wind), bool(allowed), tin)
        res = memo.get(key)
        if res is None:
            res = orig_point(dni, angle, ambient, wind, allowed, T_in=T_in)
            if len(memo) < 250000:
                memo[key] = res
        return res

    field.point = memo_point
    field._memo_attached = True
    return field


def _load_or_build_field(cfg, site, records, fluid, hot, elev, scale, tag):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cpath = _cache_path(tag)
    fp = fingerprint(WEATHER_PATH)
    # Reuse existing 1ddd35f5... 16seg TMY caches if available
    if not cpath.exists() and tag in ('solar_salt_540_2801_tmy', 'therminol_vp1_390_2801_tmy'):
        seg_src = SEG_CACHE_DIR / f'field-{fluid}-16seg-{fp[:12]}.npz'
        if seg_src.exists():
            shutil.copy2(seg_src, cpath)
    field = ControlledField(cfg, fluid, hot, elev, segments=SEGMENTS, optical_scale=scale)
    weather = field_series(field, records, site, cpath)
    ref = ControlledField(cfg, fluid, hot, ELEVATION, segments=SEGMENTS, optical_scale=1.0)
    rating = ref.point(900, 0, 25, 3).Q_W / 2.5
    _attach_point_memo(field, weather, site)
    return field, weather, rating


def _build_cache_worker(task):
    tag, fluid, hot, elev, scale, weather_kind = task
    cfg, site, records_tmy = _load_tmy_and_site()
    records = records_tmy if weather_kind == 'tmy' else _clear_records(site)
    _load_or_build_field(cfg, site, records, fluid, hot, elev, scale, tag)
    return tag


def ensure_caches(workers: int):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [
        ('solar_salt_540_2801_tmy', 'solar_salt', SALT_HOT_C, 2801.0, 1.0, 'tmy'),
        ('therminol_vp1_390_2801_tmy', 'therminol_vp1', OIL_HOT_C, 2801.0, 1.0, 'tmy'),
        ('solar_salt_540_0_tmy', 'solar_salt', SALT_HOT_C, 0.0, 1.0, 'tmy'),
        ('therminol_vp1_390_0_tmy', 'therminol_vp1', OIL_HOT_C, 0.0, 1.0, 'tmy'),
        ('solar_salt_540_2801_clear', 'solar_salt', SALT_HOT_C, 2801.0, 1.0, 'clear'),
        ('therminol_vp1_390_2801_clear', 'therminol_vp1', OIL_HOT_C, 2801.0, 1.0, 'clear'),
        ('solar_salt_540_2801_opt095', 'solar_salt', SALT_HOT_C, 2801.0, 0.95, 'tmy'),
        ('solar_salt_540_2801_opt105', 'solar_salt', SALT_HOT_C, 2801.0, 1.05, 'tmy'),
        ('therminol_vp1_390_2801_opt095', 'therminol_vp1', OIL_HOT_C, 2801.0, 0.95, 'tmy'),
        ('therminol_vp1_390_2801_opt105', 'therminol_vp1', OIL_HOT_C, 2801.0, 1.05, 'tmy'),
    ]
    missing = [t for t in tasks if not _cache_path(t[0]).exists()]
    if not missing:
        print('All core field caches already present.', flush=True)
        return
    # Copy TMY base caches first if available
    fp = fingerprint(WEATHER_PATH)
    still_missing = []
    for t in missing:
        tag, fluid = t[0], t[1]
        if tag in ('solar_salt_540_2801_tmy', 'therminol_vp1_390_2801_tmy'):
            seg_src = SEG_CACHE_DIR / f'field-{fluid}-16seg-{fp[:12]}.npz'
            if seg_src.exists():
                shutil.copy2(seg_src, _cache_path(tag))
                continue
        still_missing.append(t)
    if still_missing:
        print(f'Building {len(still_missing)} core field caches with workers={workers}...', flush=True)
        with Pool(processes=min(workers, len(still_missing))) as pool:
            for done, tag in enumerate(pool.imap_unordered(_build_cache_worker, still_missing), 1):
                print(f'  cache {done}/{len(still_missing)}: {tag}', flush=True)


# ----------------------------------------------------------------------------- Precheck
def run_precheck():
    OUT.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(WEATHER_PATH)
    assert fp == EXPECTED_FP, f'Fingerprint mismatch: {fp} != {EXPECTED_FP}'
    cfg, site, records_tmy = _load_tmy_and_site()
    f_s, w_s, r_s = _load_or_build_field(cfg, site, records_tmy, 'solar_salt', SALT_HOT_C, ELEVATION, 1.0, 'solar_salt_540_2801_tmy')
    f_o, w_o, r_o = _load_or_build_field(cfg, site, records_tmy, 'therminol_vp1', OIL_HOT_C, ELEVATION, 1.0, 'therminol_vp1_390_2801_tmy')

    salt_6h, _ = annual(cfg, f_s, w_s, site, 6, 'steady', 238.0, GUARD_K, False, False, r_s)
    oil_3h, _ = annual(cfg, f_o, w_o, site, 3, 'steady', 12.0, GUARD_K, False, False, r_o)
    salt_6h_rec, _ = annual(cfg, f_s, w_s, site, 6, 'steady', 238.0, GUARD_K, False, False, r_s,
                            recycle_charge_return=True)

    salt_diff = abs(salt_6h['LCOE_net_CNY_MWh'] - salt_6h_rec['LCOE_net_CNY_MWh'])
    salt_heat_diff = abs(salt_6h['hx_unstored_MWh'] - salt_6h_rec['hx_unstored_MWh'])
    assert abs(salt_6h['LCOE_net_CNY_MWh'] - 905.5417124129461) < 1e-9
    assert abs(oil_3h['LCOE_net_CNY_MWh'] - 845.9761529129427) < 1e-9
    assert salt_diff < 1e-10 and salt_heat_diff == 0.0

    # Also spot-check wp3-physical-library.csv consistency if present
    wp3_max_diff = None
    if WP3_LIB_CSV.exists():
        wp3 = pd.read_csv(WP3_LIB_CSV)
        row_s = wp3[(wp3.fluid == 'solar_salt') & (wp3.tau_C == 238.0) & (wp3.hours == 6)].iloc[0]
        row_o = wp3[(wp3.fluid == 'therminol_vp1') & (wp3.hours == 3)].iloc[0]
        wp3_max_diff = max(
            abs(float(row_s['LCOE_net_CNY_MWh']) - salt_6h['LCOE_net_CNY_MWh']),
            abs(float(row_o['LCOE_net_CNY_MWh']) - oil_3h['LCOE_net_CNY_MWh']),
        )

    payload = {
        'fingerprint': fp,
        'expected_fingerprint': EXPECTED_FP,
        'fingerprint_ok': fp == EXPECTED_FP,
        'salt_238_6h_LCOE_net': float(salt_6h['LCOE_net_CNY_MWh']),
        'oil_12_3h_LCOE_net': float(oil_3h['LCOE_net_CNY_MWh']),
        'salt_recycle_charge_return_diff_LCOE': float(salt_diff),
        'salt_recycle_charge_return_diff_hx_unstored': float(salt_heat_diff),
        'wp3_spot_max_diff_LCOE': wp3_max_diff,
    }
    write_json(OUT / 'precheck.json', payload)
    print('PRECHECK OK:', json.dumps(payload, indent=2), flush=True)
    return payload


# ----------------------------------------------------------------------------- Worker helpers
def _init_tmy_worker():
    cfg, site, records_tmy = _load_tmy_and_site()
    f_s, w_s, r_s = _load_or_build_field(cfg, site, records_tmy, 'solar_salt', SALT_HOT_C, ELEVATION, 1.0, 'solar_salt_540_2801_tmy')
    f_o, w_o, r_o = _load_or_build_field(cfg, site, records_tmy, 'therminol_vp1', OIL_HOT_C, ELEVATION, 1.0, 'therminol_vp1_390_2801_tmy')
    _G['cfg'] = cfg
    _G['site'] = site
    _G['solar_salt'] = (f_s, w_s, r_s)
    _G['therminol_vp1'] = (f_o, w_o, r_o)


def _format_row(fluid, tau, hours, strategy, tes_supply, guard, recycle, header, res, extra=None):
    hdr = header or {}
    row = {
        'fluid': fluid,
        'tau_C': float(tau),
        'hours': int(hours),
        'minimum_C': float(res['minimum_C']),
        'guard_K': float(guard),
        'guard_C': float(res['guard_C']),
        'hot_C': float(res['hot_C']),
        'elevation_m': float(res['elevation_m']),
        'store_hot_C': float(res['store_hot_C']),
        'store_cold_C': float(res['store_cold_C']),
        'strategy': strategy,
        'tes_supply': bool(tes_supply),
        'recycle_charge_return': bool(recycle),
        'header_length_m': float(hdr.get('length_m', 0.0)),
        'header_U_W_mK': float(hdr.get('U_W_mK', 0.0)),
        'header_inventory_m3': float(hdr.get('inventory_m3', 0.0)),
    }
    row.update({k: float(res[k]) for k in KEEP_COLS})
    if extra:
        row.update(extra)
    return row


def _run_batch_task(task):
    batch_name, fluid, tau, hours_list, strategy, tes_supply, guard, recycle, header = task
    key_obj = {
        'batch': batch_name, 'fluid': fluid, 'tau': float(tau), 'hours': list(hours_list),
        'strategy': strategy, 'tes_supply': bool(tes_supply), 'guard': float(guard),
        'recycle': bool(recycle), 'header': header or {}, 'fp': EXPECTED_FP,
    }
    key = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()[:16]
    cfile = CELLS_DIR / batch_name / f'{key}.json'
    if cfile.exists():
        return json.loads(cfile.read_text(encoding='utf-8'))
    cfg, site = _G['cfg'], _G['site']
    if fluid in _G:
        field, weather, rating = _G[fluid]
    else:
        tag = 'solar_salt_540_2801_tmy' if fluid == 'solar_salt' else 'therminol_vp1_390_2801_tmy'
        hot = SALT_HOT_C if fluid == 'solar_salt' else OIL_HOT_C
        field, weather, rating = _get_loaded(tag, fluid, hot, ELEVATION, 1.0, 'tmy')
    rows = []
    for h in hours_list:
        res, _ = annual(
            cfg, field, weather, site, hours=h, strategy=strategy, minimum_C=float(tau),
            guard=float(guard), tes_supply=bool(tes_supply), detailed=False,
            rated_thermal_W=rating, recycle_charge_return=bool(recycle), header=header,
        )
        rows.append(_format_row(fluid, tau, h, strategy, tes_supply, guard, recycle, header, res))
    cfile.parent.mkdir(parents=True, exist_ok=True)
    write_json(cfile, rows)
    return rows


def _run_parallel_tasks(batch_name, tasks, workers, desc, pool=None):
    t0 = time.perf_counter()
    all_rows = []
    print(f'[{desc}] {len(tasks)} tau-groups, workers={workers}...', flush=True)
    if pool is not None:
        for done, rows in enumerate(pool.imap_unordered(_run_batch_task, tasks), 1):
            all_rows.extend(rows)
            if done % 25 == 0 or done == len(tasks):
                print(f'  [{desc}] {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)', flush=True)
    else:
        with Pool(processes=min(workers, max(1, len(tasks))), initializer=_init_tmy_worker) as own_pool:
            for done, rows in enumerate(own_pool.imap_unordered(_run_batch_task, tasks), 1):
                all_rows.extend(rows)
                if done % 25 == 0 or done == len(tasks):
                    print(f'  [{desc}] {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)', flush=True)
    return pd.DataFrame(all_rows)


# ----------------------------------------------------------------------------- Physical libraries
def build_libraries(workers: int):
    # Step 0: Inherited baseline (from WP3 library filtered to 90..240 1K integer grid + oil)
    wp3 = pd.read_csv(WP3_LIB_CSV)
    wp3_int = wp3[
        ((wp3['fluid'] == 'solar_salt') & (wp3['tau_C'].isin(TAUS_1K))) |
        (wp3['fluid'] == 'therminol_vp1')
    ].copy()
    wp3_int['guard_K'] = GUARD_K
    wp3_int['tes_supply'] = False
    wp3_int['header_length_m'] = 0.0
    wp3_int['header_U_W_mK'] = 0.0
    wp3_int['header_inventory_m3'] = 0.0
    wp3_int.to_csv(OUT / 'step0_baseline_library.csv', index=False)

    # Step 1: recycle_charge_return=True on oil, no header (chunked by 3 workers so memo hits across hours)
    oil_chunks = [[0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
    t_step1_oil = [
        ('step1_oil_recycle', 'therminol_vp1', OIL_MIN_C, chk, 'steady', False, GUARD_K, True, None)
        for chk in oil_chunks
    ]
    df_s1_oil = _run_parallel_tasks('step1_oil_recycle', t_step1_oil, workers, 'step1_oil_recycle')
    df_s0_salt = wp3_int[wp3_int['fluid'] == 'solar_salt'].copy()
    # Align columns cleanly
    common_cols = [c for c in df_s1_oil.columns if c in df_s0_salt.columns]
    df_step1 = pd.concat([df_s0_salt[common_cols], df_s1_oil[common_cols]], ignore_index=True)
    df_step1 = df_step1.sort_values(['fluid', 'tau_C', 'hours']).reset_index(drop=True)
    df_step1.to_csv(OUT / 'step1_recycle_only.csv', index=False)

    # D1 Physical Library: median header on both + recycle=True on oil (salt recycle is identical)
    t_d1_salt = [
        ('d1_steady_header', 'solar_salt', tau, HOURS_GRID, 'steady', False, GUARD_K, False, MEDIAN_HEADER)
        for tau in TAUS_1K
    ]
    t_d1_oil = [
        ('d1_steady_header', 'therminol_vp1', OIL_MIN_C, chk, 'steady', False, GUARD_K, True, MEDIAN_HEADER)
        for chk in oil_chunks
    ]
    df_d1 = _run_parallel_tasks('d1_steady_header', t_d1_salt + t_d1_oil, workers, 'd1_physical_library')
    df_d1 = df_d1.sort_values(['fluid', 'tau_C', 'hours']).reset_index(drop=True)
    df_d1.to_csv(OUT / 'd1_physical_library.csv', index=False)

    # Step 2 (header only): median header on both, recycle=False on oil
    t_s2_oil = [
        ('step2_oil_header_only', 'therminol_vp1', OIL_MIN_C, HOURS_GRID, 'steady', False, GUARD_K, False, MEDIAN_HEADER)
    ]
    df_s2_oil = _run_parallel_tasks('step2_oil_header_only', t_s2_oil, workers, 'step2_oil_header_only')
    df_d1_salt = df_d1[df_d1['fluid'] == 'solar_salt'].copy()
    df_step2 = pd.concat([df_d1_salt, df_s2_oil], ignore_index=True)
    df_step2 = df_step2.sort_values(['fluid', 'tau_C', 'hours']).reset_index(drop=True)
    df_step2.to_csv(OUT / 'step2_header_only.csv', index=False)

    # Sanity check closure on D1 library (recycle brentq xtol=1e-6 K gives ~20 J/h vs 3600 J/h tolerance)
    max_tes_res = float(df_d1['max_tes_residual_J'].max())
    max_fld_res = float(df_d1['max_field_energy_residual_J'].max())
    assert max_tes_res < 1e-4, f'TES residual too high: {max_tes_res}'
    assert max_fld_res < 5000.0, f'Field residual too high: {max_fld_res}'
    print(f'D1 library built: {len(df_d1)} rows, max_tes_res={max_tes_res:.2e}, max_fld_res={max_fld_res:.2e}', flush=True)


# ----------------------------------------------------------------------------- D1 Core Tables (physical)
def _init_multi_cache_worker():
    cfg, site, records_tmy = _load_tmy_and_site()
    _G['cfg'] = cfg
    _G['site'] = site
    _G['records_tmy'] = records_tmy
    _G['records_clear'] = _clear_records(site)
    _G['loaded'] = {}


def _get_loaded(tag, fluid, hot, elev, scale, weather_kind):
    if tag not in _G['loaded']:
        recs = _G['records_clear'] if weather_kind == 'clear' else _G['records_tmy']
        _G['loaded'][tag] = _load_or_build_field(_G['cfg'], _G['site'], recs, fluid, hot, elev, scale, tag)
    return _G['loaded'][tag]


def _run_custom_task(task):
    batch_name, tag, fluid, hot, elev, scale, weather_kind, min_c, hours_list, strat, recycle, hdr, detailed, extra = task
    key_obj = {
        'batch': batch_name, 'tag': tag, 'min_c': float(min_c), 'hours': list(hours_list),
        'strat': strat, 'recycle': bool(recycle), 'hdr': hdr or {}, 'detailed': bool(detailed),
        'extra': extra or {}, 'fp': EXPECTED_FP,
    }
    key = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()[:16]
    cfile = CELLS_DIR / batch_name / f'{key}.json'
    if cfile.exists():
        return json.loads(cfile.read_text(encoding='utf-8'))
    f, w, r = _get_loaded(tag, fluid, hot, elev, scale, weather_kind)
    cfg, site = _G['cfg'], _G['site']
    out_rows = []
    for h in hours_list:
        res, det = annual(
            cfg, f, w, site, hours=int(h), strategy=strat, minimum_C=float(min_c),
            guard=GUARD_K, tes_supply=False, detailed=bool(detailed),
            rated_thermal_W=r, recycle_charge_return=bool(recycle), header=hdr,
        )
        if detailed:
            det_df = pd.DataFrame(det)
            agg = det_df.groupby('month', as_index=False)[
                ['receiver_heat_J', 'tank_heat_J', 'generated_J', 'export_J', 'import_J', 'purchase_CNY', 'revenue_CNY']
            ].sum()
            agg['fluid'] = fluid
            agg['hours'] = int(h)
            agg['receiver_heat_MWh'] = agg['receiver_heat_J'] / 3.6e9
            agg['tank_heat_MWh'] = agg['tank_heat_J'] / 3.6e9
            agg['total_heat_MWh'] = agg['receiver_heat_MWh'] + agg['tank_heat_MWh']
            agg['generated_MWh'] = agg['generated_J'] / 3.6e9
            agg['export_MWh'] = agg['export_J'] / 3.6e9
            agg['import_MWh'] = agg['import_J'] / 3.6e9
            agg['net_MWh'] = agg['export_MWh'] - agg['import_MWh']
            out_rows.extend(agg[[
                'fluid', 'hours', 'month', 'receiver_heat_MWh', 'tank_heat_MWh',
                'total_heat_MWh', 'generated_MWh', 'export_MWh', 'import_MWh',
                'net_MWh', 'purchase_CNY', 'revenue_CNY',
            ]].to_dict('records'))
        else:
            out_rows.append(_format_row(fluid, min_c, h, strat, False, GUARD_K, recycle, hdr, res, extra=extra))
    cfile.parent.mkdir(parents=True, exist_ok=True)
    write_json(cfile, out_rows)
    return out_rows


def _run_custom_parallel(batch_name, tasks, workers, desc, pool=None):
    t0 = time.perf_counter()
    all_rows = []
    print(f'[{desc}] {len(tasks)} tasks, workers={workers}...', flush=True)
    if pool is not None:
        for done, rows in enumerate(pool.imap_unordered(_run_custom_task, tasks), 1):
            all_rows.extend(rows)
            if done % 15 == 0 or done == len(tasks):
                print(f'  [{desc}] {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)', flush=True)
    else:
        with Pool(processes=min(workers, max(1, len(tasks))), initializer=_init_multi_cache_worker) as own_pool:
            for done, rows in enumerate(own_pool.imap_unordered(_run_custom_task, tasks), 1):
                all_rows.extend(rows)
                if done % 15 == 0 or done == len(tasks):
                    print(f'  [{desc}] {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)', flush=True)
    return pd.DataFrame(all_rows)


def build_d1_core_tables_physical(workers: int, pool=None):
    cfg, site, records_tmy = _load_tmy_and_site()
    d1_lib = pd.read_csv(OUT / 'd1_physical_library.csv')

    # 1. Table 2 physical dataset (Clear/off, TMY/off, TMY/steady, TMY/steady +-5% optical, 0..12 h)
    # Reuse TMY/steady scale=1.0 directly from d1_physical_library.csv
    d1_tmy_steady_s = d1_lib[(d1_lib['fluid'] == 'solar_salt') & (d1_lib['tau_C'] == 238.0)].copy()
    d1_tmy_steady_o = d1_lib[(d1_lib['fluid'] == 'therminol_vp1')].copy()
    d1_tmy_steady_s['weather'] = 'tmy'
    d1_tmy_steady_s['optical_scale'] = 1.0
    d1_tmy_steady_o['weather'] = 'tmy'
    d1_tmy_steady_o['optical_scale'] = 1.0

    specs = [
        ('clear', 'none', 1.0, 'solar_salt', SALT_HOT_C, 238.0, False, 'solar_salt_540_2801_clear'),
        ('clear', 'none', 1.0, 'therminol_vp1', OIL_HOT_C, OIL_MIN_C, True, 'therminol_vp1_390_2801_clear'),
        ('tmy', 'none', 1.0, 'solar_salt', SALT_HOT_C, 238.0, False, 'solar_salt_540_2801_tmy'),
        ('tmy', 'none', 1.0, 'therminol_vp1', OIL_HOT_C, OIL_MIN_C, True, 'therminol_vp1_390_2801_tmy'),
        ('tmy', 'steady', 0.95, 'solar_salt', SALT_HOT_C, 238.0, False, 'solar_salt_540_2801_opt095'),
        ('tmy', 'steady', 0.95, 'therminol_vp1', OIL_HOT_C, OIL_MIN_C, True, 'therminol_vp1_390_2801_opt095'),
        ('tmy', 'steady', 1.05, 'solar_salt', SALT_HOT_C, 238.0, False, 'solar_salt_540_2801_opt105'),
        ('tmy', 'steady', 1.05, 'therminol_vp1', OIL_HOT_C, OIL_MIN_C, True, 'therminol_vp1_390_2801_opt105'),
    ]
    t2_tasks = []
    oil_chunks_t2 = [[0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
    for weather_name, strat, scale, fluid, hot, min_c, recycle, tag in specs:
        if recycle:
            for chk in oil_chunks_t2:
                t2_tasks.append(('t2_phys', tag, fluid, hot, ELEVATION, scale, weather_name,
                                 min_c, chk, strat, recycle, MEDIAN_HEADER, False,
                                 {'weather': weather_name, 'optical_scale': scale}))
        else:
            t2_tasks.append(('t2_phys', tag, fluid, hot, ELEVATION, scale, weather_name,
                             min_c, HOURS_GRID, strat, recycle, MEDIAN_HEADER, False,
                             {'weather': weather_name, 'optical_scale': scale}))
    t2_new = _run_custom_parallel('t2_phys', t2_tasks, workers, 'table2_physical_d1', pool=pool)
    t2_all = pd.concat([t2_new, d1_tmy_steady_s, d1_tmy_steady_o], ignore_index=True)
    t2_all.to_csv(OUT / 'table2_physical_d1.csv', index=False)

    # 2. Monthly heating (detailed=True for salt 0..12 h and oil 2..6 h under D1)
    m_tasks = [
        ('monthly_phys', 'solar_salt_540_2801_tmy', 'solar_salt', SALT_HOT_C, ELEVATION, 1.0, 'tmy',
         238.0, HOURS_GRID, 'steady', False, MEDIAN_HEADER, True, None),
        ('monthly_phys', 'therminol_vp1_390_2801_tmy', 'therminol_vp1', OIL_HOT_C, ELEVATION, 1.0, 'tmy',
         OIL_MIN_C, [2, 3, 4, 5, 6], 'steady', True, MEDIAN_HEADER, True, None),
    ]
    _run_custom_parallel('monthly_phys', m_tasks, workers, 'monthly_heating_d1', pool=pool).to_csv(
        OUT / 'monthly_heating_physical_d1.csv', index=False
    )

    # 3. Air density 0 m vs 2801 m on D1 Corrected Reference Scenario (reuse 2801m from table2)
    air_2801 = t2_all[(t2_all['weather'] == 'tmy') & (t2_all['optical_scale'] == 1.0)].copy()
    air_tasks = []
    for fluid, hot, min_c, recycle in [
        ('solar_salt', SALT_HOT_C, 238.0, False),
        ('therminol_vp1', OIL_HOT_C, OIL_MIN_C, True),
    ]:
        tag = f'{fluid}_{int(hot)}_0_tmy'
        for strat in ['none', 'steady']:
            hrs = [2, 3, 4, 5, 6] if recycle else HOURS_GRID
            air_tasks.append(('air_phys', tag, fluid, hot, 0.0, 1.0, 'tmy',
                              min_c, hrs, strat, recycle, MEDIAN_HEADER, False, None))
    air_0 = _run_custom_parallel('air_phys', air_tasks, workers, 'air_density_d1', pool=pool)
    pd.concat([air_0, air_2801], ignore_index=True).to_csv(OUT / 'air_density_physical_d1.csv', index=False)

    # 4. Normalized freeze-protection metrics (receiver-only vs receiver+header; read directly from step1 & d1 libraries)
    step1_lib = pd.read_csv(OUT / 'step1_recycle_only.csv')
    pts_s = np.load(_cache_path('solar_salt_540_2801_tmy'))['points']
    pts_o = np.load(_cache_path('therminol_vp1_390_2801_tmy'))['points']
    non_col_map = {
        'solar_salt': int((pts_s[:, 6] == 0).sum()),
        'therminol_vp1': int((pts_o[:, 6] == 0).sum()),
    }
    norm_rows = []
    for fluid, min_c, h_ref in [('solar_salt', 238.0, 6), ('therminol_vp1', OIL_MIN_C, 5)]:
        r_rec = step1_lib[(step1_lib['fluid'] == fluid) & (step1_lib['tau_C'] == min_c) & (step1_lib['hours'] == h_ref)].iloc[0]
        r_hdr = d1_lib[(d1_lib['fluid'] == fluid) & (d1_lib['tau_C'] == min_c) & (d1_lib['hours'] == h_ref)].iloc[0]
        n_nc = non_col_map[fluid]
        q_rec = float(r_rec['receiver_heat_MWh'])
        q_tot = float(r_hdr['receiver_heat_MWh'])
        q_hdr = q_tot - q_rec
        L_hdr = MEDIAN_HEADER['length_m']
        for mode, q_val, L_ref in [
            ('receiver_only', q_rec, L_LOOP),
            ('receiver_plus_header_per_receiver_m', q_tot, L_LOOP),
            ('receiver_plus_header_per_total_m', q_tot, L_LOOP + L_hdr),
            ('header_increment_only', q_hdr, L_hdr),
        ]:
            norm_rows.append({
                'fluid': fluid,
                'minimum_C': min_c,
                'guard_C': min_c + GUARD_K,
                'scope': mode,
                'heat_MWh_yr': q_val,
                'ref_length_m': L_ref,
                'aperture_area_m2': AREA,
                'per_length_kWh_m_yr': q_val * 1000.0 / L_ref,
                'per_aperture_kWh_m2_yr': q_val * 1000.0 / AREA,
                'non_collecting_hours': n_nc,
                'mean_standby_power_W_m': q_val * 1e6 / (n_nc * L_ref),
                'mean_standby_power_W_m2': q_val * 1e6 / (n_nc * AREA),
            })
    pd.DataFrame(norm_rows).to_csv(OUT / 'normalized_freeze_metrics_d1.csv', index=False)
    print('D1 core physical tables built.', flush=True)


# ----------------------------------------------------------------------------- T1 Full Scans (physical)
def build_t1_physical(workers: int, pool=None):
    # 1. Four policies physical library on both D1 header basis and receiver-only basis
    # Steady is already in d1_physical_library.csv and step0_baseline_library.csv.
    # Recirc is independent of tau_C (T_loop = T_cold - 0.5*10 = 285 C).
    tasks = []
    for basis, hdr, rec_oil in [('d1_header', MEDIAN_HEADER, True), ('receiver_only', None, False)]:
        for strat, ts in [('transient', False), ('transient', True)]:
            if rec_oil:
                tasks.append((f't1_{basis}_{strat}_{int(ts)}', 'therminol_vp1', OIL_MIN_C, [0, 1, 2, 3, 4, 5, 6], strat, ts, GUARD_K, rec_oil, hdr))
            else:
                tasks.append((f't1_{basis}_{strat}_{int(ts)}', 'therminol_vp1', OIL_MIN_C, HOURS_GRID, strat, ts, GUARD_K, rec_oil, hdr))
            for tau in TAUS_COARSE:
                tasks.append((f't1_{basis}_{strat}_{int(ts)}', 'solar_salt', tau, HOURS_GRID, strat, ts, GUARD_K, False, hdr))
        # Salt recirc (13 hours at tau=238.0, independent of tau)
        tasks.append((f't1_{basis}_recirc', 'solar_salt', 238.0, HOURS_GRID, 'recirc', False, GUARD_K, False, hdr))

    df_t1_extra = _run_parallel_tasks('t1_policies_extra', tasks, workers, 't1_policies_extra', pool=pool)
    df_t1_extra.to_csv(OUT / 't1_policies_extra_physical.csv', index=False)

    # 2. Header sensitivity under steady and transient (coarse tau grid + 238 C)
    # Note: under steady, inventory_m3 has zero effect (only length_m * U_W_mK matters).
    # Under D1 c_P=280, oil optimum is ~5 h, so evaluate oil on [2, 3, 4, 5, 6] in one memoized chunk per combo.
    header_combos = [
        (0.0, 0.0, 0.0),
        (40.0, 0.40, 3.0),
        (60.0, 0.40, 3.0),
        (80.0, 0.40, 3.0),
        (60.0, 0.25, 3.0),
        (60.0, 0.62, 3.0),
        (60.0, 0.40, 0.0),
        (60.0, 0.40, 2.0),
        (60.0, 0.40, 4.0),
        (40.0, 0.25, 2.0),
        (80.0, 0.62, 4.0),
    ]
    hdr_tasks = []
    seen_steady_lu = set()
    taus_hdr_steady = [90.0, 110.0, 130.0, 150.0, 170.0, 190.0, 210.0, 238.0, 240.0]
    taus_hdr_trans = [90.0, 120.0, 150.0, 180.0, 210.0, 238.0, 240.0]
    for L_h, U_h, inv_h in header_combos:
        hdr = None if L_h == 0.0 else {'length_m': L_h, 'U_W_mK': U_h, 'inventory_m3': inv_h}
        for strat in ['steady', 'transient']:
            if strat == 'steady':
                lu = (L_h, U_h)
                if lu in seen_steady_lu:
                    continue
                seen_steady_lu.add(lu)
            hdr_tasks.append(('t1_hdr_sens', 'therminol_vp1', OIL_MIN_C, [2, 3, 4, 5, 6], strat, False, GUARD_K, True, hdr))
            tau_grid = taus_hdr_steady if strat == 'steady' else taus_hdr_trans
            for tau in tau_grid:
                hdr_tasks.append(('t1_hdr_sens', 'solar_salt', tau, HOURS_GRID, strat, False, GUARD_K, False, hdr))
    df_hdr_raw = _run_parallel_tasks('t1_hdr_sens', hdr_tasks, workers, 't1_header_sensitivity', pool=pool)
    # Replicate steady rows to inv_h=0, 2.0 and 4.0 for (60, 0.40) so every combo is present
    rep_rows = []
    for L_h, U_h, inv_h in header_combos:
        sub_s = df_hdr_raw[(df_hdr_raw['strategy'] == 'steady') &
                           (df_hdr_raw['header_length_m'] == L_h) &
                           (df_hdr_raw['header_U_W_mK'] == U_h)].copy()
        if len(sub_s) and float(sub_s['header_inventory_m3'].iloc[0]) != inv_h:
            sub_s['header_inventory_m3'] = inv_h
            rep_rows.append(sub_s)
    df_hdr = pd.concat([df_hdr_raw] + rep_rows, ignore_index=True) if rep_rows else df_hdr_raw
    df_hdr.to_csv(OUT / 't1_header_sensitivity_physical.csv', index=False)

    # 3. Oil inertia minimum_C in {12, 60, 90} C under transient vs steady (both bases)
    oil_tasks = []
    for basis, hdr, rec_oil in [('d1_header', MEDIAN_HEADER, True), ('receiver_only', None, False)]:
        for min_c in [12.0, 60.0, 90.0]:
            for strat in ['steady', 'transient']:
                hrs = [0, 1, 2, 3, 4, 5, 6] if rec_oil else HOURS_GRID
                oil_tasks.append((f't1_oil_{basis}', 'therminol_vp1', min_c, hrs, strat, False, GUARD_K, rec_oil, hdr))
    df_oil_inert = _run_parallel_tasks('t1_oil_inertia', oil_tasks, workers, 't1_oil_inertia', pool=pool)
    df_oil_inert.to_csv(OUT / 't1_oil_inertia_physical.csv', index=False)
    print('T1 physical scans complete.', flush=True)


# ----------------------------------------------------------------------------- Repricing & Root Solving
def _reconstructed_econ_dict(cfg: dict) -> dict:
    """Build 2025-2026 China 350 MW v2 component-built econ dict compatible with _price_series."""
    b = RECONSTRUCTED_COST_BASIS
    return {
        **cfg['economics'],
        'field_cost_per_m2': float(b['field_cost_per_m2']),
        'htf_oil_inventory_addon_CNY_per_m2': float(b.get('htf_oil_inventory_addon_CNY_per_m2', 0.0)),
        'storage_cost_per_kWhth': float(b['direct_tes_cost_per_kWhth']),
        'indirect_storage_cost_per_kWhth': float(b['indirect_tes_cost_per_kWhth_375_305']),
        'powerblock_cost_per_MW_gross': float(b['powerblock_total_CNY_per_MW_gross']),
        'plant_indirect_other_reserve_frac': float(b['plant_indirect_other_reserve_frac']),
        'reference_plant_scale_MW_gross': float(b['reference_plant_scale_MW_gross']),
        'opex_frac': float(b['opex_frac']),
        'discount_rate': float(b['discount_rate']),
        'lifetime_years': int(b['lifetime_years']),
        'drain_capex_tes_CNY_per_loop': float(b['drain_capex_tes_CNY_per_loop']),
        'drain_capex_0h_CNY_per_loop': float(b['drain_capex_0h_CNY_per_loop']),
        'use_gross_pb': True,
        'use_v2_350mw': True,
    }


def _price_series(df: pd.DataFrame, econ: dict, hx_mode: str, c_P_hx: float,
                  metric: str, field_delta_salt: float = 0.0,
                  fixed_per_mwe: float = 0.0, scale_hx_with_m_oil: bool = False,
                  m_oil_hx: float = 1.0,
                  drain_capex_tes_override: float | None = None,
                  drain_capex_0h_override: float | None = None) -> pd.Series:
    a = crf(econ['discount_rate'], econ['lifetime_years']) + econ['opex_frac']
    is_salt = df['fluid'] == 'solar_salt'
    oil_addon = float(econ.get('htf_oil_inventory_addon_CNY_per_m2', 0.0)) if econ.get('use_v2_350mw') else 0.0
    dF = np.where(is_salt, field_delta_salt, oil_addon)
    if econ.get('use_gross_pb'):
        aux = df['aux_frac'].to_numpy(dtype=float) if 'aux_frac' in df.columns else np.full(len(df), 0.10)
        p_gross = df['rated_electric_MW'].to_numpy(dtype=float) / np.maximum(1.0 - aux, 1e-6)
        pb_cost = (econ['powerblock_cost_per_MW_gross'] + fixed_per_mwe) * p_gross
    else:
        pb_cost = (econ['powerblock_cost_per_MW'] + fixed_per_mwe) * df['rated_electric_MW']
    capex_b = (econ['field_cost_per_m2'] + dF) * AREA + pb_cost
    c_s_unit = econ['storage_cost_per_kWhth']
    c_o_unit = econ.get('indirect_storage_cost_per_kWhth', c_s_unit)
    if hx_mode == 'capacity':
        c_tes = np.where(is_salt, c_s_unit,
                         c_o_unit + econ['oil_salt_hx_cost_per_kWhth'])
        hx_cost = np.zeros(len(df))
    elif hx_mode == 'power':
        c_tes = np.where(is_salt, c_s_unit, c_o_unit)
        hx_mult = m_oil_hx if scale_hx_with_m_oil else 1.0
        hx_cost = np.where((~is_salt) & (df['hours'] > 0),
                           c_P_hx * hx_mult * 1.5 * df['rated_thermal_MW'] * 1000.0, 0.0)
    else:
        raise ValueError(f'Unknown hx_mode: {hx_mode}')
    strat_arr = df['strategy'].astype(str).to_numpy() if 'strategy' in df.columns else np.array(['steady'] * len(df))
    d_tes = float(econ.get('drain_capex_tes_CNY_per_loop', 0.0) if drain_capex_tes_override is None else drain_capex_tes_override)
    d_0h = float(econ.get('drain_capex_0h_CNY_per_loop', 0.0) if drain_capex_0h_override is None else drain_capex_0h_override)
    drain_cost = np.where(strat_arr == 'drain_refill', np.where(df['hours'].to_numpy(dtype=float) > 0.0, d_tes, d_0h), 0.0)
    cap_direct = capex_b + c_tes * df['storage_kWhth'] + hx_cost + drain_cost
    if econ.get('use_v2_350mw'):
        ind_f = float(econ.get('plant_indirect_other_reserve_frac', 0.085))
        cap_excl_htf = cap_direct * (1.0 + ind_f)
        oil_sub = df[~is_salt]
        if len(oil_sub) > 0 and hx_mode == 'power':
            o_rth0 = float(oil_sub['rated_thermal_MW'].iloc[0])
            o_aux0 = float(oil_sub['aux_frac'].iloc[0]) if 'aux_frac' in oil_sub.columns else 0.10
            o_pg0 = float(oil_sub['rated_electric_MW'].iloc[0]) / max(1.0 - o_aux0, 1e-6)
            c_htf_ref = htf_reference_loop_capex(
                oil_r_th_MW=o_rth0,
                oil_p_gross_MW=o_pg0,
                plant_scale_MW_gross=float(econ.get('reference_plant_scale_MW_gross', 350.0)),
                basis=RECONSTRUCTED_COST_BASIS,
                c_P_hx=c_P_hx * (m_oil_hx if scale_hx_with_m_oil else 1.0),
                pb_sgs_per_MW_gross=float(econ['powerblock_cost_per_MW_gross'] + fixed_per_mwe),
                field_cost_oil=float(econ['field_cost_per_m2']),
                c_tes_oil=float(c_o_unit),
                indirect_frac=ind_f,
            )
        else:
            c_htf_ref = 0.0
        cap_total = cap_excl_htf + np.where(is_salt, 0.0, c_htf_ref)
    else:
        cap_total = cap_direct
    annual_cost = a * cap_total
    if metric == 'net':
        return pd.Series(np.where(df['net_MWh'] > 0, annual_cost / df['net_MWh'], np.inf), index=df.index)
    return pd.Series(np.where(df['export_MWh'] > 0, (annual_cost + df['purchase_CNY']) / df['export_MWh'], np.inf),
                     index=df.index)


def _best_oil(oil_df: pd.DataFrame, econ_oil: dict, hx_mode: str, c_P_hx: float, metric: str,
              hours_subset=None, fixed_per_mwe: float = 0.0,
              scale_hx_with_m_oil: bool = False, m_oil_hx: float = 1.0):
    sub = oil_df if hours_subset is None else oil_df[oil_df['hours'].isin(hours_subset)]
    lcoe = _price_series(sub, econ_oil, hx_mode, c_P_hx, metric, 0.0, fixed_per_mwe,
                         scale_hx_with_m_oil, m_oil_hx)
    idx = lcoe.idxmin()
    row = sub.loc[idx]
    return float(lcoe.loc[idx]), int(row['hours']), row


def _salt_envelope(salt_df: pd.DataFrame, econ_salt: dict, metric: str,
                   hours_subset=None, field_delta_salt: float = 0.0, fixed_per_mwe: float = 0.0):
    sub = salt_df if hours_subset is None else salt_df[salt_df['hours'].isin(hours_subset)].copy()
    sub = sub.copy()
    sub['lcoe'] = _price_series(sub, econ_salt, 'capacity', 0.0, metric, field_delta_salt, fixed_per_mwe)
    env_rows = []
    for tau, grp in sub.groupby('tau_C'):
        idx = grp['lcoe'].idxmin()
        r = grp.loc[idx]
        cands = grp.sort_values('hours')
        near = cands[cands['lcoe'] <= 1.001 * float(r['lcoe'])]['hours'].astype(int).tolist()
        env_rows.append({
            'tau_C': float(tau),
            'best_hours': int(r['hours']),
            'best_LCOE': float(r['lcoe']),
            'near_hours': near,
            'net_MWh': float(r['net_MWh']),
            'receiver_heat_MWh': float(r['receiver_heat_MWh']),
            'tank_heat_MWh': float(r['tank_heat_MWh']),
            'cand_lcoes': {int(rr['hours']): float(rr['lcoe']) for _, rr in cands.iterrows()},
        })
    return pd.DataFrame(env_rows).sort_values('tau_C').reset_index(drop=True)


def _find_brackets(env_df: pd.DataFrame, oil_best_lcoe: float):
    taus = env_df['tau_C'].values
    gaps = env_df['best_LCOE'].values - oil_best_lcoe
    brackets = []
    for i in range(len(taus)):
        if gaps[i] == 0.0:
            brackets.append((float(taus[i]), float(taus[i])))
        elif i + 1 < len(taus) and gaps[i] * gaps[i + 1] < 0.0:
            brackets.append((float(taus[i]), float(taus[i + 1])))
    if brackets:
        status = 'ROOT_FOUND' if len(brackets) == 1 else 'MULTIPLE_ROOTS'
    elif np.all(gaps < 0):
        status = 'SALT_ALWAYS_CHEAPER'
    elif np.all(gaps > 0):
        status = 'OIL_ALWAYS_CHEAPER'
    else:
        status = 'NO_CROSSING'
    return status, brackets, gaps


def _refine_live_root(cfg, site, field_s, weather_s, rating_s, econ_salt, metric,
                      oil_best_lcoe, lo, hi, strategy='steady', tes_supply=False,
                      guard=GUARD_K, header=MEDIAN_HEADER, cand_hours=None,
                      field_delta_salt=0.0, fixed_per_mwe=0.0, drain_cfg=None):
    hours_eval = cand_hours if cand_hours is not None else HOURS_GRID
    a = crf(econ_salt['discount_rate'], econ_salt['lifetime_years']) + econ_salt['opex_frac']
    c_s = econ_salt['storage_cost_per_kWhth']
    last = {}

    def gap_fn(tau):
        cands = {}
        for h in hours_eval:
            r, _ = annual(
                cfg, field_s, weather_s, site, hours=int(h), strategy=strategy,
                minimum_C=float(tau), guard=float(guard), tes_supply=bool(tes_supply),
                detailed=False, rated_thermal_W=rating_s, recycle_charge_return=False,
                header=header, drain_cfg=drain_cfg,
            )
            if econ_salt.get('use_gross_pb'):
                aux = float(r.get('aux_frac', cfg['powerblock']['parasitic_frac']))
                p_gross = r['rated_electric_MW'] / max(1.0 - aux, 1e-6)
                pb_cost = (econ_salt['powerblock_cost_per_MW_gross'] + fixed_per_mwe) * p_gross
            else:
                pb_cost = (econ_salt['powerblock_cost_per_MW'] + fixed_per_mwe) * r['rated_electric_MW']
            d_cost = 0.0
            if strategy == 'drain_refill':
                d_cost = float(econ_salt.get('drain_capex_tes_CNY_per_loop', 0.0) if h > 0 else econ_salt.get('drain_capex_0h_CNY_per_loop', 0.0))
            cap = (
                (econ_salt['field_cost_per_m2'] + field_delta_salt) * AREA
                + pb_cost
                + c_s * r['storage_kWhth']
                + d_cost
            )
            if econ_salt.get('use_v2_350mw'):
                cap *= (1.0 + float(econ_salt.get('plant_indirect_other_reserve_frac', 0.085)))
            ann_cost = a * cap
            if metric == 'net':
                L = ann_cost / r['net_MWh'] if r['net_MWh'] > 0 else float('inf')
            else:
                L = (ann_cost + r['purchase_CNY']) / r['export_MWh'] if r['export_MWh'] > 0 else float('inf')
            cands[int(h)] = (float(L), r)
        best_h = min(cands, key=lambda hh: cands[hh][0])
        best_L, best_r = cands[best_h]
        last['best_h'] = best_h
        last['best_L'] = best_L
        last['best_r'] = best_r
        last['cands'] = {hh: v[0] for hh, v in cands.items()}
        return best_L - oil_best_lcoe

    if lo == hi:
        g = gap_fn(lo)
        return float(lo), float(g), int(last['best_h']), last['best_r']
    root = float(brentq(gap_fn, lo, hi, xtol=ROOT_TOL_C, rtol=1e-12))
    g_root = float(gap_fn(root))
    return root, g_root, int(last['best_h']), last['best_r']


def _candidate_hours_for_bracket(env_df: pd.DataFrame, lo: float, hi: float, margin_cny: float = 5.0):
    sub = env_df[(env_df['tau_C'] >= lo - 1e-6) & (env_df['tau_C'] <= hi + 1e-6)]
    hrs = set()
    for _, r in sub.iterrows():
        best_L = r['best_LCOE']
        for h, L in r['cand_lcoes'].items():
            if L <= best_L + margin_cny:
                hrs.add(int(h))
    return sorted(hrs) if hrs else HOURS_GRID


def _solve_grid_and_refine(salt_df, oil_df, econ_s, econ_o, hx_mode, c_P_hx, metric,
                           cfg, site, f_s, w_s, r_s, strategy='steady', tes_supply=False,
                           guard=GUARD_K, header=MEDIAN_HEADER, refine_live=True,
                           hours_subset=None, field_delta_salt=0.0, fixed_per_mwe=0.0):
    oil_L, oil_h, oil_row = _best_oil(oil_df, econ_o, hx_mode, c_P_hx, metric, hours_subset, fixed_per_mwe)
    env = _salt_envelope(salt_df, econ_s, metric, hours_subset, field_delta_salt, fixed_per_mwe)
    status, brackets, gaps = _find_brackets(env, oil_L)
    root_C = None
    root_gap = None
    salt_opt_h = None
    root_res = None
    if brackets and refine_live:
        lo, hi = brackets[0]
        c_hrs = _candidate_hours_for_bracket(env, lo, hi)
        root_C, root_gap, salt_opt_h, root_res = _refine_live_root(
            cfg, site, f_s, w_s, r_s, econ_s, metric, oil_L, lo, hi,
            strategy=strategy, tes_supply=tes_supply, guard=guard, header=header,
            cand_hours=c_hrs, field_delta_salt=field_delta_salt, fixed_per_mwe=fixed_per_mwe,
        )
    elif brackets:
        lo, hi = brackets[0]
        g0 = float(env.loc[env['tau_C'] == lo, 'best_LCOE'].iloc[0] - oil_L)
        g1 = float(env.loc[env['tau_C'] == hi, 'best_LCOE'].iloc[0] - oil_L)
        root_C = lo if g0 == g1 else lo - g0 * (hi - lo) / (g1 - g0)
        salt_opt_h = int(env.loc[env['tau_C'] == lo, 'best_hours'].iloc[0])
    return {
        'status': status,
        'parity_T_min_C': root_C,
        'parity_T_g_C': None if root_C is None else root_C + guard,
        'root_gap_CNY_MWh': root_gap,
        'salt_opt_hours_at_parity': salt_opt_h,
        'oil_opt_hours': oil_h,
        'oil_best_lcoe': oil_L,
        'oil_row': oil_row,
        'gap_90_CNY_MWh': float(gaps[0]),
        'gap_90_pct': float(gaps[0] / oil_L * 100.0),
        'gap_240_CNY_MWh': float(gaps[-1]),
        'gap_240_pct': float(gaps[-1] / oil_L * 100.0),
        'salt_opt_hours_90': int(env.iloc[0]['best_hours']),
        'salt_opt_hours_240': int(env.iloc[-1]['best_hours']),
        'salt_lcoe_90': float(env.iloc[0]['best_LCOE']),
        'salt_lcoe_240': float(env.iloc[-1]['best_LCOE']),
        'env': env,
        'root_res': root_res,
    }


def _cost_grid_refine_worker(task):
    metric, ms, mo, lo, hi, c_hrs, c_P_hx, scale_hx = task
    cfg, site, f_s, w_s, r_s = _G['cfg'], _G['site'], _G['f_s'], _G['w_s'], _G['r_s']
    econ_base = _G['econ_base']
    econ_s = {**econ_base, 'storage_cost_per_kWhth': econ_base['storage_cost_per_kWhth'] * ms}
    oil_best_lcoe = _G['oil_best'][(metric, mo)]
    root_C, root_gap, salt_h, _ = _refine_live_root(
        cfg, site, f_s, w_s, r_s, econ_s, metric, oil_best_lcoe, lo, hi,
        strategy='steady', tes_supply=False, guard=GUARD_K, header=MEDIAN_HEADER,
        cand_hours=c_hrs,
    )
    return (metric, ms, mo, root_C, root_gap, salt_h)


def _init_cost_grid_worker(oil_best_dict, econ_base):
    cfg, site, records_tmy = _load_tmy_and_site()
    f_s, w_s, r_s = _load_or_build_field(cfg, site, records_tmy, 'solar_salt', SALT_HOT_C, ELEVATION, 1.0, 'solar_salt_540_2801_tmy')
    _G.update({'cfg': cfg, 'site': site, 'f_s': f_s, 'w_s': w_s, 'r_s': r_s,
               'oil_best': oil_best_dict, 'econ_base': econ_base})


def _drain_worker(task):
    batch_name, tau, hours_list, hdr, drain_cfg, extra = task
    key_obj = {
        'batch': batch_name, 'tau': float(tau), 'hours': list(hours_list),
        'hdr': hdr or {}, 'dc': drain_cfg.__dict__, 'extra': extra or {}, 'fp': EXPECTED_FP,
    }
    key = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()[:16]
    cfile = CELLS_DIR / batch_name / f'{key}.json'
    if cfile.exists():
        return json.loads(cfile.read_text(encoding='utf-8'))
    cfg, site = _G['cfg'], _G['site']
    field, weather, rating = _G['solar_salt']
    rows = []
    for h in hours_list:
        res, _ = annual(
            cfg, field, weather, site, hours=int(h), strategy='drain_refill',
            minimum_C=float(tau), guard=GUARD_K, tes_supply=False, detailed=False,
            rated_thermal_W=rating, recycle_charge_return=False, header=hdr,
            drain_cfg=drain_cfg,
        )
        assert res['max_salt_mass_residual_kg'] < 1e-9, f"Salt mass residual {res['max_salt_mass_residual_kg']}"
        assert res['max_tes_residual_J'] < 1e-4, f"TES residual {res['max_tes_residual_J']}"
        row = _format_row('solar_salt', tau, h, 'drain_refill', False, GUARD_K, False, hdr, res, extra=extra)
        for dk in (
            'solar_preheat_MWh', 'header_preheat_elec_MWh', 'air_comp_MWh',
            'refill_pump_MWh', 'drain_tank_cooling_MWh', 'drain_events',
            'drain_blocked_events', 'refill_events', 'refill_deferred_hours',
            'daytime_cloud_filled_hours', 'max_salt_mass_residual_kg', 'end_loop_state',
        ):
            row[dk] = res[dk]
        rows.append(row)
    cfile.parent.mkdir(parents=True, exist_ok=True)
    write_json(cfile, rows)
    return rows


def build_t1_drain_and_seg8(workers: int):
    """Run Strategy 5 (drain_refill) physical scan, selected-day audit, and 8-vs-16-segment recheck."""
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, site, records_tmy = _load_tmy_and_site()
    f_s, w_s, r_s = _load_or_build_field(cfg, site, records_tmy, 'solar_salt', SALT_HOT_C, ELEVATION, 1.0, 'solar_salt_540_2801_tmy')
    f_o, w_o, r_o = _load_or_build_field(cfg, site, records_tmy, 'therminol_vp1', OIL_MIN_C if False else OIL_HOT_C, ELEVATION, 1.0, 'therminol_vp1_390_2801_tmy')

    # 1. Selected-day hourly audit (Jan 13-16: cold clear + overcast/cloud-gap window) at tau=238, hours=6
    _, det = annual(
        cfg, f_s, w_s, site, hours=6, strategy='drain_refill', minimum_C=238.0,
        guard=GUARD_K, detailed=True, rated_thermal_W=r_s, header=MEDIAN_HEADER,
    )
    det_df = pd.DataFrame(det)
    det_df['hour_index'] = np.arange(len(det_df))
    sel_df = det_df[(det_df['hour_index'] >= 288) & (det_df['hour_index'] < 384)].copy()
    sel_df.to_csv(OUT / 't1_drain_selected_days.csv', index=False)

    # 2. Full Strategy 5 scan across TAUS_COARSE x 0..12 h (reference header + receiver_only) + parameter sensitivities at tau=238
    tasks = []
    dc_default = DrainConfig()
    for tau in TAUS_COARSE:
        tasks.append(('t1_drain_ref', tau, HOURS_GRID, MEDIAN_HEADER, dc_default, {'basis': 'ref_header', 'case': 'base'}))
        tasks.append(('t1_drain_rec_only', tau, HOURS_GRID, None, dc_default, {'basis': 'receiver_only', 'case': 'receiver_only'}))

    # Parameter sensitivity cases on ref_header (0..12 h at tau=238 plus coarse tau for key variants)
    sens_cases = [
        ('scope_receivers_only', DrainConfig(drain_scope='receivers_only')),
        ('residual_1pct', DrainConfig(residual_frac=0.01)),
        ('residual_5pct', DrainConfig(residual_frac=0.05)),
        ('valve_trace_0pct', DrainConfig(valve_trace_loss_frac=0.0)),
        ('valve_trace_15pct', DrainConfig(valve_trace_loss_frac=0.15)),
        ('air_04MPa', DrainConfig(air_pressure_gauge_MPa=0.4)),
        ('air_08MPa', DrainConfig(air_pressure_gauge_MPa=0.8)),
        ('no_cold_tank_upsize', DrainConfig(cold_tank_upsize_enabled=False)),
    ]
    for cname, dc in sens_cases:
        tasks.append(('t1_drain_sens', 238.0, HOURS_GRID, MEDIAN_HEADER, dc, {'basis': 'ref_header', 'case': cname}))

    all_rows = []
    print(f'[drain_refill] Running {len(tasks)} drain_refill tasks (workers={workers})...', flush=True)
    with Pool(processes=min(workers, max(1, len(tasks))), initializer=_init_tmy_worker) as pool:
        for done, rows in enumerate(pool.imap_unordered(_drain_worker, tasks), 1):
            all_rows.extend(rows)
            if done % 20 == 0 or done == len(tasks):
                print(f'  [drain_refill] {done}/{len(tasks)}', flush=True)
    drain_df = pd.DataFrame(all_rows)
    drain_df.to_csv(OUT / 't1_drain_refill_physical.csv', index=False)

    # 3. 8-segment vs 16-segment discretization recheck on reconstructed reference scenario
    f_s8, w_s8, r_s8 = _load_or_build_field(
        {**cfg}, site, records_tmy, 'solar_salt', SALT_HOT_C, ELEVATION, 1.0, 'solar_salt_540_2801_8seg_tmy'
    ) if False else (
        ControlledField(cfg, 'solar_salt', SALT_HOT_C, ELEVATION, segments=8),
        None,
        None,
    )
    f_o8 = ControlledField(cfg, 'therminol_vp1', OIL_HOT_C, ELEVATION, segments=8)
    w_s8 = field_series(f_s8, records_tmy, site, CACHE_DIR / 'core_solar_salt_540_2801_8seg_tmy.npz')
    r_s8 = f_s8.point(900, 0, 25, 3).Q_W / 2.5
    w_o8 = field_series(f_o8, records_tmy, site, CACHE_DIR / 'core_therminol_vp1_390_2801_8seg_tmy.npz')
    r_o8 = f_o8.point(900, 0, 25, 3).Q_W / 2.5
    _attach_point_memo(f_s8, w_s8, site)
    _attach_point_memo(f_o8, w_o8, site)

    econ_r2 = _reconstructed_econ_dict(cfg)
    # 8-seg oil (0..12 h, recycle=True, MEDIAN_HEADER) & 16-seg oil
    d1 = pd.read_csv(OUT / 'd1_physical_library.csv')
    d1_s = d1[d1['fluid'] == 'solar_salt'].copy()
    d1_o = d1[d1['fluid'] == 'therminol_vp1'].copy()

    o8_rows = []
    for h in HOURS_GRID:
        ro, _ = annual(cfg, f_o8, w_o8, site, hours=h, strategy='steady', minimum_C=OIL_MIN_C,
                       guard=GUARD_K, rated_thermal_W=r_o8, recycle_charge_return=True, header=MEDIAN_HEADER)
        o8_rows.append(_format_row('therminol_vp1', OIL_MIN_C, h, 'steady', False, GUARD_K, True, MEDIAN_HEADER, ro))
    o8_df = pd.DataFrame(o8_rows)
    s8_238_6, _ = annual(cfg, f_s8, w_s8, site, hours=6, strategy='steady', minimum_C=238.0,
                         guard=GUARD_K, rated_thermal_W=r_s8, recycle_charge_return=False, header=MEDIAN_HEADER)
    s16_238_6 = d1_s[(d1_s['tau_C'] == 238.0) & (d1_s['hours'] == 6)].iloc[0]
    o16_3 = d1_o[d1_o['hours'] == 3].iloc[0]
    o8_3 = o8_df[o8_df['hours'] == 3].iloc[0]

    # Solve 8-seg and 16-seg parity on reconstructed cost basis
    o16_L, o16_h, _ = _best_oil(d1_o, econ_r2, 'power', 280.0, 'net')
    o8_L, o8_h, _ = _best_oil(o8_df, econ_r2, 'power', 280.0, 'net')
    # Scan 8-seg salt around 195..205 C
    s8_rows = []
    for tau in range(195, 206):
        for h in [4, 5, 6, 7]:
            rs, _ = annual(cfg, f_s8, w_s8, site, hours=h, strategy='steady', minimum_C=float(tau),
                           guard=GUARD_K, rated_thermal_W=r_s8, recycle_charge_return=False, header=MEDIAN_HEADER)
            s8_rows.append(_format_row('solar_salt', float(tau), h, 'steady', False, GUARD_K, False, MEDIAN_HEADER, rs))
    s8_df = pd.DataFrame(s8_rows)
    res8 = _solve_grid_and_refine(s8_df, o8_df, econ_r2, econ_r2, 'power', 280.0, 'net',
                                  cfg, site, f_s8, w_s8, r_s8, refine_live=True)
    res16 = _solve_grid_and_refine(d1_s, d1_o, econ_r2, econ_r2, 'power', 280.0, 'net',
                                   cfg, site, f_s, w_s, r_s, refine_live=True)

    seg_payload = {
        'salt_6h_238_net_MWh_8seg': float(s8_238_6['net_MWh']),
        'salt_6h_238_net_MWh_16seg': float(s16_238_6['net_MWh']),
        'salt_net_rel_diff_pct': float((s8_238_6['net_MWh'] - s16_238_6['net_MWh']) / s16_238_6['net_MWh'] * 100.0),
        'oil_3h_net_MWh_8seg': float(o8_3['net_MWh']),
        'oil_3h_net_MWh_16seg': float(o16_3['net_MWh']),
        'oil_net_rel_diff_pct': float((o8_3['net_MWh'] - o16_3['net_MWh']) / o16_3['net_MWh'] * 100.0),
        'parity_T_min_net_8seg_C': res8['parity_T_min_C'],
        'parity_T_min_net_16seg_C': res16['parity_T_min_C'],
        'parity_shift_8_vs_16_K': float(res8['parity_T_min_C'] - res16['parity_T_min_C']),
    }
    write_json(OUT / 'segment_8_vs_16_recheck.json', seg_payload)
    print('Segment 8 vs 16 recheck:', json.dumps(seg_payload, indent=2), flush=True)


def run_pricing_and_analysis(c_p_lit: float, workers: int):
    cfg, site, records_tmy = _load_tmy_and_site()
    econ_legacy = cfg['economics']
    econ_r2 = _reconstructed_econ_dict(cfg)
    f_s, w_s, r_s = _load_or_build_field(cfg, site, records_tmy, 'solar_salt', SALT_HOT_C, ELEVATION, 1.0, 'solar_salt_540_2801_tmy')

    step0 = pd.read_csv(OUT / 'step0_baseline_library.csv')
    step1 = pd.read_csv(OUT / 'step1_recycle_only.csv')
    step2 = pd.read_csv(OUT / 'step2_header_only.csv')
    d1 = pd.read_csv(OUT / 'd1_physical_library.csv')

    def split_df(df):
        return df[df['fluid'] == 'solar_salt'].copy(), df[df['fluid'] == 'therminol_vp1'].copy()

    s0_s, s0_o = split_df(step0)
    s1_s, s1_o = split_df(step1)
    s2_s, s2_o = split_df(step2)
    d1_s, d1_o = split_df(d1)

    # 1. Cumulative Bridge Waterfall (Steps 0-3 legacy econ; Step 4 reconstructed 2025-2026 350 MW v2 cost basis)
    c_p_list = sorted(set([float(c_p_lit), 280.0, 440.0, 880.0]))
    wf_specs = [
        ('step0_inherited_baseline', s0_s, s0_o, 'capacity', 0.0, None, False, econ_legacy),
        ('step1_plus_oil_recycle', s1_s, s1_o, 'capacity', 0.0, None, True, econ_legacy),
        ('isolated_header_only', s2_s, s2_o, 'capacity', 0.0, MEDIAN_HEADER, False, econ_legacy),
        ('step2_recycle_plus_header', d1_s, d1_o, 'capacity', 0.0, MEDIAN_HEADER, True, econ_legacy),
    ]
    for cp in c_p_list:
        tag = 'lit' if abs(cp - c_p_lit) < 1e-6 else f'{int(round(cp))}'
        wf_specs.append((f'isolated_hx_power_cP_{tag}', s0_s, s0_o, 'power', cp, None, False, econ_legacy))
    for cp in c_p_list:
        tag = 'd1_reference_lit' if abs(cp - c_p_lit) < 1e-6 else f'd1_cP_{int(round(cp))}'
        wf_specs.append((tag, d1_s, d1_o, 'power', cp, MEDIAN_HEADER, True, econ_legacy))
    for cp in c_p_list:
        tag = 'r2_reconstructed_reference' if abs(cp - c_p_lit) < 1e-6 else f'r2_cP_{int(round(cp))}'
        wf_specs.append((tag, d1_s, d1_o, 'power', cp, MEDIAN_HEADER, True, econ_r2))

    wf_rows = []
    wf_json = {'c_p_lit_CNY_kWth': float(c_p_lit), 'steps': []}
    for name, sdf, odf, hx_mode, cp_val, hdr, rec, econ_use in wf_specs:
        for metric in ['net', 'export']:
            res = _solve_grid_and_refine(
                sdf, odf, econ_use, econ_use, hx_mode, cp_val, metric,
                cfg, site, f_s, w_s, r_s, strategy='steady', tes_supply=False,
                guard=GUARD_K, header=hdr, refine_live=True,
            )
            row_s6 = sdf[(sdf['tau_C'] == 238.0) & (sdf['hours'] == 6)].copy()
            s6_lcoe = float(_price_series(row_s6, econ_use, 'capacity', 0.0, metric).iloc[0])
            row_o3 = odf[odf['hours'] == 3].copy()
            o3_lcoe = float(_price_series(row_o3, econ_use, hx_mode, cp_val, metric).iloc[0])
            row_s238 = res['env'][res['env']['tau_C'] == 238.0].iloc[0]
            rec_row = {
                'step': name,
                'metric': metric,
                'hx_mode': hx_mode,
                'c_P_CNY_kWth': cp_val if hx_mode == 'power' else None,
                'recycle_charge_return': rec,
                'header_length_m': 0.0 if hdr is None else hdr['length_m'],
                'status': res['status'],
                'parity_T_min_C': res['parity_T_min_C'],
                'parity_T_g_C': res['parity_T_g_C'],
                'root_gap_CNY_MWh': res['root_gap_CNY_MWh'],
                'salt_opt_hours_at_parity': res['salt_opt_hours_at_parity'],
                'oil_opt_hours': res['oil_opt_hours'],
                'oil_best_LCOE_CNY_MWh': res['oil_best_lcoe'],
                'oil_3h_LCOE_CNY_MWh': o3_lcoe,
                'salt_238_6h_LCOE_CNY_MWh': s6_lcoe,
                'salt_238_opt_hours': int(row_s238['best_hours']),
                'salt_238_opt_LCOE_CNY_MWh': float(row_s238['best_LCOE']),
                'gap_90_CNY_MWh': res['gap_90_CNY_MWh'],
                'gap_240_CNY_MWh': res['gap_240_CNY_MWh'],
                'is_d1_lit_reference': (name == 'r2_reconstructed_reference'),
                'is_r2_reference': (name == 'r2_reconstructed_reference'),
            }
            wf_rows.append(rec_row)
            wf_json['steps'].append(rec_row)
    wf_df = pd.DataFrame(wf_rows)
    wf_df['parity_T_min_C'] = pd.to_numeric(wf_df['parity_T_min_C'], errors='coerce')
    wf_df['parity_T_g_C'] = pd.to_numeric(wf_df['parity_T_g_C'], errors='coerce')
    for metric in ['net', 'export']:
        base_t = wf_df[(wf_df['step'] == 'step0_inherited_baseline') & (wf_df['metric'] == metric)]['parity_T_min_C'].iloc[0]
        mask = wf_df['metric'] == metric
        wf_df.loc[mask, 'delta_T_vs_step0_K'] = wf_df.loc[mask, 'parity_T_min_C'] - base_t
    wf_df.to_csv(OUT / 'd1_bridge_waterfall.csv', index=False)
    write_json(OUT / 'd1_bridge_waterfall.json', wf_json)

    # All manuscript analyses below use the reconstructed 2025-2026 cost basis (econ_r2)!
    econ = econ_r2
    d1_ref_net = next(s for s in wf_json['steps'] if s['step'] == 'r2_reconstructed_reference' and s['metric'] == 'net')
    d1_ref_exp = next(s for s in wf_json['steps'] if s['step'] == 'r2_reconstructed_reference' and s['metric'] == 'export')

    # 2. Allowable system cost curve delta_Ca/Ca on D1 Reference Scenario
    oil_L_net = d1_ref_net['oil_best_LCOE_CNY_MWh']
    oil_L_exp = d1_ref_exp['oil_best_LCOE_CNY_MWh']
    env_net = _salt_envelope(d1_s, econ, 'net')
    env_exp = _salt_envelope(d1_s, econ, 'export')
    curve_df = pd.DataFrame({
        'tau_C': env_net['tau_C'],
        'T_g_C': env_net['tau_C'] + GUARD_K,
        'salt_opt_hours_net': env_net['best_hours'],
        'salt_LCOE_net_CNY_MWh': env_net['best_LCOE'],
        'oil_best_LCOE_net_CNY_MWh': oil_L_net,
        'delta_Ca_over_Ca_net': oil_L_net / env_net['best_LCOE'] - 1.0,
        'delta_Ca_over_Ca_net_pct': 100.0 * (oil_L_net / env_net['best_LCOE'] - 1.0),
        'salt_opt_hours_export': env_exp['best_hours'],
        'salt_LCOE_export_CNY_MWh': env_exp['best_LCOE'],
        'oil_best_LCOE_export_CNY_MWh': oil_L_exp,
        'delta_Ca_over_Ca_export': oil_L_exp / env_exp['best_LCOE'] - 1.0,
        'delta_Ca_over_Ca_export_pct': 100.0 * (oil_L_exp / env_exp['best_LCOE'] - 1.0),
    })
    curve_df.to_csv(OUT / 'allowable_cost_curve_d1.csv', index=False)

    # 3. Table 2 Annual Ranking on D1 Reference Scenario (both 0/3/6/9/12 and 0..12 h, plus +-5% optical)
    t2_phys = pd.read_csv(OUT / 'table2_physical_d1.csv')
    t2_rows = []
    cp_vals = []
    for cp in c_p_list:
        if all(abs(cp - prev) >= 1e-6 for prev in cp_vals):
            cp_vals.append(cp)
    for cp in cp_vals:
        cp_tag = 'lit' if abs(cp - c_p_lit) < 1e-6 else str(int(round(cp)))
        for grid_name, h_set in [('coarse_0_3_6_9_12', COARSE_HOURS), ('hourly_0_to_12', HOURS_GRID)]:
            for (w_name, strat, scale, fluid), grp in t2_phys.groupby(['weather', 'strategy', 'optical_scale', 'fluid']):
                sub = grp[grp['hours'].isin(h_set)].copy()
                for metric in ['net', 'export']:
                    lcoes = _price_series(sub, econ, 'power', cp, metric)
                    idx = lcoes.idxmin()
                    r = sub.loc[idx]
                    t2_rows.append({
                        'c_P_tag': cp_tag,
                        'c_P_CNY_kWth': cp,
                        'grid': grid_name,
                        'metric': metric,
                        'weather': w_name,
                        'strategy': strat,
                        'optical_scale': float(scale),
                        'fluid': fluid,
                        'best_hours': int(r['hours']),
                        'net_MWh': float(r['net_MWh']),
                        'export_MWh': float(r['export_MWh']),
                        'import_MWh': float(r['import_MWh']),
                        'receiver_heat_MWh': float(r['receiver_heat_MWh']),
                        'tank_heat_MWh': float(r['tank_heat_MWh']),
                        'LCOE_CNY_MWh': float(lcoes.loc[idx]),
                    })
    pd.DataFrame(t2_rows).to_csv(OUT / 'table2_annual_ranking_d1.csv', index=False)

    # 4. Monthly heating summary (6h salt, opt-h salt, 3h oil, opt-h oil)
    m_phys = pd.read_csv(OUT / 'monthly_heating_physical_d1.csv')
    salt_opt_h_238 = int(d1_ref_net['salt_238_opt_hours'])
    oil_opt_h = int(d1_ref_net['oil_opt_hours'])
    keep_pairs = [
        ('solar_salt', 6, 'salt_6h'),
        ('solar_salt', salt_opt_h_238, 'salt_opt_h'),
        ('therminol_vp1', 3, 'oil_3h'),
        ('therminol_vp1', oil_opt_h, 'oil_opt_h'),
    ]
    m_out = []
    for fluid, h_val, label in keep_pairs:
        sub = m_phys[(m_phys['fluid'] == fluid) & (m_phys['hours'] == h_val)].copy()
        sub['case_label'] = label
        m_out.append(sub)
    pd.concat(m_out, ignore_index=True).to_csv(OUT / 'monthly_heating_d1.csv', index=False)

    # 5. Air density 0 vs 2801 on D1
    air_phys = pd.read_csv(OUT / 'air_density_physical_d1.csv')
    air_rows = []
    for (fluid, strat, elev), grp in air_phys.groupby(['fluid', 'strategy', 'elevation_m']):
        target_h = 6 if fluid == 'solar_salt' else 3
        opt_h = salt_opt_h_238 if fluid == 'solar_salt' else oil_opt_h
        for label, h_val in [('fixed_ref_h', target_h), ('d1_opt_h', opt_h)]:
            r = grp[grp['hours'] == h_val].copy()
            l_net = float(_price_series(r, econ, 'power', c_p_lit, 'net').iloc[0])
            l_exp = float(_price_series(r, econ, 'power', c_p_lit, 'export').iloc[0])
            rr = r.iloc[0]
            air_rows.append({
                'fluid': fluid, 'strategy': strat, 'elevation_m': float(elev),
                'hours_mode': label, 'hours': int(h_val),
                'net_MWh': float(rr['net_MWh']),
                'generated_MWh': float(rr['generated_MWh']),
                'receiver_heat_MWh': float(rr['receiver_heat_MWh']),
                'tank_heat_MWh': float(rr['tank_heat_MWh']),
                'LCOE_net_CNY_MWh': l_net,
                'LCOE_export_CNY_MWh': l_exp,
            })
    air_df = pd.DataFrame(air_rows)
    air_df.to_csv(OUT / 'air_density_0_vs_2801_d1.csv', index=False)

    # 6. F4 Transferable Criterion on D1 Reference Scenario
    t2_s0_salt = t2_phys[(t2_phys['weather'] == 'tmy') & (t2_phys['strategy'] == 'none') &
                         (t2_phys['optical_scale'] == 1.0) & (t2_phys['fluid'] == 'solar_salt')].copy()
    t2_s0_salt['LCOE_net'] = _price_series(t2_s0_salt, econ, 'power', c_p_lit, 'net')
    f4_json = {'c_P_lit_CNY_kWth': float(c_p_lit), 'cases': {}}
    for cp in c_p_list:
        tag = 'd1_lit' if abs(cp - c_p_lit) < 1e-6 else f'cP_{int(round(cp))}'
        res_p = _solve_grid_and_refine(
            d1_s, d1_o, econ, econ, 'power', cp, 'net',
            cfg, site, f_s, w_s, r_s, refine_live=False,
        )
        # Use exact refined root for d1_lit
        t_star = d1_ref_net['parity_T_min_C'] if tag == 'd1_lit' else res_p['parity_T_min_C']
        h_star = d1_ref_net['salt_opt_hours_at_parity'] if tag == 'd1_lit' else res_p['salt_opt_hours_at_parity']
        oil_opt_lcoe = d1_ref_net['oil_best_LCOE_CNY_MWh'] if tag == 'd1_lit' else res_p['oil_best_lcoe']
        r_s0_6 = t2_s0_salt[t2_s0_salt['hours'] == 6].iloc[0]
        r_s0_opt = t2_s0_salt[t2_s0_salt['hours'] == (h_star or 6)].iloc[0]
        e_fp_pred_6 = float(r_s0_6['net_MWh']) * (1.0 - float(r_s0_6['LCOE_net']) / oil_opt_lcoe)
        e_fp_pred_opt = float(r_s0_opt['net_MWh']) * (1.0 - float(r_s0_opt['LCOE_net']) / oil_opt_lcoe)
        # Interpolate actual heating at t_star
        actual_rec = actual_tot = None
        if t_star is not None:
            env = res_p['env']
            lo_idx = env[env['tau_C'] <= t_star].index[-1]
            hi_idx = min(lo_idx + 1, len(env) - 1)
            w_int = 0.0 if hi_idx == lo_idx else (t_star - env.loc[lo_idx, 'tau_C']) / (env.loc[hi_idx, 'tau_C'] - env.loc[lo_idx, 'tau_C'])
            actual_rec = float((1 - w_int) * env.loc[lo_idx, 'receiver_heat_MWh'] + w_int * env.loc[hi_idx, 'receiver_heat_MWh'])
            actual_tot = float((1 - w_int) * (env.loc[lo_idx, 'receiver_heat_MWh'] + env.loc[lo_idx, 'tank_heat_MWh'])
                               + w_int * (env.loc[hi_idx, 'receiver_heat_MWh'] + env.loc[hi_idx, 'tank_heat_MWh']))
        s_base_238 = d1_s[(d1_s['tau_C'] == 238.0) & (d1_s['hours'] == 6)].iloc[0]
        f4_json['cases'][tag] = {
            'c_P_CNY_kWth': cp,
            'parity_T_min_C': t_star,
            'parity_T_g_C': None if t_star is None else t_star + GUARD_K,
            'salt_opt_hours_at_parity': h_star,
            'LCOE_oil_opt_CNY_MWh': oil_opt_lcoe,
            'E_s0_6h_MWh': float(r_s0_6['net_MWh']),
            'LCOE_s0_6h_CNY_MWh': float(r_s0_6['LCOE_net']),
            'E_FP_star_predicted_6h_MWh': e_fp_pred_6,
            'E_FP_star_predicted_optH_MWh': e_fp_pred_opt,
            'actual_receiver_plus_header_heat_at_parity_MWh': actual_rec,
            'actual_total_heat_at_parity_MWh': actual_tot,
            'baseline_238C_receiver_plus_header_heat_MWh': float(s_base_238['receiver_heat_MWh']),
            'ratio_E_FP_star_to_238C': e_fp_pred_opt / float(s_base_238['receiver_heat_MWh']),
        }
    write_json(OUT / 'f4_transferable_criterion_d1.json', f4_json)

    # 7. Cost Grid 49x2 (98 cells) on Reconstructed Reference Scenario + live Brent refinement + S/O gaps
    oil_best_cache = {}
    grid_rows = []
    refine_tasks = []
    for metric in ['net', 'export']:
        for mo in MULT:
            eo = {**econ, 'indirect_storage_cost_per_kWhth': econ['indirect_storage_cost_per_kWhth'] * mo}
            ob_lcoe, ob_h, _ = _best_oil(d1_o, eo, 'power', c_p_lit, metric)
            oil_best_cache[(metric, mo)] = ob_lcoe
            for ms in MULT:
                es = {**econ, 'storage_cost_per_kWhth': econ['storage_cost_per_kWhth'] * ms}
                env = _salt_envelope(d1_s, es, metric)
                status, brackets, gaps = _find_brackets(env, ob_lcoe)
                sb = env.loc[env['best_LCOE'].idxmin()]
                row = {
                    'metric': metric,
                    'salt_mult': float(ms),
                    'oil_mult': float(mo),
                    'c_s_CNY_kWhth': float(es['storage_cost_per_kWhth']),
                    'c_o_tank_CNY_kWhth': float(eo['indirect_storage_cost_per_kWhth']),
                    'c_P_hx_CNY_kWth': float(c_p_lit),
                    'status': status,
                    'oil_opt_hours': int(ob_h),
                    'oil_best_LCOE_CNY_MWh': float(ob_lcoe),
                    'salt_best_tau_C': float(sb['tau_C']),
                    'salt_best_hours': int(sb['best_hours']),
                    'salt_best_LCOE_CNY_MWh': float(sb['best_LCOE']),
                    'salt_opt_hours_90': int(env.iloc[0]['best_hours']),
                    'salt_opt_hours_240': int(env.iloc[-1]['best_hours']),
                    'gap_90_CNY_MWh': float(gaps[0]),
                    'gap_90_pct': float(gaps[0] / ob_lcoe * 100.0),
                    'gap_240_CNY_MWh': float(gaps[-1]),
                    'gap_240_pct': float(gaps[-1] / ob_lcoe * 100.0),
                    'n_brackets': len(brackets),
                }
                if brackets:
                    lo, hi = brackets[0]
                    c_hrs = _candidate_hours_for_bracket(env, lo, hi)
                    row['bracket_lo_C'] = lo
                    row['bracket_hi_C'] = hi
                    refine_tasks.append((metric, float(ms), float(mo), lo, hi, c_hrs, float(c_p_lit), False))
                else:
                    row['bracket_lo_C'] = None
                    row['bracket_hi_C'] = None
                grid_rows.append(row)

    print(f'Refining {len(refine_tasks)} bracketed cells in 49x2 cost grid (workers={workers})...', flush=True)
    refined_map = {}
    if refine_tasks:
        with Pool(processes=min(workers, len(refine_tasks)),
                  initializer=_init_cost_grid_worker, initargs=(oil_best_cache, econ)) as pool:
            for done, (m, ms, mo, r_c, r_g, s_h) in enumerate(pool.imap_unordered(_cost_grid_refine_worker, refine_tasks), 1):
                refined_map[(m, ms, mo)] = (r_c, r_g, s_h)
                if done % 15 == 0 or done == len(refine_tasks):
                    print(f'  refined {done}/{len(refine_tasks)}', flush=True)

    for row in grid_rows:
        key = (row['metric'], row['salt_mult'], row['oil_mult'])
        if key in refined_map:
            r_c, r_g, s_h = refined_map[key]
            row['parity_T_min_C'] = r_c
            row['parity_T_g_C'] = r_c + GUARD_K
            row['root_gap_CNY_MWh'] = r_g
            row['salt_opt_hours_at_parity'] = s_h
        else:
            row['parity_T_min_C'] = None
            row['parity_T_g_C'] = None
            row['root_gap_CNY_MWh'] = None
            row['salt_opt_hours_at_parity'] = None
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(OUT / 'cost_grid_49x2_d1.csv', index=False)
    so_df = grid_df[grid_df['status'].isin(['SALT_ALWAYS_CHEAPER', 'OIL_ALWAYS_CHEAPER'])].copy()
    so_df.to_csv(OUT / 'so_noncrossing_gaps_d1.csv', index=False)

    # 8. T1 Five Policies Parity (reference receiver+header & same-cost-basis receiver_only, net & export)
    t1_extra = pd.read_csv(OUT / 't1_policies_extra_physical.csv')
    hdr_phys = pd.read_csv(OUT / 't1_header_sensitivity_physical.csv')
    drain_phys = pd.read_csv(OUT / 't1_drain_refill_physical.csv')
    t1_rows = []
    for basis, hdr, steady_df in [
        ('d1_header', MEDIAN_HEADER, d1),
        ('receiver_only', None, step1),
    ]:
        hx_mode = 'power'
        cp_val = float(c_p_lit)
        oil_steady = steady_df[steady_df['fluid'] == 'therminol_vp1'].copy()
        if basis == 'd1_header':
            oil_tr_false = t1_extra[(t1_extra['fluid'] == 'therminol_vp1') & (t1_extra['strategy'] == 'transient') &
                                    (t1_extra['tes_supply'] == False) & (t1_extra['header_length_m'] == 60.0)].copy()
            oil_tr_true = t1_extra[(t1_extra['fluid'] == 'therminol_vp1') & (t1_extra['strategy'] == 'transient') &
                                   (t1_extra['tes_supply'] == True) & (t1_extra['header_length_m'] == 60.0)].copy()
        else:
            # Same-cost-basis receiver-only oil with charge-return recycling enabled
            oil_tr_false = hdr_phys[(hdr_phys['fluid'] == 'therminol_vp1') & (hdr_phys['strategy'] == 'transient') &
                                    (hdr_phys['header_length_m'] == 0.0)].copy()
            oil_tr_true = oil_tr_false.iloc[0:0].copy()
        oil_policies = [
            ('steady', False, oil_steady),
            ('transient', False, oil_tr_false),
        ]
        if len(oil_tr_true) > 0:
            oil_policies.append(('transient', True, oil_tr_true))

        for metric in ['net', 'export']:
            best_oil = None
            for op_strat, op_ts, odf in oil_policies:
                if len(odf) == 0:
                    continue
                oL, oh, orow = _best_oil(odf, econ, hx_mode, cp_val, metric)
                if best_oil is None or oL < best_oil['lcoe']:
                    best_oil = {'strategy': op_strat, 'tes_supply': op_ts, 'hours': oh, 'lcoe': oL}

            salt_steady = steady_df[steady_df['fluid'] == 'solar_salt'].copy()
            salt_tr_false = t1_extra[(t1_extra['fluid'] == 'solar_salt') & (t1_extra['strategy'] == 'transient') &
                                     (t1_extra['tes_supply'] == False) & (t1_extra['header_length_m'] == (60.0 if hdr else 0.0))].copy()
            salt_tr_true = t1_extra[(t1_extra['fluid'] == 'solar_salt') & (t1_extra['strategy'] == 'transient') &
                                    (t1_extra['tes_supply'] == True) & (t1_extra['header_length_m'] == (60.0 if hdr else 0.0))].copy()
            salt_recirc = t1_extra[(t1_extra['fluid'] == 'solar_salt') & (t1_extra['strategy'] == 'recirc') &
                                   (t1_extra['header_length_m'] == (60.0 if hdr else 0.0))].copy()
            drain_case = 'base' if basis == 'd1_header' else 'receiver_only'
            salt_drain = drain_phys[drain_phys['case'] == drain_case].copy()

            for p_name, p_strat, p_ts, sdf in [
                ('steady', 'steady', False, salt_steady),
                ('transient_inertia', 'transient', False, salt_tr_false),
                ('transient_tes_supply', 'transient', True, salt_tr_true),
                ('recirc_cold_tank', 'recirc', False, salt_recirc),
                ('drain_refill', 'drain_refill', False, salt_drain),
            ]:
                if p_strat == 'recirc':
                    lcoes = _price_series(sdf, econ, 'power', cp_val, metric)
                    idx = lcoes.idxmin()
                    r = sdf.loc[idx]
                    best_L = float(lcoes.loc[idx])
                    gap = best_L - best_oil['lcoe']
                    t1_rows.append({
                        'basis': basis, 'metric': metric, 'salt_policy': p_name,
                        'status': 'SALT_ALWAYS_CHEAPER' if gap < 0 else 'OIL_ALWAYS_CHEAPER',
                        'parity_T_min_C': None, 'parity_T_g_C': None,
                        'salt_opt_hours_at_parity': None,
                        'salt_opt_hours_238': int(r['hours']),
                        'salt_238_opt_LCOE_CNY_MWh': best_L,
                        'salt_238_6h_LCOE_CNY_MWh': float(lcoes.loc[sdf[sdf['hours'] == 6].index[0]]),
                        'oil_best_policy': best_oil['strategy'],
                        'oil_best_hours': best_oil['hours'],
                        'oil_best_LCOE_CNY_MWh': best_oil['lcoe'],
                        'gap_90_CNY_MWh': gap, 'gap_240_CNY_MWh': gap,
                        'recirc_tes_MWh_at_opt': float(r['recirc_tes_MWh']),
                        'pump_MWh_at_opt': float(r['pump_MWh']),
                        'receiver_heat_MWh_at_opt': float(r['receiver_heat_MWh']),
                    })
                else:
                    env = _salt_envelope(sdf, econ, metric)
                    status, brackets, gaps = _find_brackets(env, best_oil['lcoe'])
                    root_c = root_g = s_h = None
                    if brackets:
                        lo, hi = brackets[0]
                        c_hrs = _candidate_hours_for_bracket(env, lo, hi, margin_cny=10.0)
                        root_c, root_g, s_h, _ = _refine_live_root(
                            cfg, site, f_s, w_s, r_s, econ, metric, best_oil['lcoe'], lo, hi,
                            strategy=p_strat, tes_supply=p_ts, guard=GUARD_K, header=hdr,
                            cand_hours=c_hrs,
                        )
                    row_238 = env[env['tau_C'] == 238.0].iloc[0]
                    row_6_238 = sdf[(sdf['tau_C'] == 238.0) & (sdf['hours'] == 6)].copy()
                    l6_238 = float(_price_series(row_6_238, econ, 'power', cp_val, metric).iloc[0])
                    opt_238_row = sdf[(sdf['tau_C'] == 238.0) & (sdf['hours'] == int(row_238['best_hours']))].iloc[0]
                    t1_rows.append({
                        'basis': basis, 'metric': metric, 'salt_policy': p_name,
                        'status': status,
                        'parity_T_min_C': root_c,
                        'parity_T_g_C': None if root_c is None else root_c + GUARD_K,
                        'salt_opt_hours_at_parity': s_h,
                        'salt_opt_hours_238': int(row_238['best_hours']),
                        'salt_238_opt_LCOE_CNY_MWh': float(row_238['best_LCOE']),
                        'salt_238_6h_LCOE_CNY_MWh': l6_238,
                        'oil_best_policy': best_oil['strategy'],
                        'oil_best_hours': best_oil['hours'],
                        'oil_best_LCOE_CNY_MWh': best_oil['lcoe'],
                        'gap_90_CNY_MWh': float(gaps[0]),
                        'gap_240_CNY_MWh': float(gaps[-1]),
                        'recirc_tes_MWh_at_opt': 0.0,
                        'pump_MWh_at_opt': float(opt_238_row.get('pump_MWh', 0.0)),
                        'receiver_heat_MWh_at_opt': float(row_238['receiver_heat_MWh']),
                    })
    t1_pol_df = pd.DataFrame(t1_rows)
    t1_pol_df.to_csv(OUT / 't1_four_policies_parity.csv', index=False)
    t1_pol_df.to_csv(OUT / 't1_five_policies_parity.csv', index=False)

    # 8b. Strategy 5 (drain_refill) parameter & CAPEX sensitivity at 238 C
    drain_sens_rows = []
    oil_net_best = d1_ref_net['oil_best_LCOE_CNY_MWh']
    oil_exp_best = d1_ref_exp['oil_best_LCOE_CNY_MWh']
    for cname, grp in drain_phys[drain_phys['tau_C'] == 238.0].groupby('case'):
        cap_variants = [(float(econ['drain_capex_tes_CNY_per_loop']), float(econ['drain_capex_0h_CNY_per_loop']), 'nominal_61k')]
        if cname == 'base':
            cap_variants.extend([
                (45000.0, 69500.0, 'low_45k'),
                (80350.0, 137500.0, 'dedicated_pump_80k'),
                (94000.0, 118500.0, 'upper_94k'),
                (160000.0, 184500.0, 'high_160k'),
            ])
        elif cname == 'no_cold_tank_upsize':
            cap_variants = [(45000.0, 45000.0, 'no_tank_upsize_45k')]
        for d_tes, d_0h, cap_lbl in cap_variants:
            for metric, oil_ref in [('net', oil_net_best), ('export', oil_exp_best)]:
                lcoes = _price_series(grp, econ, 'power', c_p_lit, metric,
                                      drain_capex_tes_override=d_tes, drain_capex_0h_override=d_0h)
                idx = lcoes.idxmin()
                r = grp.loc[idx]
                r6 = grp[grp['hours'] == 6].iloc[0]
                l6 = float(lcoes.loc[r6.name])
                drain_sens_rows.append({
                    'case': cname, 'capex_variant': cap_lbl,
                    'drain_capex_tes_CNY_loop': d_tes, 'metric': metric,
                    'opt_hours': int(r['hours']),
                    'opt_LCOE_CNY_MWh': float(lcoes.loc[idx]),
                    'diff_vs_oil_CNY_MWh': float(lcoes.loc[idx]) - oil_ref,
                    'diff_vs_oil_pct': (float(lcoes.loc[idx]) / oil_ref - 1.0) * 100.0,
                    'lcoe_6h_CNY_MWh': l6,
                    'net_MWh_at_opt': float(r['net_MWh']),
                    'receiver_heat_MWh_at_opt': float(r['receiver_heat_MWh']),
                    'tank_heat_MWh_at_opt': float(r['tank_heat_MWh']),
                    'startup_MWh_at_opt': float(r['startup_MWh']),
                    'solar_preheat_MWh_at_opt': float(r['solar_preheat_MWh']),
                    'header_preheat_elec_MWh_at_opt': float(r['header_preheat_elec_MWh']),
                    'air_comp_MWh_at_opt': float(r['air_comp_MWh']),
                    'refill_pump_MWh_at_opt': float(r['refill_pump_MWh']),
                    'drain_events_at_opt': int(r['drain_events']),
                    'drain_blocked_events_at_opt': int(r['drain_blocked_events']),
                    'refill_deferred_hours_at_opt': int(r['refill_deferred_hours']),
                })
    pd.DataFrame(drain_sens_rows).to_csv(OUT / 't1_drain_sensitivity.csv', index=False)

    # 9. T1 Guard margin sensitivity (guard in {5, 12, 20, 30} K) on Reconstructed Reference
    guard_rows = []
    t_g_ref = d1_ref_net['parity_T_g_C']
    t_g_exp_ref = d1_ref_exp['parity_T_g_C']
    for guard_val in [5.0, 12.0, 20.0, 30.0]:
        for metric, oil_target, tg_guess in [
            ('net', oil_L_net, t_g_ref),
            ('export', oil_L_exp, t_g_exp_ref),
        ]:
            if tg_guess is None:
                continue
            lo_g = math.floor(tg_guess - guard_val) - 2.0
            hi_g = math.ceil(tg_guess - guard_val) + 2.0
            c_hrs = _candidate_hours_for_bracket(
                env_net if metric == 'net' else env_exp,
                math.floor(tg_guess - GUARD_K), math.ceil(tg_guess - GUARD_K),
            )
            root_c, root_gap, s_h, _ = _refine_live_root(
                cfg, site, f_s, w_s, r_s, econ, metric, oil_target, lo_g, hi_g,
                strategy='steady', tes_supply=False, guard=guard_val, header=MEDIAN_HEADER,
                cand_hours=c_hrs,
            )
            guard_rows.append({
                'guard_K': guard_val,
                'metric': metric,
                'parity_T_min_C': root_c,
                'parity_T_g_C': root_c + guard_val,
                'T_g_deviation_from_12K_C': (root_c + guard_val) - tg_guess,
                'root_gap_CNY_MWh': root_gap,
                'salt_opt_hours_at_parity': s_h,
            })
    pd.DataFrame(guard_rows).to_csv(OUT / 't1_guard_margin_sensitivity.csv', index=False)

    # 10. T1 Header Sensitivity
    hdr_rows = []
    for (L_h, U_h, inv_h, strat), grp in hdr_phys.groupby(
        ['header_length_m', 'header_U_W_mK', 'header_inventory_m3', 'strategy']
    ):
        hdr = None if L_h == 0.0 else {'length_m': float(L_h), 'U_W_mK': float(U_h), 'inventory_m3': float(inv_h)}
        sdf = grp[grp['fluid'] == 'solar_salt'].copy()
        odf = grp[grp['fluid'] == 'therminol_vp1'].copy()
        for metric in ['net', 'export']:
            oL, oh, _ = _best_oil(odf, econ, 'power', c_p_lit, metric)
            env = _salt_envelope(sdf, econ, metric)
            status, brackets, gaps = _find_brackets(env, oL)
            root_c = root_g = s_h = None
            if brackets:
                lo, hi = brackets[0]
                c_hrs = _candidate_hours_for_bracket(env, lo, hi, margin_cny=10.0)
                root_c, root_g, s_h, _ = _refine_live_root(
                    cfg, site, f_s, w_s, r_s, econ, metric, oL, lo, hi,
                    strategy=strat, tes_supply=False, guard=GUARD_K, header=hdr,
                    cand_hours=c_hrs,
                )
            row_238 = env[env['tau_C'] == 238.0].iloc[0]
            hdr_rows.append({
                'strategy': strat,
                'header_length_m': float(L_h),
                'header_U_W_mK': float(U_h),
                'header_inventory_m3': float(inv_h),
                'metric': metric,
                'status': status,
                'parity_T_min_C': root_c,
                'parity_T_g_C': None if root_c is None else root_c + GUARD_K,
                'salt_opt_hours_at_parity': s_h,
                'oil_opt_hours': oh,
                'oil_best_LCOE_CNY_MWh': oL,
                'salt_238_opt_LCOE_CNY_MWh': float(row_238['best_LCOE']),
                'salt_238_receiver_header_heat_MWh': float(row_238['receiver_heat_MWh']),
                'gap_90_CNY_MWh': float(gaps[0]),
                'gap_240_CNY_MWh': float(gaps[-1]),
            })
    pd.DataFrame(hdr_rows).to_csv(OUT / 't1_header_sensitivity.csv', index=False)

    # 11. Oil inertia (12/60/90 C), exact mass/volume accounting, daily draining & freeze-event boundary
    oil_phys = pd.read_csv(OUT / 't1_oil_inertia_physical.csv')
    oil_summary = []
    for (hdr_len, min_c, strat), grp in oil_phys.groupby(['header_length_m', 'minimum_C', 'strategy']):
        basis = 'd1_header' if hdr_len > 0 else 'receiver_only'
        for metric in ['net', 'export']:
            oL, oh, orow = _best_oil(grp, econ, 'power', float(c_p_lit), metric)
            oil_summary.append({
                'basis': basis, 'minimum_C': float(min_c), 'guard_C': float(min_c + GUARD_K),
                'strategy': strat, 'metric': metric,
                'opt_hours': oh, 'opt_LCOE_CNY_MWh': oL,
                'net_MWh': float(orow['net_MWh']),
                'receiver_heat_MWh': float(orow['receiver_heat_MWh']),
                'startup_MWh': float(orow['startup_MWh']),
                'cooling_MWh': float(orow['cooling_MWh']),
            })

    # Exact mass & volume accounting
    g = f_s.coll.geom
    vol_receiver = math.pi * (g.d_abs_in_m ** 2) / 4.0 * f_s.coll.L_total
    vol_header = MEDIAN_HEADER['inventory_m3']
    mass_steel_kg = 8000.0 * math.pi * (g.d_abs_out_m ** 2 - g.d_abs_in_m ** 2) / 4.0 * f_s.coll.L_total
    f_o, _, _ = _load_or_build_field(cfg, site, records_tmy, 'therminol_vp1', OIL_HOT_C, ELEVATION, 1.0, 'therminol_vp1_390_2801_tmy')
    rho_salt_290 = f_s.htf._rho(290.0)
    rho_oil_290 = f_o.htf._rho(290.0)

    # Analytical daily draining boundary estimate (kept for diagnostics)
    pts_s = np.load(_cache_path('solar_salt_540_2801_tmy'))['points']
    op = pts_s[:, 6].astype(bool)
    starts = np.where((~op[:-1]) & op[1:])[0] + 1
    t_amb_starts = np.array([records_tmy[i][2] for i in starts])
    q_preheat_steel_MWh = float(np.sum(mass_steel_kg * 500.0 * (290.0 - t_amb_starts)) / 3.6e9)
    sb_proxy = ReceiverStandby(f_s, 238.0, strategy='steady', header=MEDIAN_HEADER)
    mean_loss_150_W = float(np.mean([sb_proxy.q_loss(150.0, t_a, 3.0) for t_a in t_amb_starts]))
    q_warmup_loss_MWh = float(len(starts) * 0.75 * mean_loss_150_W / 1e6)
    q_drain_total_MWh = q_preheat_steel_MWh + q_warmup_loss_MWh

    # Annualized freeze-event cost -> parity shift via local dLCOE/dT around reference parity
    a_r2 = crf(econ['discount_rate'], econ['lifetime_years']) + econ['opex_frac']
    s_at_p = d1_s[(d1_s['tau_C'] == round(d1_ref_net['parity_T_min_C'])) & (d1_s['hours'] == d1_ref_net['salt_opt_hours_at_parity'])].iloc[0]
    p_gross_s = float(s_at_p['rated_electric_MW']) / 0.90
    ind_f_ref = float(econ.get('plant_indirect_other_reserve_frac', 0.0)) if econ.get('use_v2_350mw') else 0.0
    ca_ref_net = a_r2 * (econ['field_cost_per_m2'] * AREA + econ['powerblock_cost_per_MW_gross'] * p_gross_s + econ['storage_cost_per_kWhth'] * float(s_at_p['storage_kWhth'])) * (1.0 + ind_f_ref)
    t_star_d1 = d1_ref_net['parity_T_min_C']
    slope_env = np.gradient(env_net['best_LCOE'].values, env_net['tau_C'].values)
    idx_near = int(np.argmin(np.abs(env_net['tau_C'].values - t_star_d1)))
    dLCOE_dT = float(slope_env[idx_near])
    net_at_star = float(env_net.loc[idx_near, 'net_MWh'])
    freeze_shifts = []
    for c_event_yr in [5000.0, 10000.0, 25000.0, 50000.0]:
        dLCOE = c_event_yr / net_at_star
        dT_shift = -dLCOE / dLCOE_dT if dLCOE_dT > 0 else None
        freeze_shifts.append({
            'annualized_freeze_event_cost_CNY_yr': c_event_yr,
            'equivalent_LCOE_penalty_CNY_MWh': dLCOE,
            'estimated_parity_shift_K': dT_shift,
            'shifted_parity_T_min_C': None if dT_shift is None else t_star_d1 + dT_shift,
        })

    oil_drain_payload = {
        'oil_inertia_cases': oil_summary,
        'mass_and_volume_accounting': {
            'receiver_length_m': f_s.coll.L_total,
            'header_length_m': MEDIAN_HEADER['length_m'],
            'absorber_steel_mass_kg': mass_steel_kg,
            'absorber_steel_mass_t': mass_steel_kg / 1000.0,
            'receiver_internal_volume_m3': vol_receiver,
            'header_inventory_volume_m3': vol_header,
            'total_loop_fluid_volume_m3': vol_receiver + vol_header,
            'solar_salt_density_290C_kg_m3': rho_salt_290,
            'solar_salt_receiver_mass_kg': rho_salt_290 * vol_receiver,
            'solar_salt_header_mass_kg': rho_salt_290 * vol_header,
            'solar_salt_total_loop_mass_kg': rho_salt_290 * (vol_receiver + vol_header),
            'vp1_density_290C_kg_m3': rho_oil_290,
            'vp1_receiver_mass_kg': rho_oil_290 * vol_receiver,
            'vp1_header_mass_kg': rho_oil_290 * vol_header,
            'vp1_total_loop_mass_kg': rho_oil_290 * (vol_receiver + vol_header),
            'glass_envelope_included_in_inertia': False,
        },
        'daily_draining_boundary_estimate': {
            'startup_transitions_per_year': int(len(starts)),
            'mean_ambient_at_startup_C': float(np.mean(t_amb_starts)),
            'steel_preheat_energy_MWh_th_yr': q_preheat_steel_MWh,
            'warmup_heat_loss_0p75h_MWh_th_yr': q_warmup_loss_MWh,
            'total_draining_reheat_MWh_th_yr': q_drain_total_MWh,
            'note': 'Analytical steel-only diagnostic; see t1_drain_sensitivity.csv for full hourly Strategy 5 results.',
        },
        'freeze_event_cost_parity_shift': {
            'd1_parity_T_min_C': t_star_d1,
            'local_dLCOE_dT_CNY_MWh_per_K': dLCOE_dT,
            'net_MWh_at_parity': net_at_star,
            'annual_cost_CNY_at_parity': ca_ref_net,
            'scenarios': freeze_shifts,
        },
    }
    write_json(OUT / 't1_oil_inertia_and_draining.json', oil_drain_payload)
    print('Pricing and D1/T1 analysis complete.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['precheck', 'caches', 'libraries', 'tables', 't1', 'drain_seg8', 'pricing', 'physical', 'all'],
                   default='all')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--c-p-lit', type=float, default=float(RECONSTRUCTED_COST_BASIS['oil_salt_hx_cP_CNY_per_kWth']),
                   help='Reference 350 MW 15 K oil-salt HX c_P in CNY/kW_th (default 220.0)')
    args = p.parse_args()
    workers = max(1, min(3, args.workers))
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ('precheck', 'physical', 'all'):
        run_precheck()
    if args.stage in ('caches', 'physical', 'all'):
        ensure_caches(workers)
    if args.stage in ('libraries', 'physical', 'all'):
        build_libraries(workers)
    if args.stage in ('tables', 't1', 'physical', 'all'):
        with Pool(processes=workers, initializer=_init_multi_cache_worker) as shared_pool:
            if args.stage in ('tables', 'physical', 'all'):
                build_d1_core_tables_physical(workers, pool=shared_pool)
            if args.stage in ('t1', 'physical', 'all'):
                build_t1_physical(workers, pool=shared_pool)
    if args.stage in ('drain_seg8', 'physical', 'all'):
        build_t1_drain_and_seg8(workers)
    if args.stage in ('pricing', 'all'):
        run_pricing_and_analysis(args.c_p_lit, workers)


if __name__ == '__main__':
    main()
