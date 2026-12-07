"""P3 Plant & Low-Melting Salt Simulations (T2 & T3) for Paper A (energies-4709879).

Produces all T2 and T3 deliverables under results/paper_a_energies_r1/p3_plant/
and field caches under results/paper_a_energies_r1/cache/plant_*.npz.

Usage (repository root, with --workers <= 3):
    /Users/henry/miniconda3/bin/python3 -m scripts.run_paper_a_r1_p3_plant --stage caches --workers 3
    /Users/henry/miniconda3/bin/python3 -m scripts.run_paper_a_r1_p3_plant --stage oil_seeds --workers 3
    /Users/henry/miniconda3/bin/python3 -m scripts.run_paper_a_r1_p3_plant --stage t2 --workers 3
    /Users/henry/miniconda3/bin/python3 -m scripts.run_paper_a_r1_p3_plant --stage t3_part1 --workers 3
    /Users/henry/miniconda3/bin/python3 -m scripts.run_paper_a_r1_p3_plant --stage t3_part2 --workers 3
    /Users/henry/miniconda3/bin/python3 -m scripts.run_paper_a_r1_p3_plant --stage all --workers 3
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
import pickle
import shutil
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from msptc.economics import crf
from msptc.htf import HitecXL, SolarSalt, TherminolVP1, make_htf
from msptc.io import load_config
from msptc.paper_a_cost_basis import (
    RECONSTRUCTED_COST_BASIS,
    direct_tes_unit_cost,
    htf_reference_loop_capex,
    hx_unit_cost_cP,
    indirect_tes_unit_cost,
)
from msptc.paper_a_revision import ControlledField, FieldPoint, ReceiverStandby, annual, enthalpy
from msptc.receiver import hce_steady
from msptc.solar import incidence_angle, solar_position
from msptc.weather import load_tmy3
from scripts.run_paper_a_revision import field_series, fingerprint, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/paper_a_energies_r1/p3_plant'
CACHE_DIR = ROOT / 'results/paper_a_energies_r1/cache'
CELLS_DIR = OUT / '_cells'
SEG_CACHE_DIR = ROOT / 'results/paper_a_revision/segment-convergence'
WEATHER_PATH = ROOT / 'data/CHN_QH_GEERMU_TMY3.csv'

EXPECTED_FP = '1ddd35f507564176d4c16eb37a50ab29950c28810e959a8bd8377f9da64c9a53'
MEDIAN_HEADER = {'length_m': 60.0, 'U_W_mK': 0.4, 'inventory_m3': 3.0}
ELEVATION = 2801.0
SEGMENTS = 16
GUARD_K = 12.0
AREA = 3462.0
L_LOOP = 600.0
HOURS_13 = list(range(13))
HOURS_17 = list(range(17))
CP_GRID = [220.0, 280.0, 440.0, 880.0]
DEFAULT_CP_LIT = float(RECONSTRUCTED_COST_BASIS['oil_salt_hx_cP_CNY_per_kWth'])
SALT_PRICE_REF = float(RECONSTRUCTED_COST_BASIS['salt_melted_CNY_per_kg'])  # 4.33 CNY/kg (3.88 raw + 0.45 melting)
HEEL_FRAC = float(RECONSTRUCTED_COST_BASIS.get('tes_salt_heel_frac', 0.08))
ROOT_TOL_C = 0.01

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

# Reference 540/290 Solar Salt storage enthalpy & cost breakdown (for split tank pricing)
_SS_REF = SolarSalt()
DH_REF_540_290 = enthalpy(_SS_REF, 540.0, 290.0)  # J/kg (~378595)
M_SPEC_REF = 3.6e6 / DH_REF_540_290               # kg/kWh_th (~9.50884)
V_SPEC_REF = M_SPEC_REF / _SS_REF._rho(290.0)     # m^3/kWh_th
C_SALT_REF_KWHTH = M_SPEC_REF * (1.0 + HEEL_FRAC) * SALT_PRICE_REF  # ~44.4672 CNY/kWh_th
C_STRUCT_REF_KWHTH = direct_tes_unit_cost() - C_SALT_REF_KWHTH        # ~55.5300 CNY/kWh_th

_G = {}


def _load_tmy_and_site():
    cfg = load_config(str(ROOT / 'config/default.json'))
    tmy = load_tmy3(str(WEATHER_PATH))
    site = {**cfg['site'], **tmy.site}
    records = [(r.dt_utc, r.dni, r.t_amb_C, r.wind) for r in tmy.records]
    return cfg, site, records


def _cache_npz(tag: str) -> Path:
    return CACHE_DIR / f'plant_{tag}.npz'


def _recycle_pkl(tag: str) -> Path:
    return CACHE_DIR / f'plant_recycle_{tag}.pkl'


class CachedField:
    """Drop-in wrapper around ControlledField caching exact point() evaluations."""

    def __init__(self, field: ControlledField, weather_rows, site: dict, pkl_path: Path | None = None):
        self._f = field
        self._cache: dict[tuple, FieldPoint] = {}
        if pkl_path is not None and pkl_path.exists():
            with open(pkl_path, 'rb') as fh:
                raw = pickle.load(fh)
            for k, v in raw.items():
                self._cache[k] = FieldPoint(*v[:6], bool(v[6]))
        for dt, dni, amb, wind, pt in weather_rows:
            sun = solar_position(dt, site)
            ang = incidence_angle(sun, site.get('axis', 'NS'))
            allowed = sun.zenith_deg < 88 and ang < 75 and dni >= 50
            self._cache[(dni, ang, amb, wind, allowed, field.cold)] = pt

    def __getattr__(self, name):
        return getattr(self._f, name)

    def point(self, dni, angle, ambient, wind, allowed=True, T_in=None):
        t = self._f.cold if T_in is None else float(T_in)
        k = (dni, angle, ambient, wind, allowed, t)
        pt = self._cache.get(k)
        if pt is not None:
            return pt
        pt = self._f.point(dni, angle, ambient, wind, allowed, T_in=T_in)
        self._cache[k] = pt
        return pt

    def save_extra(self, pkl_path: Path, cold_C: float):
        extra = {
            k: (pt.Q_W, pt.mdot, pt.T_out_C, pt.loss_W, pt.absorbed_W, pt.spill_W, int(pt.operating))
            for k, pt in self._cache.items()
            if k[5] != cold_C
        }
        pkl_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = pkl_path.with_suffix('.tmp')
        with open(tmp, 'wb') as fh:
            pickle.dump(extra, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(pkl_path)


def _field_spec_list():
    """All (tag, fluid, hot_C, cold_C) fields required by T2 and T3."""
    specs = [
        ('solar_salt_540_290', 'solar_salt', 540.0, 290.0),
        ('therminol_vp1_390_290', 'therminol_vp1', 390.0, 290.0),
        ('solar_salt_500_290', 'solar_salt', 500.0, 290.0),
        ('hitec_xl_500_290', 'hitec_xl', 500.0, 290.0),
        ('vp1_393_285', 'therminol_vp1', 393.0, 285.0),
    ]
    for tmin in [130, 150, 170, 190, 210]:
        cold = float(tmin + 52)
        specs.append((f'solar_salt_540_{int(cold)}', 'solar_salt', 540.0, cold))
        specs.append((f'hitec_xl_500_{int(cold)}', 'hitec_xl', 500.0, cold))
    return specs


def _load_or_build_field(cfg, site, records, fluid, hot, cold, tag):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cpath = _cache_npz(tag)
    fp = fingerprint(WEATHER_PATH)
    if not cpath.exists() and tag in ('solar_salt_540_290', 'therminol_vp1_390_290'):
        for cand in [
            CACHE_DIR / f'core_{fluid}_{int(hot)}_2801_tmy.npz',
            SEG_CACHE_DIR / f'field-{fluid}-16seg-{fp[:12]}.npz',
            SEG_CACHE_DIR / f'field-{fluid}-16seg-d994a0dfa59e.npz',
        ]:
            if cand.exists():
                shutil.copy2(cand, cpath)
                break
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        field = ControlledField(cfg, fluid, hot, ELEVATION, segments=SEGMENTS, cold_C=cold)
        weather = field_series(field, records, site, cpath)
        rating = field.point(900, 0, 25, 3).Q_W / 2.5
    return field, weather, rating


def _build_cache_worker(spec):
    tag, fluid, hot, cold = spec
    cfg, site, records = _load_tmy_and_site()
    _load_or_build_field(cfg, site, records, fluid, hot, cold, tag)
    return tag


def ensure_caches(workers: int):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    specs = _field_spec_list()
    missing = [s for s in specs if not _cache_npz(s[0]).exists()]
    if not missing:
        print('All plant field caches already present.', flush=True)
        return
    # Copy base caches synchronously first
    still_missing = []
    fp = fingerprint(WEATHER_PATH)
    for spec in missing:
        tag, fluid, hot, cold = spec
        if tag in ('solar_salt_540_290', 'therminol_vp1_390_290'):
            for cand in [
                CACHE_DIR / f'core_{fluid}_{int(hot)}_2801_tmy.npz',
                SEG_CACHE_DIR / f'field-{fluid}-16seg-{fp[:12]}.npz',
                SEG_CACHE_DIR / f'field-{fluid}-16seg-d994a0dfa59e.npz',
            ]:
                if cand.exists():
                    shutil.copy2(cand, _cache_npz(tag))
                    break
        if not _cache_npz(tag).exists():
            still_missing.append(spec)
    if still_missing:
        print(f'Building {len(still_missing)} plant field caches (workers={workers})...', flush=True)
        with Pool(processes=min(workers, len(still_missing))) as pool:
            for done, tag in enumerate(pool.imap_unordered(_build_cache_worker, still_missing), 1):
                print(f'  cache {done}/{len(still_missing)}: {tag}', flush=True)


# ----------------------------------------------------------------------------- Oil Recycle Seed Caches
def _oil_seed_specs():
    return [
        ('vp1_390_290_cr320_sm25', 'therminol_vp1_390_290', 'therminol_vp1', 390.0, 290.0, 15.0, 2.5, 12),
        ('vp1_390_290_cr304_sm25', 'therminol_vp1_390_290', 'therminol_vp1', 390.0, 290.0, 7.0, 2.5, 12),
        ('vp1_393_285_cr299_sm25', 'vp1_393_285', 'therminol_vp1', 393.0, 285.0, 7.0, 2.5, 12),
        ('vp1_390_290_cr320_sm20', 'therminol_vp1_390_290', 'therminol_vp1', 390.0, 290.0, 15.0, 2.0, 12),
        ('vp1_390_290_cr320_sm30', 'therminol_vp1_390_290', 'therminol_vp1', 390.0, 290.0, 15.0, 3.0, 16),
    ]


def _build_oil_seed_worker(spec):
    seed_tag, field_tag, fluid, hot, cold, approach, sm, h_seed = spec
    pkl = _recycle_pkl(seed_tag)
    if pkl.exists():
        return seed_tag
    t0 = time.perf_counter()
    cfg, site, records = _load_tmy_and_site()
    cfg_use = deepcopy(cfg)
    cfg_use['storage']['dT_approach_C'] = approach
    field, weather, rating = _load_or_build_field(cfg_use, site, records, fluid, hot, cold, field_tag)
    cf = CachedField(field, weather, site)
    rated_sm = field.point(900, 0, 25, 3).Q_W / sm
    annual(
        cfg_use, cf, weather, site, hours=h_seed, strategy='steady', minimum_C=12.0,
        guard=GUARD_K, tes_supply=False, detailed=False, rated_thermal_W=rated_sm,
        recycle_charge_return=True, solar_multiple=sm, header=MEDIAN_HEADER,
    )
    cf.save_extra(pkl, cold)
    print(f'  oil seed {seed_tag} done in {time.perf_counter()-t0:.1f}s (entries={len(cf._cache)})', flush=True)
    return seed_tag


def ensure_oil_seeds(workers: int):
    specs = _oil_seed_specs()
    missing = [s for s in specs if not _recycle_pkl(s[0]).exists()]
    if not missing:
        print('All oil recycle seed caches already present.', flush=True)
        return
    print(f'Building {len(missing)} oil recycle seed caches (workers={workers})...', flush=True)
    with Pool(processes=min(workers, len(missing))) as pool:
        for _ in pool.imap_unordered(_build_oil_seed_worker, missing):
            pass


# ----------------------------------------------------------------------------- Common Pricing & Parity Helpers
def _reconstructed_econ_dict(cfg: dict) -> dict:
    """Reconstructed 350 MW v2 China utility-scale cost basis."""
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
        'plant_scale_MW_gross': float(b['reference_plant_scale_MW_gross']),
        'use_gross_pb': True,
        'use_v2_350mw': True,
        'use_lmtd_hx': True,
    }


def _a_factor(econ: dict) -> float:
    return crf(econ['discount_rate'], econ['lifetime_years']) + econ['opex_frac']


def price_row_dict(
    row: dict,
    econ: dict,
    indirect: bool,
    hx_mode: str = 'power',
    c_P: float = DEFAULT_CP_LIT,
    c_tes_override: float | None = None,
    fixed_cost_CNY: float = 0.0,
    area_m2: float = AREA,
    n_loops: float = 1.0,
) -> dict:
    """Compute CAPEX, annual cost, LCOE_net, and LCOE_export for one physical row."""
    if econ.get('use_v2_350mw'):
        opex_f = float(econ.get('opex_frac_oil' if indirect else 'opex_frac_salt', econ['opex_frac']))
        a_val = crf(econ['discount_rate'], econ['lifetime_years']) + opex_f
    else:
        a_val = _a_factor(econ)
    if c_tes_override is not None:
        c_tes = float(c_tes_override)
    elif indirect and econ.get('use_gross_pb'):
        s_hot = float(row.get('store_hot_C', 375.0))
        s_cold = float(row.get('store_cold_C', 305.0))
        c_tes = indirect_tes_unit_cost(s_hot, s_cold)
    else:
        c_tes = econ['storage_cost_per_kWhth']
    if indirect and hx_mode == 'capacity':
        c_tes += econ['oil_salt_hx_cost_per_kWhth']
    hx_cost = 0.0
    if indirect and hx_mode == 'power' and row['hours'] > 0:
        sm = float(row.get('SM', 2.5))
        app_raw = row.get('approach_K', 15.0)
        app_k = 15.0 if (app_raw is None or (isinstance(app_raw, float) and math.isnan(app_raw))) else float(app_raw)
        c_p_eff = hx_unit_cost_cP(app_k, c_p_ref=float(c_P)) if econ.get('use_lmtd_hx', True) else float(c_P)
        hx_cost = c_p_eff * max(sm - 1.0, 0.0) * float(row['rated_thermal_MW']) * 1000.0
    if econ.get('use_gross_pb'):
        aux_f = float(row.get('aux_frac', 0.10))
        if math.isnan(aux_f):
            aux_f = 0.10
        p_gross_mw = float(row['rated_electric_MW']) / max(1.0 - aux_f, 1e-6)
        pb_cost = econ['powerblock_cost_per_MW_gross'] * p_gross_mw
    else:
        p_gross_mw = float(row['rated_electric_MW']) / 0.90
        pb_cost = econ['powerblock_cost_per_MW'] * float(row['rated_electric_MW'])

    if econ.get('use_v2_350mw'):
        field_unit = float(econ['field_cost_per_m2']) + (
            float(econ.get('htf_oil_inventory_addon_CNY_per_m2', 0.0)) if indirect else 0.0
        )
        ind_f = float(econ.get('plant_indirect_other_reserve_frac', 0.0))
        capex_direct_loop = (
            field_unit * area_m2
            + pb_cost
            + c_tes * float(row['storage_kWhth'])
            + hx_cost
        )
        htf_loop = 0.0
        if indirect:
            scale_mw = float(econ.get('plant_scale_MW_gross', econ.get('reference_plant_scale_MW_gross', 350.0)))
            htf_loop = htf_reference_loop_capex(
                oil_r_th_MW=float(row['rated_thermal_MW']),
                oil_p_gross_MW=p_gross_mw,
                plant_scale_MW_gross=scale_mw,
                c_P_hx=float(c_P),
                pb_sgs_per_MW_gross=float(econ['powerblock_cost_per_MW_gross']),
                field_cost_oil=float(econ['field_cost_per_m2']),
                c_tes_oil=c_tes_override,
                indirect_frac=ind_f,
                area_m2=area_m2,
            )
        capex = (capex_direct_loop * (1.0 + ind_f) + htf_loop) * n_loops + fixed_cost_CNY
    else:
        capex_loop = (
            econ['field_cost_per_m2'] * area_m2
            + pb_cost
            + c_tes * float(row['storage_kWhth'])
        )
        capex = capex_loop * n_loops + hx_cost * n_loops + fixed_cost_CNY
    annual_cost = a_val * capex
    net_mwh = float(row['net_MWh']) * n_loops
    exp_mwh = float(row['export_MWh']) * n_loops
    purch = float(row['purchase_CNY']) * n_loops
    lcoe_net = annual_cost / net_mwh if net_mwh > 0 else float('inf')
    lcoe_exp = (annual_cost + purch) / exp_mwh if exp_mwh > 0 else float('inf')
    return {
        'CAPEX_eval_CNY': capex,
        'annual_cost_eval_CNY': annual_cost,
        'LCOE_net_eval': lcoe_net,
        'LCOE_export_eval': lcoe_exp,
    }


def _evaluate_pricing_df(
    df: pd.DataFrame,
    econ: dict,
    indirect_col: str | bool,
    hx_mode: str,
    c_P: float,
    c_tes_col: str | float | None = None,
    fixed_cost_CNY: float = 0.0,
    n_loops: float = 1.0,
) -> pd.DataFrame:
    out = df.copy()
    caps, anns, l_nets, l_exps = [], [], [], []
    for _, r in out.iterrows():
        ind = bool(r[indirect_col]) if isinstance(indirect_col, str) else bool(indirect_col)
        c_tes_ov = None
        if isinstance(c_tes_col, str):
            c_tes_ov = float(r[c_tes_col])
        elif c_tes_col is not None:
            c_tes_ov = float(c_tes_col)
        res = price_row_dict(
            r.to_dict(), econ, ind, hx_mode=hx_mode, c_P=c_P,
            c_tes_override=c_tes_ov, fixed_cost_CNY=fixed_cost_CNY, n_loops=n_loops,
        )
        caps.append(res['CAPEX_eval_CNY'])
        anns.append(res['annual_cost_eval_CNY'])
        l_nets.append(res['LCOE_net_eval'])
        l_exps.append(res['LCOE_export_eval'])
    out['CAPEX_eval_CNY'] = caps
    out['annual_cost_eval_CNY'] = anns
    out['LCOE_net_eval'] = l_nets
    out['LCOE_export_eval'] = l_exps
    return out


# ----------------------------------------------------------------------------- Generic Worker Pool Runner
def _init_pool_worker():
    cfg, site, records = _load_tmy_and_site()
    _G['cfg'] = cfg
    _G['site'] = site
    _G['records'] = records
    _G['fields'] = {}
    _G['cached_fields'] = {}


def _get_field_bundle(field_tag: str, fluid: str, hot: float, cold: float, seed_tag: str | None = None):
    key = (field_tag, seed_tag)
    if key not in _G['cached_fields']:
        if field_tag not in _G['fields']:
            _G['fields'][field_tag] = _load_or_build_field(
                _G['cfg'], _G['site'], _G['records'], fluid, hot, cold, field_tag
            )
        field, weather, rating = _G['fields'][field_tag]
        if seed_tag is not None:
            cf = CachedField(field, weather, _G['site'], _recycle_pkl(seed_tag))
            _G['cached_fields'][key] = (cf, weather, rating)
        else:
            _G['cached_fields'][key] = (field, weather, rating)
    return _G['cached_fields'][key]


def _run_annual_task(task: dict):
    """Execute one or more hours for a single physical specification, with JSON resume cache."""
    batch = task['batch']
    task_key_obj = {k: v for k, v in task.items() if k != 'extra'}
    key = hashlib.sha256(json.dumps(task_key_obj, sort_keys=True).encode()).hexdigest()[:16]
    cfile = CELLS_DIR / batch / f'{key}.json'
    if cfile.exists():
        return json.loads(cfile.read_text(encoding='utf-8'))

    cfg = deepcopy(_G['cfg'])
    if task.get('approach_C') is not None:
        cfg['storage']['dT_approach_C'] = float(task['approach_C'])
    if task.get('f_2nd') is not None:
        cfg['powerblock']['f_2nd'] = float(task['f_2nd'])

    field, weather, _ = _get_field_bundle(
        task['field_tag'], task['fluid'], task['hot_C'], task['cold_C'], task.get('seed_tag')
    )
    sm = float(task.get('solar_multiple', 2.5))
    rating = field.point(900, 0, 25, 3).Q_W / sm
    hdr = task.get('header')
    pump = task.get('pump')
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        for h in task['hours_list']:
            r, _ = annual(
                cfg, field, weather, _G['site'],
                hours=int(h),
                strategy=task.get('strategy', 'steady'),
                minimum_C=float(task['minimum_C']),
                guard=float(task.get('guard', GUARD_K)),
                tes_supply=bool(task.get('tes_supply', False)),
                detailed=False,
                rated_thermal_W=rating,
                recycle_charge_return=bool(task.get('recycle', False)),
                solar_multiple=sm,
                header=hdr,
                pump=pump,
                dispatch=task.get('dispatch', 'nonvalley'),
                tank_loss_frac=float(task['tank_loss_frac_map'][str(h)])
                if 'tank_loss_frac_map' in task else float(task.get('tank_loss_frac', 0.015)),
                tank_ref=task.get('tank_ref', 'own'),
            )
            assert r['max_tes_residual_J'] < 1e-4, f'TES residual {r["max_tes_residual_J"]}'
            assert r['max_field_energy_residual_J'] < 1e4, f'Field residual {r["max_field_energy_residual_J"]}'
            row = {
                'fluid': task['fluid'],
                'field_tag': task['field_tag'],
                'tau_C': float(task['minimum_C']),
                'hours': int(h),
                'minimum_C': float(r['minimum_C']),
                'guard_K': float(r['guard_C']),
                'guard_C': float(r['minimum_C']) + float(r['guard_C']),
                'hot_C': float(r['hot_C']),
                'cold_C': float(task['cold_C']),
                'store_hot_C': float(r['store_hot_C']),
                'store_cold_C': float(r['store_cold_C']),
                'approach_K': float(r['approach_K']),
                'strategy': task.get('strategy', 'steady'),
                'recycle_charge_return': bool(task.get('recycle', False)),
                'header_length_m': float((hdr or {}).get('length_m', 0.0)),
                'header_U_W_mK': float((hdr or {}).get('U_W_mK', 0.0)),
                'header_inventory_m3': float((hdr or {}).get('inventory_m3', 0.0)),
                'dispatch': task.get('dispatch', 'nonvalley'),
                'SM': float(sm),
                'f_2nd': float(cfg['powerblock']['f_2nd']),
                'aux_frac': float(pump['aux_frac']) if pump else float(cfg['powerblock']['parasitic_frac']),
                'eta_pump': float(pump['eta_pump']) if pump else 0.0,
                'tank_loss_frac': float(task['tank_loss_frac_map'][str(h)])
                if 'tank_loss_frac_map' in task else float(task.get('tank_loss_frac', 0.015)),
                'tank_ref': task.get('tank_ref', 'own'),
            }
            row.update({k: float(r[k]) for k in KEEP_COLS})
            if 'extra' in task:
                row.update(task['extra'])
            rows.append(row)
    cfile.parent.mkdir(parents=True, exist_ok=True)
    write_json(cfile, rows)
    return rows


def _run_tasks(tasks: list[dict], workers: int, label: str) -> pd.DataFrame:
    t0 = time.perf_counter()
    all_rows = []
    print(f'[{label}] {len(tasks)} tasks, workers={workers}...', flush=True)
    with Pool(processes=min(workers, max(1, len(tasks))), initializer=_init_pool_worker) as pool:
        for done, rows in enumerate(pool.imap_unordered(_run_annual_task, tasks), 1):
            all_rows.extend(rows)
            if done % 10 == 0 or done == len(tasks):
                print(f'  [{label}] {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)', flush=True)
    return pd.DataFrame(all_rows)


def _solve_brent_root(
    oil_best_lcoe: float,
    metric: str,
    econ: dict,
    salt_spec: dict,
    tau_lo: float,
    tau_hi: float,
    hx_mode: str = 'power',
    c_P: float = DEFAULT_CP_LIT,
    c_tes_override: float | None = None,
    fixed_cost_CNY: float = 0.0,
    n_loops: float = 1.0,
    hours_grid: list[int] = HOURS_13,
    raw_cache: dict | None = None,
) -> dict:
    """Refine parity T_min to 0.01 K on live annual() over integer hours."""
    cfg = deepcopy(_G['cfg'])
    if salt_spec.get('f_2nd') is not None:
        cfg['powerblock']['f_2nd'] = float(salt_spec['f_2nd'])
    field, weather, _ = _get_field_bundle(
        salt_spec['field_tag'], salt_spec['fluid'], salt_spec['hot_C'], salt_spec['cold_C']
    )
    sm = float(salt_spec.get('solar_multiple', 2.5))
    rating = field.point(900, 0, 25, 3).Q_W / sm
    if raw_cache is None:
        raw_cache = {}

    def salt_rows_at(tau: float):
        tau_r = round(float(tau), 6)
        if tau_r not in raw_cache:
            rows_t = []
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                for h in hours_grid:
                    r, _ = annual(
                        cfg, field, weather, _G['site'],
                        hours=int(h),
                        strategy=salt_spec.get('strategy', 'steady'),
                        minimum_C=float(tau),
                        guard=float(salt_spec.get('guard', GUARD_K)),
                        tes_supply=bool(salt_spec.get('tes_supply', False)),
                        detailed=False,
                        rated_thermal_W=rating,
                        recycle_charge_return=False,
                        solar_multiple=sm,
                        header=salt_spec.get('header'),
                        pump=salt_spec.get('pump'),
                        dispatch=salt_spec.get('dispatch', 'nonvalley'),
                        tank_loss_frac=float(salt_spec['tank_loss_frac_map'][str(h)])
                        if 'tank_loss_frac_map' in salt_spec else float(salt_spec.get('tank_loss_frac', 0.015)),
                        tank_ref=salt_spec.get('tank_ref', 'own'),
                    )
                    r['hours'] = int(h)
                    r['aux_frac'] = float(salt_spec['pump']['aux_frac']) if salt_spec.get('pump') else float(cfg['powerblock']['parasitic_frac'])
                    rows_t.append(r)
            raw_cache[tau_r] = rows_t
        return raw_cache[tau_r]

    def salt_env(tau: float):
        best_lcoe = float('inf')
        best_h = -1
        best_row = {}
        for r in salt_rows_at(tau):
            p = price_row_dict(
                r, econ, False, hx_mode=hx_mode, c_P=c_P,
                c_tes_override=c_tes_override, fixed_cost_CNY=fixed_cost_CNY, n_loops=n_loops,
            )
            val = p['LCOE_net_eval'] if metric == 'net' else p['LCOE_export_eval']
            if val < best_lcoe:
                best_lcoe = val
                best_h = int(r['hours'])
                best_row = r
        return best_lcoe, best_h, best_row

    g_lo = salt_env(tau_lo)[0] - oil_best_lcoe
    g_hi = salt_env(tau_hi)[0] - oil_best_lcoe
    if g_lo == 0.0:
        t_star = tau_lo
    elif g_hi == 0.0:
        t_star = tau_hi
    elif g_lo * g_hi > 0:
        return {
            'status': 'SALT_ALWAYS_CHEAPER' if g_hi < 0 else 'OIL_ALWAYS_CHEAPER',
            'parity_T_min_C': None,
            'salt_opt_hours': salt_env(tau_lo)[1] if g_hi < 0 else salt_env(tau_hi)[1],
            'residual_CNY_MWh': float(g_hi if g_hi < 0 else g_lo),
        }
    else:
        t_star = float(brentq(lambda t: salt_env(t)[0] - oil_best_lcoe, tau_lo, tau_hi, xtol=ROOT_TOL_C))
    s_lcoe, s_h, s_row = salt_env(t_star)
    return {
        'status': 'ROOT_FOUND',
        'parity_T_min_C': t_star,
        'salt_opt_hours': s_h,
        'salt_lcoe_at_root': s_lcoe,
        'residual_CNY_MWh': float(s_lcoe - oil_best_lcoe),
        'receiver_heat_MWh': float(s_row.get('receiver_heat_MWh', 0.0)),
    }


def _find_bracket_and_solve(
    salt_scan_df: pd.DataFrame,
    oil_df: pd.DataFrame,
    econ_salt: dict,
    econ_oil: dict,
    salt_spec: dict,
    metric: str,
    hx_mode: str = 'power',
    c_P: float = DEFAULT_CP_LIT,
    c_tes_salt_ov: float | None = None,
    c_tes_oil_ov: float | None = None,
    fixed_cost_CNY: float = 0.0,
    n_loops: float = 1.0,
    hours_grid: list[int] = HOURS_13,
    brent_refine: bool = True,
    raw_cache: dict | None = None,
) -> dict:
    """Bracket parity root from coarse salt scan and refine with brentq."""
    o_eval = _evaluate_pricing_df(
        oil_df, econ_oil, True, hx_mode, c_P,
        c_tes_col=c_tes_oil_ov, fixed_cost_CNY=fixed_cost_CNY, n_loops=n_loops,
    )
    lcol = 'LCOE_net_eval' if metric == 'net' else 'LCOE_export_eval'
    o_best_idx = o_eval[lcol].idxmin()
    oil_best_lcoe = float(o_eval.loc[o_best_idx, lcol])
    oil_best_h = int(o_eval.loc[o_best_idx, 'hours'])

    s_eval = _evaluate_pricing_df(
        salt_scan_df, econ_salt, False, hx_mode, c_P,
        c_tes_col=c_tes_salt_ov, fixed_cost_CNY=fixed_cost_CNY, n_loops=n_loops,
    )
    env_rows = []
    for tau, grp in s_eval.groupby('tau_C'):
        idx = grp[lcol].idxmin()
        env_rows.append((float(tau), int(grp.loc[idx, 'hours']), float(grp.loc[idx, lcol]) - oil_best_lcoe))
    env_rows.sort(key=lambda x: x[0])

    taus = [r[0] for r in env_rows]
    gaps = [r[2] for r in env_rows]
    bracket = None
    for i in range(len(env_rows) - 1):
        if gaps[i] * gaps[i + 1] <= 0:
            bracket = (taus[i], taus[i + 1])
            break

    if bracket is None:
        status = 'SALT_ALWAYS_CHEAPER' if all(g < 0 for g in gaps) else 'OIL_ALWAYS_CHEAPER'
        return {
            'status': status,
            'parity_T_min_C': None,
            'salt_opt_hours': env_rows[0][1] if status == 'SALT_ALWAYS_CHEAPER' else env_rows[-1][1],
            'oil_opt_hours': oil_best_h,
            'oil_best_lcoe': oil_best_lcoe,
            'gap_lo_CNY_MWh': gaps[0],
            'gap_hi_CNY_MWh': gaps[-1],
            'residual_CNY_MWh': None,
        }

    lo, hi = bracket
    if brent_refine:
        res = _solve_brent_root(
            oil_best_lcoe, metric, econ_salt, salt_spec, lo, hi,
            hx_mode=hx_mode, c_P=c_P, c_tes_override=c_tes_salt_ov,
            fixed_cost_CNY=fixed_cost_CNY, n_loops=n_loops, hours_grid=hours_grid,
            raw_cache=raw_cache,
        )
    else:
        g0, g1 = gaps[taus.index(lo)], gaps[taus.index(hi)]
        t_lin = lo if g1 == g0 else lo - g0 * (hi - lo) / (g1 - g0)
        res = {'status': 'ROOT_FOUND', 'parity_T_min_C': float(t_lin), 'salt_opt_hours': env_rows[taus.index(lo)][1], 'residual_CNY_MWh': 0.0}

    res.update({
        'oil_opt_hours': oil_best_h,
        'oil_best_lcoe': oil_best_lcoe,
        'gap_lo_CNY_MWh': gaps[0],
        'gap_hi_CNY_MWh': gaps[-1],
    })
    return res


# ----------------------------------------------------------------------------- T2: Extrapolation & Standby Check
def run_t2_extrapolation_standby(workers: int):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, site, records = _load_tmy_and_site()
    f_ss, w_ss, r_ss = _load_or_build_field(cfg, site, records, 'solar_salt', 500.0, 290.0, 'solar_salt_500_290')
    f_hx, w_hx, r_hx = _load_or_build_field(cfg, site, records, 'hitec_xl', 500.0, 290.0, 'hitec_xl_500_290')

    rows = []
    # Part 1: Instantaneous standby receiver heat loss q_loss(T_g) across 130..250 C
    for tg in range(130, 251, 10):
        for amb in [0.0, -18.8]:
            wind = 3.0
            vals = {}
            for name, fld in [('solar_salt', f_ss), ('hitec_xl', f_hx)]:
                htf = deepcopy(fld.htf)
                htf.T_min_C = min(htf.T_min_C, float(tg))
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', UserWarning)
                    r = hce_steady(float(tg), 0.5, 0.0, amb, wind, fld.coll.geom, htf,
                                   air=fld.coll.air, sky_model='swinbank')
                vals[name] = {
                    'rho': float(htf._rho(float(tg))),
                    'cp': float(htf._cp(float(tg))),
                    'mu': float(htf._mu(float(tg))),
                    'k': float(htf._k(float(tg))),
                    'h_inner': float(r.h_inner),
                    'T_abs_C': float(r.T_abs_C),
                    'T_glass_C': float(r.T_glass_C),
                    'q_loss_W_m': float(r.q_loss_per_m),
                    'q_conv_W_m': float(r.q_conv_per_m),
                    'q_rad_W_m': float(r.q_rad_per_m),
                    'q_loss_loop_W': float(r.q_loss_per_m * L_LOOP),
                }
            for name in ('solar_salt', 'hitec_xl'):
                v = vals[name]
                ref_q = vals['solar_salt']['q_loss_W_m']
                rows.append({
                    'check_type': 'instantaneous_standby_qloss',
                    'fluid': name,
                    'T_g_C': float(tg),
                    'T_min_C': float(tg - GUARD_K),
                    'ambient_C': float(amb),
                    'wind_m_s': wind,
                    'header_mode': 'receiver_only',
                    'strategy': 'steady',
                    'rho_kg_m3': v['rho'],
                    'cp_J_kgK': v['cp'],
                    'mu_Pa_s': v['mu'],
                    'k_W_mK': v['k'],
                    'h_inner_W_m2K': v['h_inner'],
                    'T_abs_C': v['T_abs_C'],
                    'T_glass_C': v['T_glass_C'],
                    'q_loss_W_m': v['q_loss_W_m'],
                    'q_conv_W_m': v['q_conv_W_m'],
                    'q_rad_W_m': v['q_rad_W_m'],
                    'q_loss_loop_W': v['q_loss_loop_W'],
                    'rel_diff_q_loss_vs_solarsalt_pct': (v['q_loss_W_m'] - ref_q) / ref_q * 100.0,
                })

    # Part 2: Annual steady vs transient + pumping + storage mass at 500/290 C across T_g in 130..250 C
    tg_annual = [130, 150, 170, 182, 190, 210, 230, 250]
    tasks = []
    for tg in tg_annual:
        tmin = float(tg - GUARD_K)
        for fluid, ftag in [('solar_salt', 'solar_salt_500_290'), ('hitec_xl', 'hitec_xl_500_290')]:
            for strat in ['steady', 'transient']:
                for hmode, hdr in [('receiver_only', None), ('d1_header', MEDIAN_HEADER)]:
                    tasks.append({
                        'batch': 't2_standby_annual',
                        'field_tag': ftag,
                        'fluid': fluid,
                        'hot_C': 500.0,
                        'cold_C': 290.0,
                        'minimum_C': tmin,
                        'hours_list': [6],
                        'strategy': strat,
                        'recycle': False,
                        'header': hdr,
                        'pump': {'aux_frac': 0.07, 'eta_pump': 0.7},
                        'extra': {'header_mode': hmode},
                    })
    df_ann = _run_tasks(tasks, workers, 't2_standby_annual')
    for _, r in df_ann.iterrows():
        htf = make_htf(r['fluid'])
        dh = enthalpy(htf, 500.0, 290.0)
        m_spec = 3.6e6 / dh
        rho_c = htf._rho(290.0)
        v_rec = math.pi * (0.066 ** 2) / 4.0 * L_LOOP
        v_hdr = float(r['header_inventory_m3'])
        tg = float(r['guard_C'])
        rows.append({
            'check_type': 'annual_500_290_6h',
            'fluid': r['fluid'],
            'T_g_C': tg,
            'T_min_C': float(r['minimum_C']),
            'ambient_C': np.nan,
            'wind_m_s': np.nan,
            'header_mode': r['header_mode'],
            'strategy': r['strategy'],
            'rho_kg_m3': float(htf._rho(tg)),
            'cp_J_kgK': float(htf._cp(tg)),
            'mu_Pa_s': float(htf._mu(tg)),
            'k_W_mK': float(htf._k(tg)),
            'receiver_heat_MWh': float(r['receiver_heat_MWh']),
            'tank_heat_MWh': float(r['tank_heat_MWh']),
            'startup_MWh': float(r['startup_MWh']),
            'cooling_MWh': float(r['cooling_MWh']),
            'pump_MWh': float(r['pump_MWh']),
            'net_MWh': float(r['net_MWh']),
            'generated_MWh': float(r['generated_MWh']),
            'dh_500_290_kJ_kg': dh / 1e3,
            'salt_kg_per_kWhth': m_spec,
            'receiver_salt_mass_kg': v_rec * rho_c,
            'header_salt_mass_kg': v_hdr * rho_c,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT / 't2_extrapolation_standby_check.csv', index=False)
    print(f'Saved {OUT / "t2_extrapolation_standby_check.csv"} ({len(out_df)} rows)', flush=True)
    return out_df


# ----------------------------------------------------------------------------- T2: Table 3 Windows, Hitec XL & Salt Price Allowance
def _ensure_d1_oil_0_12(workers: int) -> pd.DataFrame:
    tasks = [
        {
            'batch': 'd1_oil_baseline',
            'field_tag': 'therminol_vp1_390_290',
            'seed_tag': 'vp1_390_290_cr320_sm25',
            'fluid': 'therminol_vp1',
            'hot_C': 390.0,
            'cold_C': 290.0,
            'minimum_C': 12.0,
            'hours_list': [h],
            'strategy': 'steady',
            'recycle': True,
            'header': MEDIAN_HEADER,
        }
        for h in HOURS_13
    ]
    return _run_tasks(tasks, workers, 'd1_oil_baseline').sort_values('hours').reset_index(drop=True)


def _ensure_inherited_oil_0_12(workers: int) -> pd.DataFrame:
    tasks = [{
        'batch': 'inherited_oil_baseline',
        'field_tag': 'therminol_vp1_390_290',
        'fluid': 'therminol_vp1',
        'hot_C': 390.0,
        'cold_C': 290.0,
        'minimum_C': 12.0,
        'hours_list': HOURS_13,
        'strategy': 'steady',
        'recycle': False,
        'header': None,
    }]
    return _run_tasks(tasks, workers, 'inherited_oil_baseline').sort_values('hours').reset_index(drop=True)


def run_t2_table3_and_allowance(workers: int, c_p_lit: float = DEFAULT_CP_LIT):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, _, _ = _load_tmy_and_site()
    econ = _reconstructed_econ_dict(cfg)
    econ_inh = cfg['economics']

    df_oil_d1 = _ensure_d1_oil_0_12(workers)
    df_oil_inh = _ensure_inherited_oil_0_12(workers)

    # 1. Uniform 0..12 h Table 3 windows
    win_specs = [
        ('540_238_solar_salt', 'solar_salt_540_290', 'solar_salt', 540.0, 290.0, 238.0, None),
        ('500_238_solar_salt', 'solar_salt_500_290', 'solar_salt', 500.0, 290.0, 238.0, None),
        ('500_170_solar_salt', 'solar_salt_500_290', 'solar_salt', 500.0, 290.0, 170.0, None),
        ('500_238_hitec_xl', 'hitec_xl_500_290', 'hitec_xl', 500.0, 290.0, 238.0, None),
        ('500_170_hitec_xl', 'hitec_xl_500_290', 'hitec_xl', 500.0, 290.0, 170.0, None),
    ]
    tasks = []
    for wname, ftag, fluid, hot, cold, tmin, pump in win_specs:
        for hmode, hdr in [('d1_header', MEDIAN_HEADER), ('inherited', None)]:
            tasks.append({
                'batch': 't2_table3_windows',
                'field_tag': ftag,
                'fluid': fluid,
                'hot_C': hot,
                'cold_C': cold,
                'minimum_C': tmin,
                'hours_list': HOURS_13,
                'strategy': 'steady',
                'recycle': False,
                'header': hdr,
                'pump': pump,
                'extra': {'row_type': 'table3_0_12h', 'window_label': wname, 'scenario': hmode},
            })
    # Also add explicit pumping comparison for 500/170 solar_salt vs hitec_xl (with oil pump comparator)
    for wname, ftag, fluid in [
        ('500_170_solar_salt_pump', 'solar_salt_500_290', 'solar_salt'),
        ('500_170_hitec_xl_pump', 'hitec_xl_500_290', 'hitec_xl'),
    ]:
        tasks.append({
            'batch': 't2_table3_windows',
            'field_tag': ftag,
            'fluid': fluid,
            'hot_C': 500.0,
            'cold_C': 290.0,
            'minimum_C': 170.0,
            'hours_list': HOURS_13,
            'strategy': 'steady',
            'recycle': False,
            'header': MEDIAN_HEADER,
            'pump': {'aux_frac': 0.07, 'eta_pump': 0.7},
            'extra': {'row_type': 'table3_0_12h', 'window_label': wname, 'scenario': 'd1_header_pump'},
        })

    # 2. Parity scans: solar_salt 500 C (90..240 C step 10 K) and hitec_xl 500 C (120..240 C step 10 K)
    scan_tasks = []
    for ftag, fluid, tmin_list in [
        ('solar_salt_500_290', 'solar_salt', list(range(90, 241, 10))),
        ('hitec_xl_500_290', 'hitec_xl', list(range(120, 241, 10))),
    ]:
        for tmin in tmin_list:
            for hmode, hdr in [('d1_header', MEDIAN_HEADER), ('inherited', None)]:
                scan_tasks.append({
                    'batch': 't2_parity_scan_500',
                    'field_tag': ftag,
                    'fluid': fluid,
                    'hot_C': 500.0,
                    'cold_C': 290.0,
                    'minimum_C': float(tmin),
                    'hours_list': HOURS_13,
                    'strategy': 'steady',
                    'recycle': False,
                    'header': hdr,
                    'extra': {'row_type': 'parity_scan', 'window_label': f'500_scan_{fluid}', 'scenario': hmode},
                })
    # Also scan 540 C solar_salt (90..240 C step 10 K) under D1 & Inherited for consistent T3 parity root searches
    for tmin in range(90, 241, 10):
        for hmode, hdr in [('d1_header', MEDIAN_HEADER), ('inherited', None)]:
            scan_tasks.append({
                'batch': 't2_parity_scan_540',
                'field_tag': 'solar_salt_540_290',
                'fluid': 'solar_salt',
                'hot_C': 540.0,
                'cold_C': 290.0,
                'minimum_C': float(tmin),
                'hours_list': HOURS_13,
                'strategy': 'steady',
                'recycle': False,
                'header': hdr,
                'extra': {'row_type': 'parity_scan_540', 'window_label': '540_scan_solar_salt', 'scenario': hmode},
            })

    df_win = _run_tasks(tasks, workers, 't2_table3_windows')
    df_scan = _run_tasks(scan_tasks, workers, 't2_parity_scans')

    # Price Table 3 windows against oil comparators
    # Inherited oil best (capacity 140) and D1/R2 oil best at c_P in {280, 560, 1120}
    oil_comps = {'inherited': _evaluate_pricing_df(df_oil_inh, econ_inh, True, 'capacity', 0.0)}
    for cp in sorted(set(CP_GRID + [c_p_lit])):
        oil_comps[f'd1_cp{int(cp)}'] = _evaluate_pricing_df(df_oil_d1, econ, True, 'power', cp)

    # Evaluate LCOE columns on df_win
    p_s = _evaluate_pricing_df(df_win, econ, False, 'power', c_p_lit)
    df_win['LCOE_net_eval'] = p_s['LCOE_net_eval']
    df_win['LCOE_export_eval'] = p_s['LCOE_export_eval']

    # Refine exact Brent parity roots for 500 C (solar_salt & hitec_xl) and 540 C (solar_salt)
    _init_pool_worker()
    parity_rows = []
    for fluid, ftag, hot in [
        ('solar_salt', 'solar_salt_540_290', 540.0),
        ('solar_salt', 'solar_salt_500_290', 500.0),
        ('hitec_xl', 'hitec_xl_500_290', 500.0),
    ]:
        for scen, hdr, oil_df, econ_use, hx_modes_cps in [
            ('inherited', None, df_oil_inh, econ_inh, [('capacity', 0.0)]),
            ('d1_header', MEDIAN_HEADER, df_oil_d1, econ, [('power', cp) for cp in sorted(set(CP_GRID + [c_p_lit]))]),
        ]:
            sub_scan = df_scan[
                (df_scan['fluid'] == fluid) & (df_scan['hot_C'] == hot) & (df_scan['scenario'] == scen)
            ].copy()
            salt_spec = {
                'field_tag': ftag, 'fluid': fluid, 'hot_C': hot, 'cold_C': 290.0,
                'strategy': 'steady', 'header': hdr,
            }
            for hx_mode, cp in hx_modes_cps:
                for metric in ('net', 'export'):
                    r_p = _find_bracket_and_solve(
                        sub_scan, oil_df, econ_use, econ_use, salt_spec, metric,
                        hx_mode=hx_mode, c_P=cp, brent_refine=True,
                    )
                    parity_rows.append({
                        'row_type': 'parity_root',
                        'fluid': fluid,
                        'hot_C': hot,
                        'scenario': scen,
                        'hx_mode': hx_mode,
                        'c_P_CNY_kWth': cp,
                        'metric': metric,
                        **r_p,
                    })
                    print(
                        f'  parity {fluid} {hot}C {scen} hx={hx_mode}:{cp} {metric}: '
                        f'{r_p["status"]} T*={r_p["parity_T_min_C"]} optH={r_p["salt_opt_hours"]}',
                        flush=True,
                    )

    df_all = pd.concat([df_win, df_scan, pd.DataFrame(parity_rows)], ignore_index=True)
    df_all.to_csv(OUT / 't2_table3_windows_and_hitecxl.csv', index=False)
    print(f'Saved {OUT / "t2_table3_windows_and_hitecxl.csv"} ({len(df_all)} rows)', flush=True)
    return df_win, df_scan, pd.DataFrame(parity_rows), df_oil_d1, df_oil_inh


def compute_t2_salt_price_allowance(
    df_win: pd.DataFrame,
    df_cold: pd.DataFrame,
    df_oil_d1: pd.DataFrame,
    df_oil_inh: pd.DataFrame,
    c_p_lit: float = DEFAULT_CP_LIT,
):
    """Compute specific salt mass and allowable salt price (tank-only vs tank+rec+hdr)."""
    cfg, _, _ = _load_tmy_and_site()
    econ = _reconstructed_econ_dict(cfg)
    econ_inh = cfg['economics']
    a_val = _a_factor(econ)
    a_inh = _a_factor(econ_inh)
    v_rec = math.pi * (0.066 ** 2) / 4.0 * L_LOOP  # 2.0527 m^3
    v_hdr = MEDIAN_HEADER['inventory_m3']           # 3.0 m^3
    rho_ss_290 = _SS_REF._rho(290.0)
    m_rec_ss_290 = v_rec * rho_ss_290
    m_hdr_ss_290 = v_hdr * rho_ss_290

    oil_targets = {}
    o_inh_eval = _evaluate_pricing_df(df_oil_inh, econ_inh, True, 'capacity', 0.0)
    idx_n = o_inh_eval['LCOE_net_eval'].idxmin()
    idx_e = o_inh_eval['LCOE_export_eval'].idxmin()
    oil_targets['inherited'] = {
        'net': {'hours': int(o_inh_eval.loc[idx_n, 'hours']), 'lcoe': float(o_inh_eval.loc[idx_n, 'LCOE_net_eval'])},
        'export': {'hours': int(o_inh_eval.loc[idx_e, 'hours']), 'lcoe': float(o_inh_eval.loc[idx_e, 'LCOE_export_eval'])},
    }
    for cp in sorted(set(CP_GRID + [c_p_lit])):
        o_d1_eval = _evaluate_pricing_df(df_oil_d1, econ, True, 'power', cp)
        idx_n = o_d1_eval['LCOE_net_eval'].idxmin()
        idx_e = o_d1_eval['LCOE_export_eval'].idxmin()
        oil_targets[f'd1_cp{int(cp)}'] = {
            'net': {'hours': int(o_d1_eval.loc[idx_n, 'hours']), 'lcoe': float(o_d1_eval.loc[idx_n, 'LCOE_net_eval'])},
            'export': {'hours': int(o_d1_eval.loc[idx_e, 'hours']), 'lcoe': float(o_d1_eval.loc[idx_e, 'LCOE_export_eval'])},
        }

    def eval_case(label: str, fluid: str, hot_C: float, cold_C: float, sub_df: pd.DataFrame, target_key: str):
        htf = make_htf(fluid)
        dh = enthalpy(htf, hot_C, cold_C)
        m_spec = 3.6e6 / dh
        rho_cold = htf._rho(cold_C)
        m_rec = v_rec * rho_cold
        m_hdr = v_hdr * rho_cold

        econ_use = econ_inh if target_key == 'inherited' else econ
        a_use = a_inh if target_key == 'inherited' else a_val
        ind_f = float(econ_use.get('plant_indirect_other_reserve_frac', 0.0))
        heel_use = HEEL_FRAC if econ_use.get('use_v2_350mw') else 0.0
        sub_p = _evaluate_pricing_df(sub_df, econ_use, False, 'power', 0.0)
        best_n = sub_p.loc[sub_p['LCOE_net_eval'].idxmin()]
        oil_lcoe_n = oil_targets[target_key]['net']['lcoe']
        salt_lcoe_n = float(best_n['LCOE_net_eval'])
        allowance_net = oil_lcoe_n / salt_lcoe_n - 1.0
        d_capex = allowance_net * float(best_n['annual_cost_eval_CNY']) / a_use
        d_capex_direct = d_capex / (1.0 + ind_f)

        cap_kWhth = float(best_n['storage_kWhth'])
        m_tes = cap_kWhth * m_spec * (1.0 + heel_use)
        m_tes_540_ref = cap_kWhth * M_SPEC_REF * (1.0 + heel_use)

        # (a) Tank-only screening estimates (direct salt budget after stripping indirect reserve):
        p_tank_gross = SALT_PRICE_REF + d_capex_direct / m_tes
        p_tank_split = (m_tes_540_ref * SALT_PRICE_REF + d_capex_direct) / m_tes

        # (b) Total inventory including receiver (2.05 m3) and header (3.0 m3):
        #   - with baseline Solar Salt fill credit in 980 CNY/m2:
        p_tot_rec_credit = ((m_tes_540_ref + m_rec_ss_290) * SALT_PRICE_REF + d_capex_direct) / (m_tes + m_rec)
        p_tot_rechdr_credit = ((m_tes_540_ref + m_rec_ss_290 + m_hdr_ss_290) * SALT_PRICE_REF + d_capex_direct) / (m_tes + m_rec + m_hdr)
        #   - conservative no-field-credit (all field+header salt charged as incremental):
        p_tot_rechdr_nocredit = (m_tes_540_ref * SALT_PRICE_REF + d_capex_direct) / (m_tes + m_rec + m_hdr)

        return {
            'label': label,
            'fluid': fluid,
            'hot_C': hot_C,
            'cold_C': cold_C,
            'oil_comparator': target_key,
            'oil_best_hours_net': oil_targets[target_key]['net']['hours'],
            'oil_best_LCOE_net': oil_lcoe_n,
            'salt_opt_hours_net': int(best_n['hours']),
            'salt_LCOE_net': salt_lcoe_n,
            'allowance_net_frac': allowance_net,
            'allowable_extra_CAPEX_CNY': d_capex,
            'allowable_extra_direct_CAPEX_CNY': d_capex_direct,
            'storage_kWhth': cap_kWhth,
            'dh_kJ_kg': dh / 1e3,
            'salt_kg_per_kWhth': m_spec,
            'rho_cold_kg_m3': rho_cold,
            'mass_tes_t': m_tes / 1e3,
            'mass_tes_540_ref_t': m_tes_540_ref / 1e3,
            'mass_receiver_t': m_rec / 1e3,
            'mass_header_t': m_hdr / 1e3,
            'mass_total_rec_hdr_t': (m_tes + m_rec + m_hdr) / 1e3,
            'allowable_price_CNY_kg': {
                'tank_only_gross_flat100': p_tank_gross,
                'tank_only_split_540_ref': p_tank_split,
                'total_tes_plus_receiver_credited': p_tot_rec_credit,
                'total_tes_plus_rec_hdr_credited': p_tot_rechdr_credit,
                'total_tes_plus_rec_hdr_nocredit': p_tot_rechdr_nocredit,
            },
        }

    cases = []
    # 500/170 windows from Table 3 (inherited and D1)
    for fluid, wlabel in [('solar_salt', '500_170_solar_salt'), ('hitec_xl', '500_170_hitec_xl')]:
        sub_inh = df_win[(df_win['window_label'] == wlabel) & (df_win['scenario'] == 'inherited')]
        cases.append(eval_case(f'{wlabel}_inherited', fluid, 500.0, 290.0, sub_inh, 'inherited'))
        sub_d1 = df_win[(df_win['window_label'] == wlabel) & (df_win['scenario'] == 'd1_header')]
        for cp in sorted(set(CP_GRID + [c_p_lit])):
            cases.append(eval_case(f'{wlabel}_d1_cp{int(cp)}', fluid, 500.0, 290.0, sub_d1, f'd1_cp{int(cp)}'))

    # Cold-tank-lowered cases at T_min = 170 C -> cold_C = 222 C (solar_salt 540/222 and hitec_xl 500/222)
    for fluid, hot in [('solar_salt', 540.0), ('hitec_xl', 500.0)]:
        sub_c_inh = df_cold[(df_cold['fluid'] == fluid) & (df_cold['minimum_C'] == 170.0) & (df_cold['scenario'] == 'inherited')]
        if len(sub_c_inh):
            cases.append(eval_case(f'{fluid}_{int(hot)}_cold222_inherited', fluid, hot, 222.0, sub_c_inh, 'inherited'))
        sub_c_d1 = df_cold[(df_cold['fluid'] == fluid) & (df_cold['minimum_C'] == 170.0) & (df_cold['scenario'] == 'd1_header')]
        if len(sub_c_d1):
            cases.append(eval_case(f'{fluid}_{int(hot)}_cold222_d1_cp{int(c_p_lit)}', fluid, hot, 222.0, sub_c_d1, f'd1_cp{int(c_p_lit)}'))

    payload = {
        'reference_salt_price_CNY_kg': SALT_PRICE_REF,
        'receiver_volume_m3': v_rec,
        'header_volume_m3': v_hdr,
        'd1_central_c_P_CNY_kWth': c_p_lit,
        'oil_comparators': oil_targets,
        'cases': cases,
    }
    write_json(OUT / 't2_salt_price_allowance.json', payload)
    print(f'Saved {OUT / "t2_salt_price_allowance.json"} ({len(cases)} cases)', flush=True)
    return payload


# ----------------------------------------------------------------------------- T2: Cold Tank Follows T_min
def run_t2_cold_tank_follows_tmin(workers: int, c_p_lit: float = DEFAULT_CP_LIT):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, _, _ = _load_tmy_and_site()
    econ = _reconstructed_econ_dict(cfg)
    econ_inh = cfg['economics']
    df_oil_d1 = _ensure_d1_oil_0_12(workers)
    df_oil_inh = _ensure_inherited_oil_0_12(workers)

    tasks = []
    for tmin in [130, 150, 170, 190, 210, 238]:
        cold = float(tmin + 52)
        for fluid, hot in [('solar_salt', 540.0), ('hitec_xl', 500.0)]:
            ftag = f'{fluid}_{int(hot)}_{int(cold)}'
            for hmode, hdr in [('d1_header', MEDIAN_HEADER), ('inherited', None)]:
                tasks.append({
                    'batch': 't2_cold_tank',
                    'field_tag': ftag,
                    'fluid': fluid,
                    'hot_C': hot,
                    'cold_C': cold,
                    'minimum_C': float(tmin),
                    'hours_list': HOURS_13,
                    'strategy': 'steady',
                    'recycle': False,
                    'header': hdr,
                    'extra': {'scenario': hmode},
                })
    df = _run_tasks(tasks, workers, 't2_cold_tank')

    # Add storage mass and split tank cost columns
    dh_list, m_spec_list, c_flat_list, c_split_dh_list, c_split_vol_list, fw_flag = [], [], [], [], [], []
    for _, r in df.iterrows():
        htf = make_htf(r['fluid'])
        dh = enthalpy(htf, float(r['hot_C']), float(r['cold_C']))
        m_spec = 3.6e6 / dh
        v_spec = m_spec / htf._rho(float(r['cold_C']))
        c_salt = m_spec * (1.0 + HEEL_FRAC) * SALT_PRICE_REF
        c_split_dh = c_salt + C_STRUCT_REF_KWHTH * (DH_REF_540_290 / dh)
        c_split_vol = c_salt + C_STRUCT_REF_KWHTH * (v_spec / V_SPEC_REF)
        dh_list.append(dh / 1e3)
        m_spec_list.append(m_spec)
        c_flat_list.append(direct_tes_unit_cost())
        c_split_dh_list.append(c_split_dh)
        c_split_vol_list.append(c_split_vol)
        fw_flag.append(bool(float(r['cold_C']) < 240.0))

    df['dh_kJ_kg'] = dh_list
    df['salt_kg_per_kWhth'] = m_spec_list
    df['c_tes_flat_CNY_kWhth'] = c_flat_list
    df['c_tes_split_dh_CNY_kWhth'] = c_split_dh_list
    df['c_tes_split_vol_CNY_kWhth'] = c_split_vol_list
    df['below_feedwater_240C_limit'] = fw_flag
    df['feedwater_note'] = np.where(
        df['below_feedwater_240C_limit'],
        'cold_C < 240 C: optimistic upper bound (Rankine feedwater preheat/efficiency penalty unmodeled)',
        'cold_C >= 240 C: within typical Rankine feedwater bound',
    )

    for cname, col in [('flat', 'c_tes_flat_CNY_kWhth'), ('split_dh', 'c_tes_split_dh_CNY_kWhth'), ('split_vol', 'c_tes_split_vol_CNY_kWhth')]:
        ev = _evaluate_pricing_df(df, econ, False, 'power', 0.0, c_tes_col=col)
        df[f'LCOE_net_{cname}'] = ev['LCOE_net_eval']
        df[f'LCOE_export_{cname}'] = ev['LCOE_export_eval']

    # Compute comparator best oil LCOEs for convenience
    o_d1_ref = _evaluate_pricing_df(df_oil_d1, econ, True, 'power', c_p_lit)
    o_inh = _evaluate_pricing_df(df_oil_inh, econ_inh, True, 'capacity', 0.0)
    df['oil_d1_best_net'] = float(o_d1_ref['LCOE_net_eval'].min())
    df['oil_d1_best_export'] = float(o_d1_ref['LCOE_export_eval'].min())
    df['oil_inh_best_net'] = float(o_inh['LCOE_net_eval'].min())
    df['oil_inh_best_export'] = float(o_inh['LCOE_export_eval'].min())

    df = df.sort_values(['scenario', 'fluid', 'minimum_C', 'hours']).reset_index(drop=True)
    df.to_csv(OUT / 't2_cold_tank_follows_tmin.csv', index=False)
    print(f'Saved {OUT / "t2_cold_tank_follows_tmin.csv"} ({len(df)} rows)', flush=True)
    return df


# ----------------------------------------------------------------------------- T3.1: Indirect TES Temperatures
def run_t3_indirect_tes_temperatures(workers: int, salt_scan_540: pd.DataFrame, c_p_lit: float = DEFAULT_CP_LIT):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, _, _ = _load_tmy_and_site()
    econ = _reconstructed_econ_dict(cfg)
    econ_inh = cfg['economics']
    df_oil_d1 = _ensure_d1_oil_0_12(workers)
    df_oil_inh = _ensure_inherited_oil_0_12(workers)

    # New oil TES configs: 383/297 (390/290, 7K) and 386/292 (393/285, 7K)
    tasks = []
    for label, ftag, seed_tag, hot, cold, app in [
        ('383_297_7K', 'therminol_vp1_390_290', 'vp1_390_290_cr304_sm25', 390.0, 290.0, 7.0),
        ('386_292_7K', 'vp1_393_285', 'vp1_393_285_cr299_sm25', 393.0, 285.0, 7.0),
    ]:
        for scen, rec, hdr, s_tag in [
            ('d1_header', True, MEDIAN_HEADER, seed_tag),
            ('inherited', False, None, None),
        ]:
            for h in HOURS_13:
                tasks.append({
                    'batch': 't3_indirect_tes',
                    'field_tag': ftag,
                    'seed_tag': s_tag,
                    'fluid': 'therminol_vp1',
                    'hot_C': hot,
                    'cold_C': cold,
                    'minimum_C': 12.0,
                    'approach_C': app,
                    'hours_list': [h],
                    'strategy': 'steady',
                    'recycle': rec,
                    'header': hdr,
                    'extra': {'tes_case': label, 'scenario': scen},
                })
    df_new = _run_tasks(tasks, workers, 't3_indirect_tes')

    df_375_d1 = df_oil_d1.copy()
    df_375_d1['tes_case'] = '375_305_15K'
    df_375_d1['scenario'] = 'd1_header'
    df_375_inh = df_oil_inh.copy()
    df_375_inh['tes_case'] = '375_305_15K'
    df_375_inh['scenario'] = 'inherited'
    df_oil_all = pd.concat([df_375_d1, df_375_inh, df_new], ignore_index=True)

    # Salt mass & TES cost formulations for indirect store
    dh_375 = enthalpy(_SS_REF, 375.0, 305.0)
    m_375 = 3.6e6 / dh_375  # 34.252 kg/kWh_th

    c_direct_ref = direct_tes_unit_cost()
    dh_vals, m_vals, c_comp_vals, c_flat_vals, c_salt_delta_vals, c_540_split_vals, c_sam282_vals = [], [], [], [], [], [], []
    for _, r in df_oil_all.iterrows():
        dh = enthalpy(_SS_REF, float(r['store_hot_C']), float(r['store_cold_C']))
        m_spec = 3.6e6 / dh
        dh_vals.append(dh / 1e3)
        m_vals.append(m_spec)
        c_comp_vals.append(indirect_tes_unit_cost(float(r['store_hot_C']), float(r['store_cold_C'])))
        c_flat_vals.append(c_direct_ref)
        c_salt_delta_vals.append(c_direct_ref + (m_spec - m_375) * (1.0 + HEEL_FRAC) * SALT_PRICE_REF)
        c_540_split_vals.append(m_spec * (1.0 + HEEL_FRAC) * SALT_PRICE_REF + C_STRUCT_REF_KWHTH * (DH_REF_540_290 / dh))
        c_sam282_vals.append(c_direct_ref * (62.0 / 22.0))

    df_oil_all['tes_dh_kJ_kg'] = dh_vals
    df_oil_all['tes_salt_kg_per_kWhth'] = m_vals
    df_oil_all['c_tes_component_built'] = c_comp_vals
    df_oil_all['c_tes_flat_100'] = c_flat_vals
    df_oil_all['c_tes_salt_delta_from_375'] = c_salt_delta_vals
    df_oil_all['c_tes_540_anchored_split'] = c_540_split_vals
    df_oil_all['c_tes_sam_ratio_282'] = c_sam282_vals

    # Compute LCOEs and parity T_min vs solar_salt 540/290
    _init_pool_worker()
    summary_rows = []
    raw_caches_tes = {'inherited': {}, 'd1_header': {}}
    for tes_case in ['375_305_15K', '383_297_7K', '386_292_7K']:
        for scen, hdr, econ_use, hx_list in [
            ('inherited', None, econ_inh, [('capacity', 0.0)]),
            ('d1_header', MEDIAN_HEADER, econ, [('power', cp) for cp in sorted(set(CP_GRID + [c_p_lit]))]),
        ]:
            sub_o = df_oil_all[(df_oil_all['tes_case'] == tes_case) & (df_oil_all['scenario'] == scen)]
            sub_s = salt_scan_540[salt_scan_540['scenario'] == scen]
            salt_spec = {
                'field_tag': 'solar_salt_540_290', 'fluid': 'solar_salt', 'hot_C': 540.0, 'cold_C': 290.0,
                'strategy': 'steady', 'header': hdr,
            }
            rc = raw_caches_tes[scen]
            modes = [
                ('component_built', 'c_tes_component_built'),
                ('flat_100', 'c_tes_flat_100'),
                ('salt_delta_from_375', 'c_tes_salt_delta_from_375'),
                ('540_anchored_split', 'c_tes_540_anchored_split'),
                ('sam_ratio_282', 'c_tes_sam_ratio_282'),
            ]
            app_case = float(sub_o['approach_K'].iloc[0])
            for cost_mode, oil_c_col in modes:
                for hx_mode, cp in hx_list:
                    cp_eff = hx_unit_cost_cP(app_case, c_p_ref=cp) if (scen == 'd1_header' and hx_mode == 'power') else cp
                    for metric in ('net', 'export'):
                        res = _find_bracket_and_solve(
                            sub_s, sub_o, econ_use, econ_use, salt_spec, metric,
                            hx_mode=hx_mode, c_P=cp, c_tes_oil_ov=oil_c_col, brent_refine=True,
                            raw_cache=rc,
                        )
                        summary_rows.append({
                            'row_type': 'parity_summary',
                            'tes_case': tes_case,
                            'scenario': scen,
                            'tes_cost_mode': cost_mode,
                            'hx_mode': hx_mode,
                            'c_P_CNY_kWth': cp,
                            'c_P_eff_CNY_kWth': cp_eff,
                            'metric': metric,
                            'tes_salt_kg_per_kWhth': float(sub_o['tes_salt_kg_per_kWhth'].iloc[0]),
                            'c_tes_oil_CNY_kWhth': float(sub_o[oil_c_col].iloc[0]),
                            **res,
                        })
        print(f'  TES {tes_case} parity done', flush=True)

    # Attach central c_P_lit component-built & flat LCOEs onto oil rows for inspection
    ev_cb = _evaluate_pricing_df(df_oil_all, econ, True, 'power', c_p_lit, c_tes_col='c_tes_component_built')
    df_oil_all['LCOE_net_component_central'] = ev_cb['LCOE_net_eval']
    df_oil_all['LCOE_export_component_central'] = ev_cb['LCOE_export_eval']
    ev_c = _evaluate_pricing_df(df_oil_all, econ, True, 'power', c_p_lit, c_tes_col='c_tes_flat_100')
    df_oil_all['LCOE_net_flat_central'] = ev_c['LCOE_net_eval']
    df_oil_all['LCOE_export_flat_central'] = ev_c['LCOE_export_eval']
    ev_d = _evaluate_pricing_df(df_oil_all, econ, True, 'power', c_p_lit, c_tes_col='c_tes_salt_delta_from_375')
    df_oil_all['LCOE_net_saltdelta_central'] = ev_d['LCOE_net_eval']
    df_oil_all['row_type'] = 'hourly_grid'

    out = pd.concat([df_oil_all, pd.DataFrame(summary_rows)], ignore_index=True)
    out.to_csv(OUT / 't3_indirect_tes_temperatures.csv', index=False)
    print(f'Saved {OUT / "t3_indirect_tes_temperatures.csv"} ({len(out)} rows)', flush=True)
    return out


# ----------------------------------------------------------------------------- T3.2: Solar Multiple 2.0 / 2.5 / 3.0
def run_t3_solar_multiple(workers: int, salt_scan_540: pd.DataFrame, c_p_lit: float = DEFAULT_CP_LIT):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, _, _ = _load_tmy_and_site()
    econ = _reconstructed_econ_dict(cfg)
    econ_inh = cfg['economics']
    df_oil_d1 = _ensure_d1_oil_0_12(workers)
    df_oil_inh = _ensure_inherited_oil_0_12(workers)

    tasks = []
    # Oil at SM = 2.0 (0..12) and SM = 3.0 (0..16)
    for sm, hrs, seed_tag in [(2.0, HOURS_13, 'vp1_390_290_cr320_sm20'), (3.0, HOURS_17, 'vp1_390_290_cr320_sm30')]:
        for scen, rec, hdr, stag in [('d1_header', True, MEDIAN_HEADER, seed_tag), ('inherited', False, None, None)]:
            for h in hrs:
                tasks.append({
                    'batch': 't3_sm_oil',
                    'field_tag': 'therminol_vp1_390_290',
                    'seed_tag': stag,
                    'fluid': 'therminol_vp1',
                    'hot_C': 390.0,
                    'cold_C': 290.0,
                    'minimum_C': 12.0,
                    'hours_list': [h],
                    'strategy': 'steady',
                    'recycle': rec,
                    'solar_multiple': sm,
                    'header': hdr,
                    'extra': {'scenario': scen},
                })
    # Salt at SM = 2.0 (0..12) and SM = 3.0 (0..16) across T_min 90..240 step 10 K
    for sm, hrs in [(2.0, HOURS_13), (3.0, HOURS_17)]:
        for tmin in range(90, 241, 10):
            for scen, hdr in [('d1_header', MEDIAN_HEADER), ('inherited', None)]:
                tasks.append({
                    'batch': f't3_sm_{int(sm*10)}_salt',
                    'field_tag': 'solar_salt_540_290',
                    'fluid': 'solar_salt',
                    'hot_C': 540.0,
                    'cold_C': 290.0,
                    'minimum_C': float(tmin),
                    'hours_list': hrs,
                    'strategy': 'steady',
                    'recycle': False,
                    'solar_multiple': sm,
                    'header': hdr,
                    'extra': {'scenario': scen},
                })
    # Also add SM=2.5 hours 13..16 check if needed? Prompt says "0..12 h (and check up to 16 h for SM=3.0!)"
    df_new = _run_tasks(tasks, workers, 't3_solar_multiple')
    df_new['row_type'] = 'hourly_grid'

    # Combine with SM=2.5 oil & salt scan
    s25 = salt_scan_540.copy()
    s25['row_type'] = 'hourly_grid'
    o25_d1 = df_oil_d1.copy(); o25_d1['scenario'] = 'd1_header'; o25_d1['row_type'] = 'hourly_grid'
    o25_inh = df_oil_inh.copy(); o25_inh['scenario'] = 'inherited'; o25_inh['row_type'] = 'hourly_grid'
    df_comb = pd.concat([df_new, s25, o25_d1, o25_inh], ignore_index=True)

    _init_pool_worker()
    parity_rows = []
    for sm, hrs in [(2.0, HOURS_13), (2.5, HOURS_13), (3.0, HOURS_17)]:
        for scen, hdr, econ_use, hx_list in [
            ('inherited', None, econ_inh, [('capacity', 0.0)]),
            ('d1_header', MEDIAN_HEADER, econ, [('power', cp) for cp in sorted(set(CP_GRID + [c_p_lit]))]),
        ]:
            sub_o = df_comb[(df_comb['fluid'] == 'therminol_vp1') & (df_comb['SM'] == sm) & (df_comb['scenario'] == scen)]
            sub_s = df_comb[(df_comb['fluid'] == 'solar_salt') & (df_comb['SM'] == sm) & (df_comb['scenario'] == scen)]
            salt_spec = {
                'field_tag': 'solar_salt_540_290', 'fluid': 'solar_salt', 'hot_C': 540.0, 'cold_C': 290.0,
                'strategy': 'steady', 'solar_multiple': sm, 'header': hdr,
            }
            rc_sm = {}
            for hx_mode, cp in hx_list:
                for metric in ('net', 'export'):
                    res = _find_bracket_and_solve(
                        sub_s, sub_o, econ_use, econ_use, salt_spec, metric,
                        hx_mode=hx_mode, c_P=cp, hours_grid=hrs, brent_refine=True,
                        raw_cache=rc_sm,
                    )
                    parity_rows.append({
                        'row_type': 'parity_summary',
                        'SM': sm,
                        'max_hours_searched': max(hrs),
                        'scenario': scen,
                        'hx_mode': hx_mode,
                        'c_P_CNY_kWth': cp,
                        'metric': metric,
                        **res,
                    })
                    print(f'  SM={sm} {scen} hx={hx_mode}:{cp} {metric}: {res["status"]} T*={res["parity_T_min_C"]} salt_H={res["salt_opt_hours"]} oil_H={res["oil_opt_hours"]}', flush=True)

    out = pd.concat([df_comb, pd.DataFrame(parity_rows)], ignore_index=True)
    out.to_csv(OUT / 't3_solar_multiple_sm20_25_30.csv', index=False)
    print(f'Saved {OUT / "t3_solar_multiple_sm20_25_30.csv"} ({len(out)} rows)', flush=True)
    return out


# ----------------------------------------------------------------------------- T3.3: Peak-First Dispatch
def run_t3_dispatch_peak_first(workers: int, salt_scan_540: pd.DataFrame, c_p_lit: float = DEFAULT_CP_LIT):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, _, _ = _load_tmy_and_site()
    econ = _reconstructed_econ_dict(cfg)
    econ_inh = cfg['economics']
    df_oil_d1 = _ensure_d1_oil_0_12(workers)
    df_oil_inh = _ensure_inherited_oil_0_12(workers)

    tasks = []
    for scen, rec, hdr, stag in [('d1_header', True, MEDIAN_HEADER, 'vp1_390_290_cr320_sm25'), ('inherited', False, None, None)]:
        for h in HOURS_13:
            tasks.append({
                'batch': 't3_dispatch_oil',
                'field_tag': 'therminol_vp1_390_290',
                'seed_tag': stag,
                'fluid': 'therminol_vp1',
                'hot_C': 390.0,
                'cold_C': 290.0,
                'minimum_C': 12.0,
                'hours_list': [h],
                'strategy': 'steady',
                'recycle': rec,
                'dispatch': 'peak_first',
                'header': hdr,
                'extra': {'scenario': scen},
            })
        for tmin in sorted(set(range(90, 241, 10)) | {238}):
            tasks.append({
                'batch': 't3_dispatch_salt',
                'field_tag': 'solar_salt_540_290',
                'fluid': 'solar_salt',
                'hot_C': 540.0,
                'cold_C': 290.0,
                'minimum_C': float(tmin),
                'hours_list': HOURS_13,
                'strategy': 'steady',
                'recycle': False,
                'dispatch': 'peak_first',
                'header': hdr,
                'extra': {'scenario': scen},
            })
    df_pf = _run_tasks(tasks, workers, 't3_dispatch_peak_first')
    df_pf['row_type'] = 'hourly_grid'

    s_nv = salt_scan_540.copy(); s_nv['row_type'] = 'hourly_grid'
    o_nv_d1 = df_oil_d1.copy(); o_nv_d1['scenario'] = 'd1_header'; o_nv_d1['row_type'] = 'hourly_grid'
    o_nv_inh = df_oil_inh.copy(); o_nv_inh['scenario'] = 'inherited'; o_nv_inh['row_type'] = 'hourly_grid'
    df_comb = pd.concat([df_pf, s_nv, o_nv_d1, o_nv_inh], ignore_index=True)

    _init_pool_worker()
    parity_rows = []
    for disp in ['nonvalley', 'peak_first']:
        for scen, hdr, econ_use, hx_list in [
            ('inherited', None, econ_inh, [('capacity', 0.0)]),
            ('d1_header', MEDIAN_HEADER, econ, [('power', cp) for cp in sorted(set(CP_GRID + [c_p_lit]))]),
        ]:
            sub_o = df_comb[(df_comb['fluid'] == 'therminol_vp1') & (df_comb['dispatch'] == disp) & (df_comb['scenario'] == scen)]
            sub_s = df_comb[(df_comb['fluid'] == 'solar_salt') & (df_comb['dispatch'] == disp) & (df_comb['scenario'] == scen)]
            salt_spec = {
                'field_tag': 'solar_salt_540_290', 'fluid': 'solar_salt', 'hot_C': 540.0, 'cold_C': 290.0,
                'strategy': 'steady', 'dispatch': disp, 'header': hdr,
            }
            rc_disp = {}
            for hx_mode, cp in hx_list:
                for metric in ('net', 'export'):
                    res = _find_bracket_and_solve(
                        sub_s, sub_o, econ_use, econ_use, salt_spec, metric,
                        hx_mode=hx_mode, c_P=cp, brent_refine=True, raw_cache=rc_disp,
                    )
                    o_ev = _evaluate_pricing_df(sub_o, econ_use, True, hx_mode, cp)
                    o_idx = o_ev['LCOE_net_eval' if metric == 'net' else 'LCOE_export_eval'].idxmin()
                    parity_rows.append({
                        'row_type': 'parity_summary',
                        'dispatch': disp,
                        'scenario': scen,
                        'hx_mode': hx_mode,
                        'c_P_CNY_kWth': cp,
                        'metric': metric,
                        'oil_VF_at_opt': float(o_ev.loc[o_idx, 'VF']),
                        **res,
                    })
                    print(f'  dispatch={disp} {scen} hx={hx_mode}:{cp} {metric}: T*={res["parity_T_min_C"]} oil_H={res["oil_opt_hours"]} oil_VF={o_ev.loc[o_idx, "VF"]:.4f}', flush=True)

    out = pd.concat([df_comb, pd.DataFrame(parity_rows)], ignore_index=True)
    out.to_csv(OUT / 't3_dispatch_peak_first.csv', index=False)
    print(f'Saved {OUT / "t3_dispatch_peak_first.csv"} ({len(out)} rows)', flush=True)
    return out


# ----------------------------------------------------------------------------- T3.4: Pumping & Differential Parasitics
def run_t3_pumping_and_parasitics(workers: int, c_p_lit: float = DEFAULT_CP_LIT):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, _, _ = _load_tmy_and_site()
    econ = _reconstructed_econ_dict(cfg)

    tasks = []
    # Explicit Darcy-Colebrook pumping across aux_frac in {0.05, 0.06, 0.07, 0.08, 0.09} at eta_pump=0.70,
    # plus SAM-default eta_pump=0.85 sensitivity at aux_frac=0.07
    pump_configs = [(aux, 0.7) for aux in [0.05, 0.06, 0.07, 0.08, 0.09]] + [(0.07, 0.85)]
    for aux, eta_p in pump_configs:
        pump = {'aux_frac': aux, 'eta_pump': eta_p}
        p_label = f'darcy_aux_{aux:.2f}' if abs(eta_p - 0.7) < 1e-6 else f'darcy_aux_{aux:.2f}_eta_{eta_p:.2f}'
        # Oil 390/290
        for h in HOURS_13:
            tasks.append({
                'batch': 't3_pump_oil',
                'field_tag': 'therminol_vp1_390_290',
                'seed_tag': 'vp1_390_290_cr320_sm25',
                'fluid': 'therminol_vp1',
                'hot_C': 390.0,
                'cold_C': 290.0,
                'minimum_C': 12.0,
                'hours_list': [h],
                'strategy': 'steady',
                'recycle': True,
                'header': MEDIAN_HEADER,
                'pump': pump,
                'extra': {'scenario': 'd1_header', 'pump_case': p_label},
            })
        # Solar Salt 540/290 (scan 90..240 step 10 K + 238)
        for tmin in sorted(set(range(90, 241, 10)) | {238}):
            tasks.append({
                'batch': 't3_pump_salt',
                'field_tag': 'solar_salt_540_290',
                'fluid': 'solar_salt',
                'hot_C': 540.0,
                'cold_C': 290.0,
                'minimum_C': float(tmin),
                'hours_list': HOURS_13,
                'strategy': 'steady',
                'recycle': False,
                'header': MEDIAN_HEADER,
                'pump': pump,
                'extra': {'scenario': 'd1_header', 'pump_case': p_label},
            })
    # Also HitecXL 500/290 with aux_frac=0.07 at eta_pump in {0.70, 0.85} across 120..240 C
    for eta_p in (0.7, 0.85):
        p_label = 'darcy_aux_0.07' if abs(eta_p - 0.7) < 1e-6 else f'darcy_aux_0.07_eta_{eta_p:.2f}'
        for tmin in sorted(set(range(120, 241, 10)) | {170, 238}):
            tasks.append({
                'batch': 't3_pump_hitecxl',
                'field_tag': 'hitec_xl_500_290',
                'fluid': 'hitec_xl',
                'hot_C': 500.0,
                'cold_C': 290.0,
                'minimum_C': float(tmin),
                'hours_list': HOURS_13,
                'strategy': 'steady',
                'recycle': False,
                'header': MEDIAN_HEADER,
                'pump': {'aux_frac': 0.07, 'eta_pump': eta_p},
                'extra': {'scenario': 'd1_header', 'pump_case': p_label},
            })

    df = _run_tasks(tasks, workers, 't3_pumping')
    df['row_type'] = 'hourly_grid'
    df_oil_d1 = _ensure_d1_oil_0_12(workers)
    o_fixed = df_oil_d1.copy()
    o_fixed['scenario'] = 'd1_header'
    o_fixed['pump_case'] = 'fixed_10pct_baseline'
    o_fixed['row_type'] = 'hourly_grid'
    df = pd.concat([df, o_fixed], ignore_index=True)

    _init_pool_worker()
    parity_rows = []
    pairs = [
        ('solar_salt', 540.0, 'solar_salt_540_290', 0.07, 0.07, 0.7, 'symmetric_0.07_0.07'),
        ('solar_salt', 540.0, 'solar_salt_540_290', 0.07, 0.07, 0.85, 'symmetric_0.07_0.07_eta0.85'),
        ('solar_salt', 540.0, 'solar_salt_540_290', 0.06, 0.07, 0.7, 'diff_salt_minus_0.01'),
        ('solar_salt', 540.0, 'solar_salt_540_290', 0.08, 0.07, 0.7, 'diff_salt_plus_0.01'),
        ('solar_salt', 540.0, 'solar_salt_540_290', 0.05, 0.07, 0.7, 'diff_salt_minus_0.02'),
        ('solar_salt', 540.0, 'solar_salt_540_290', 0.09, 0.07, 0.7, 'diff_salt_plus_0.02'),
        ('solar_salt', 540.0, 'solar_salt_540_290', 0.07, 0.06, 0.7, 'diff_oil_minus_0.01'),
        ('solar_salt', 540.0, 'solar_salt_540_290', 0.07, 0.08, 0.7, 'diff_oil_plus_0.01'),
        ('solar_salt', 540.0, 'solar_salt_540_290', 0.07, 0.05, 0.7, 'diff_oil_minus_0.02'),
        ('solar_salt', 540.0, 'solar_salt_540_290', 0.07, 0.09, 0.7, 'diff_oil_plus_0.02'),
        ('hitec_xl', 500.0, 'hitec_xl_500_290', 0.07, 0.07, 0.7, 'hitecxl_symmetric_0.07'),
        ('hitec_xl', 500.0, 'hitec_xl_500_290', 0.07, 0.07, 0.85, 'hitecxl_symmetric_0.07_eta0.85'),
    ]
    raw_caches_pump = {}
    for s_fluid, s_hot, s_tag, aux_s, aux_o, eta_p, label in pairs:
        o_pcase = f'darcy_aux_{aux_o:.2f}' if abs(eta_p - 0.7) < 1e-6 else f'darcy_aux_{aux_o:.2f}_eta_{eta_p:.2f}'
        s_pcase = f'darcy_aux_{aux_s:.2f}' if abs(eta_p - 0.7) < 1e-6 else f'darcy_aux_{aux_s:.2f}_eta_{eta_p:.2f}'
        sub_o = df[(df['fluid'] == 'therminol_vp1') & (df['aux_frac'] == aux_o) & (df['pump_case'] == o_pcase)]
        sub_s = df[(df['fluid'] == s_fluid) & (df['hot_C'] == s_hot) & (df['aux_frac'] == aux_s) & (df['pump_case'] == s_pcase)]
        salt_spec = {
            'field_tag': s_tag, 'fluid': s_fluid, 'hot_C': s_hot, 'cold_C': 290.0,
            'strategy': 'steady', 'header': MEDIAN_HEADER,
            'pump': {'aux_frac': aux_s, 'eta_pump': eta_p},
        }
        rc = raw_caches_pump.setdefault((s_fluid, s_hot, aux_s, eta_p), {})
        for cp in sorted(set(CP_GRID + [c_p_lit])):
            for metric in ('net', 'export'):
                res = _find_bracket_and_solve(
                    sub_s, sub_o, econ, econ, salt_spec, metric,
                    hx_mode='power', c_P=cp, brent_refine=True, raw_cache=rc,
                )
                parity_rows.append({
                    'row_type': 'parity_summary',
                    'pair_label': label,
                    'salt_fluid': s_fluid,
                    'salt_aux_frac': aux_s,
                    'oil_aux_frac': aux_o,
                    'eta_pump': eta_p,
                    'c_P_CNY_kWth': cp,
                    'metric': metric,
                    **res,
                })
        print(f'  pump {label} cp={c_p_lit} done', flush=True)

    out = pd.concat([df, pd.DataFrame(parity_rows)], ignore_index=True)
    out.to_csv(OUT / 't3_pumping_and_parasitics.csv', index=False)
    print(f'Saved {OUT / "t3_pumping_and_parasitics.csv"} ({len(out)} rows)', flush=True)
    return out


# ----------------------------------------------------------------------------- T3.5: Powerblock Efficiency
def run_t3_powerblock_efficiency(workers: int, salt_scan_540: pd.DataFrame, c_p_lit: float = DEFAULT_CP_LIT):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, _, _ = _load_tmy_and_site()
    econ = _reconstructed_econ_dict(cfg)
    df_oil_d1 = _ensure_d1_oil_0_12(workers)

    # Literature-calibrated gross efficiency pair: salt 41.5% @540C, oil 37.5% @390C
    t_cond_k = 45.0 + 273.15
    f2_lit_salt = 0.415 / (1.0 - t_cond_k / (540.0 - 28.0 + 273.15))
    f2_lit_oil = 0.375 / (1.0 - t_cond_k / (390.0 - 28.0 + 273.15))

    tasks = []
    for f2 in [0.70, 0.78, f2_lit_oil]:
        for h in HOURS_13:
            tasks.append({
                'batch': 't3_pb_oil',
                'field_tag': 'therminol_vp1_390_290',
                'seed_tag': 'vp1_390_290_cr320_sm25',
                'fluid': 'therminol_vp1',
                'hot_C': 390.0,
                'cold_C': 290.0,
                'minimum_C': 12.0,
                'hours_list': [h],
                'strategy': 'steady',
                'recycle': True,
                'header': MEDIAN_HEADER,
                'f_2nd': f2,
                'extra': {'scenario': 'd1_header'},
            })
    for f2 in [0.70, 0.78, f2_lit_salt]:
        for tmin in sorted(set(range(90, 241, 10)) | {238}):
            tasks.append({
                'batch': 't3_pb_salt',
                'field_tag': 'solar_salt_540_290',
                'fluid': 'solar_salt',
                'hot_C': 540.0,
                'cold_C': 290.0,
                'minimum_C': float(tmin),
                'hours_list': HOURS_13,
                'strategy': 'steady',
                'recycle': False,
                'header': MEDIAN_HEADER,
                'f_2nd': f2,
                'extra': {'scenario': 'd1_header'},
            })
    df_new = _run_tasks(tasks, workers, 't3_powerblock')
    df_new['row_type'] = 'hourly_grid'

    s74 = salt_scan_540[salt_scan_540['scenario'] == 'd1_header'].copy(); s74['row_type'] = 'hourly_grid'
    o74 = df_oil_d1.copy(); o74['scenario'] = 'd1_header'; o74['row_type'] = 'hourly_grid'
    df_comb = pd.concat([df_new, s74, o74], ignore_index=True)

    _init_pool_worker()
    parity_rows = []
    pb_cases = [
        ('carnot_0.70', 0.70, 0.70),
        ('carnot_0.74_baseline', 0.74, 0.74),
        ('carnot_0.78', 0.78, 0.78),
        ('lit_pair_salt41.5_oil37.5', f2_lit_salt, f2_lit_oil),
    ]
    for label, f_s, f_o in pb_cases:
        sub_o = df_comb[(df_comb['fluid'] == 'therminol_vp1') & (np.isclose(df_comb['f_2nd'], f_o))]
        sub_s = df_comb[(df_comb['fluid'] == 'solar_salt') & (np.isclose(df_comb['f_2nd'], f_s))]
        salt_spec = {
            'field_tag': 'solar_salt_540_290', 'fluid': 'solar_salt', 'hot_C': 540.0, 'cold_C': 290.0,
            'strategy': 'steady', 'header': MEDIAN_HEADER, 'f_2nd': f_s,
        }
        rc_pb = {}
        for cp in sorted(set(CP_GRID + [c_p_lit])):
            for metric in ('net', 'export'):
                res = _find_bracket_and_solve(
                    sub_s, sub_o, econ, econ, salt_spec, metric,
                    hx_mode='power', c_P=cp, brent_refine=True, raw_cache=rc_pb,
                )
                parity_rows.append({
                    'row_type': 'parity_summary',
                    'pb_case': label,
                    'f_2nd_salt': f_s,
                    'f_2nd_oil': f_o,
                    'c_P_CNY_kWth': cp,
                    'metric': metric,
                    **res,
                })
        print(f'  PB {label} done', flush=True)

    out = pd.concat([df_comb, pd.DataFrame(parity_rows)], ignore_index=True)
    out.to_csv(OUT / 't3_powerblock_efficiency.csv', index=False)
    print(f'Saved {OUT / "t3_powerblock_efficiency.csv"} ({len(out)} rows)', flush=True)
    return out


# ----------------------------------------------------------------------------- T3.6: Tank Loss Scaling
def run_t3_tank_loss_scaling(workers: int, salt_scan_540: pd.DataFrame, c_p_lit: float = DEFAULT_CP_LIT):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, _, _ = _load_tmy_and_site()
    econ = _reconstructed_econ_dict(cfg)
    df_oil_d1 = _ensure_d1_oil_0_12(workers)

    # Geometric (capacity)^(2/3) effective daily loss fractions referenced at 6 h
    cap23_map = {str(h): (0.015 * ((6.0 / h) ** (1.0 / 3.0)) if h > 0 else 0.0) for h in HOURS_13}
    # Cross-fluid volume-based (V_tank / V_salt6h)^(2/3) check for oil (oil 375/305 has 3.61x volume/kWh_th)
    rho_ss = _SS_REF._rho(290.0)
    dh_375 = enthalpy(_SS_REF, 375.0, 305.0)
    vol_ratio_per_kwh = (DH_REF_540_290 / dh_375) * (rho_ss / _SS_REF._rho(305.0))  # ~3.61x
    r_th_ratio = float(df_oil_d1['rated_thermal_MW'].iloc[0]) / float(salt_scan_540['rated_thermal_MW'].iloc[0])
    oil_vol23_map = {
        str(h): (0.015 * ((vol_ratio_per_kwh * r_th_ratio * h / 6.0) ** (2.0 / 3.0)) * (6.0 / (r_th_ratio * h)) if h > 0 else 0.0)
        for h in HOURS_13
    }

    cases = [
        ('loss_0.005_own', 0.005, 'own', None),
        ('loss_0.030_own', 0.030, 'own', None),
        ('loss_0.015_salt515', 0.015, 'salt515', None),
        ('loss_0.005_salt515', 0.005, 'salt515', None),
        ('loss_0.030_salt515', 0.030, 'salt515', None),
        ('area_scaling_cap23_own', 0.015, 'own', cap23_map),
    ]
    tasks = []
    for cname, tfrac, tref, tmap in cases:
        # Oil run (note: for salt, tank_ref='salt515' is identical to 'own', so skip duplicate salt run)
        for h in HOURS_13:
            t_oil = {
                'batch': 't3_tank_oil',
                'field_tag': 'therminol_vp1_390_290',
                'seed_tag': 'vp1_390_290_cr320_sm25',
                'fluid': 'therminol_vp1',
                'hot_C': 390.0,
                'cold_C': 290.0,
                'minimum_C': 12.0,
                'hours_list': [h],
                'strategy': 'steady',
                'recycle': True,
                'header': MEDIAN_HEADER,
                'tank_loss_frac': tfrac,
                'tank_ref': tref,
                'extra': {'scenario': 'd1_header', 'tank_case': cname},
            }
            if tmap is not None:
                t_oil['tank_loss_frac_map'] = tmap
            tasks.append(t_oil)
        if tref == 'own':
            for tmin in sorted(set(range(90, 241, 10)) | {238}):
                t_salt = {
                    'batch': 't3_tank_salt',
                    'field_tag': 'solar_salt_540_290',
                    'fluid': 'solar_salt',
                    'hot_C': 540.0,
                    'cold_C': 290.0,
                    'minimum_C': float(tmin),
                    'hours_list': HOURS_13,
                    'strategy': 'steady',
                    'recycle': False,
                    'header': MEDIAN_HEADER,
                    'tank_loss_frac': tfrac,
                    'tank_ref': 'own',
                    'extra': {'scenario': 'd1_header', 'tank_case': cname},
                }
                if tmap is not None:
                    t_salt['tank_loss_frac_map'] = tmap
                tasks.append(t_salt)

    # Also oil volume-based (V/V_salt6h)^(2/3) scaling under salt515 reference
    for h in HOURS_13:
        tasks.append({
            'batch': 't3_tank_oil',
            'field_tag': 'therminol_vp1_390_290',
            'seed_tag': 'vp1_390_290_cr320_sm25',
            'fluid': 'therminol_vp1',
            'hot_C': 390.0,
            'cold_C': 290.0,
            'minimum_C': 12.0,
            'hours_list': [h],
            'strategy': 'steady',
            'recycle': True,
            'header': MEDIAN_HEADER,
            'tank_loss_frac': 0.015,
            'tank_loss_frac_map': oil_vol23_map,
            'tank_ref': 'salt515',
            'extra': {'scenario': 'd1_header', 'tank_case': 'oil_vol23_salt515'},
        })

    df_new = _run_tasks(tasks, workers, 't3_tank_loss')
    df_new['row_type'] = 'hourly_grid'

    s_base = salt_scan_540[salt_scan_540['scenario'] == 'd1_header'].copy()
    s_base['tank_case'] = 'loss_0.015_own_baseline'; s_base['row_type'] = 'hourly_grid'
    o_base = df_oil_d1.copy()
    o_base['tank_case'] = 'loss_0.015_own_baseline'; o_base['scenario'] = 'd1_header'; o_base['row_type'] = 'hourly_grid'
    df_comb = pd.concat([df_new, s_base, o_base], ignore_index=True)

    _init_pool_worker()
    parity_rows = []
    eval_cases = [
        ('loss_0.015_own_baseline', 'loss_0.015_own_baseline', 0.015, 'own', None),
        ('loss_0.005_own', 'loss_0.005_own', 0.005, 'own', None),
        ('loss_0.030_own', 'loss_0.030_own', 0.030, 'own', None),
        ('loss_0.015_salt515', 'loss_0.015_own_baseline', 0.015, 'salt515', None),
        ('loss_0.005_salt515', 'loss_0.005_own', 0.005, 'salt515', None),
        ('loss_0.030_salt515', 'loss_0.030_own', 0.030, 'salt515', None),
        ('area_scaling_cap23_own', 'area_scaling_cap23_own', 0.015, 'own', cap23_map),
        ('oil_vol23_salt515', 'area_scaling_cap23_own', 0.015, 'own', cap23_map),
    ]
    raw_caches_tank = {}
    for o_cname, s_cname, tfrac, tref, smap in eval_cases:
        sub_o = df_comb[(df_comb['fluid'] == 'therminol_vp1') & (df_comb['tank_case'] == o_cname)]
        sub_s = df_comb[(df_comb['fluid'] == 'solar_salt') & (df_comb['tank_case'] == s_cname)]
        salt_spec = {
            'field_tag': 'solar_salt_540_290', 'fluid': 'solar_salt', 'hot_C': 540.0, 'cold_C': 290.0,
            'strategy': 'steady', 'header': MEDIAN_HEADER, 'tank_loss_frac': tfrac, 'tank_ref': 'own',
        }
        if smap is not None:
            salt_spec['tank_loss_frac_map'] = smap
        rc_t = raw_caches_tank.setdefault(s_cname, {})
        for cp in sorted(set(CP_GRID + [c_p_lit])):
            for metric in ('net', 'export'):
                res = _find_bracket_and_solve(
                    sub_s, sub_o, econ, econ, salt_spec, metric,
                    hx_mode='power', c_P=cp, brent_refine=True, raw_cache=rc_t,
                )
                parity_rows.append({
                    'row_type': 'parity_summary',
                    'tank_case': o_cname,
                    'c_P_CNY_kWth': cp,
                    'metric': metric,
                    **res,
                })
        print(f'  tank_loss {o_cname} done', flush=True)

    out = pd.concat([df_comb, pd.DataFrame(parity_rows)], ignore_index=True)
    out.to_csv(OUT / 't3_tank_loss_scaling.csv', index=False)
    print(f'Saved {OUT / "t3_tank_loss_scaling.csv"} ({len(out)} rows)', flush=True)
    return out


# ----------------------------------------------------------------------------- T3.7: 350 MW / 100 MW / 50 MW Utility-Scale Check
def run_t3_100mw_gross_plant_scale(workers: int, salt_scan_540: pd.DataFrame, c_p_lit: float = DEFAULT_CP_LIT):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, _, _ = _load_tmy_and_site()
    econ_base = _reconstructed_econ_dict(cfg)
    econ_350 = {**econ_base, 'plant_scale_MW_gross': 350.0}
    econ_100 = {**econ_base, 'plant_scale_MW_gross': 100.0}
    econ_50_v2 = {**econ_base, 'plant_scale_MW_gross': 50.0}
    econ_50_unit = {
        **econ_base,
        'plant_scale_MW_gross': 50.0,
        'powerblock_cost_per_MW_gross': 3.30e6,  # small-plant 50 MW upper sensitivity (~3,300 CNY/kW_gross)
        'opex_frac': 0.018,
        'opex_frac_salt': 0.018,
        'opex_frac_oil': 0.018,
    }
    df_oil_d1 = _ensure_d1_oil_0_12(workers)

    # Single-loop rated net & gross electric power
    s_re_1 = float(salt_scan_540['rated_electric_MW'].iloc[0])
    o_re_1 = float(df_oil_d1['rated_electric_MW'].iloc[0])
    s_gross_1 = s_re_1 / 0.90  # 0.378140 MW_gross
    o_gross_1 = o_re_1 / 0.90  # 0.331656 MW_gross

    n_salt_350 = round(350.0 / s_gross_1)  # 926 loops -> 350.16 MW_g
    n_oil_350 = round(350.0 / o_gross_1)   # 1055 loops -> 349.90 MW_g
    n_salt_100 = round(100.0 / s_gross_1)  # 264 loops -> 99.83 MW_g
    n_oil_100 = round(100.0 / o_gross_1)   # 302 loops -> 100.16 MW_g
    n_salt_50 = round(50.0 / s_gross_1)    # 132 loops -> 49.91 MW_g
    n_oil_50 = round(50.0 / o_gross_1)     # 151 loops -> 50.08 MW_g

    hdr_sublinear = {'length_m': 45.0, 'U_W_mK': 0.55, 'inventory_m3': 2.5}
    hdr_heavy = {'length_m': 80.0, 'U_W_mK': 0.40, 'inventory_m3': 4.0}
    tasks = []
    for hlabel, hdr in [('utility_sublinear_45m', hdr_sublinear), ('utility_heavy_80m', hdr_heavy)]:
        for h in HOURS_13:
            tasks.append({
                'batch': 't3_50mwe_oil',
                'field_tag': 'therminol_vp1_390_290',
                'seed_tag': 'vp1_390_290_cr320_sm25',
                'fluid': 'therminol_vp1',
                'hot_C': 390.0,
                'cold_C': 290.0,
                'minimum_C': 12.0,
                'hours_list': [h],
                'strategy': 'steady',
                'recycle': True,
                'header': hdr,
                'extra': {'scenario': hlabel},
            })
        for tmin in sorted(set(range(90, 241, 10)) | {238}):
            tasks.append({
                'batch': 't3_50mwe_salt',
                'field_tag': 'solar_salt_540_290',
                'fluid': 'solar_salt',
                'hot_C': 540.0,
                'cold_C': 290.0,
                'minimum_C': float(tmin),
                'hours_list': HOURS_13,
                'strategy': 'steady',
                'recycle': False,
                'header': hdr,
                'extra': {'scenario': hlabel},
            })
    df_new = _run_tasks(tasks, workers, 't3_100mw_headers')
    df_new['row_type'] = 'hourly_grid'

    s_d1 = salt_scan_540[salt_scan_540['scenario'] == 'd1_header'].copy(); s_d1['row_type'] = 'hourly_grid'
    o_d1 = df_oil_d1.copy(); o_d1['scenario'] = 'd1_header'; o_d1['row_type'] = 'hourly_grid'
    df_comb = pd.concat([df_new, s_d1, o_d1], ignore_index=True)

    _init_pool_worker()
    rows = []
    raw_cache_by_hdr = {'d1_header': {}, 'utility_sublinear_45m': {}, 'utility_heavy_80m': {}}
    # Part A: 350 MW (main reference) & 100 MW gross plants across headers and fixed BOP (0..3 M CNY/MW_gross)
    for target_mw, econ_sc, n_s, n_o, row_t, basis_lbl in [
        (350.0, econ_350, n_salt_350, n_oil_350, 'plant_350mw_summary', '350MW_v2'),
        (100.0, econ_100, n_salt_100, n_oil_100, 'plant_100mw_summary', '100MW_v2_scaled_htf'),
    ]:
        for hlabel, hdr in [
            ('d1_header', MEDIAN_HEADER),
            ('utility_sublinear_45m', hdr_sublinear),
            ('utility_heavy_80m', hdr_heavy),
        ]:
            sub_o = df_comb[(df_comb['fluid'] == 'therminol_vp1') & (df_comb['scenario'] == hlabel)].copy()
            sub_s = df_comb[(df_comb['fluid'] == 'solar_salt') & (df_comb['scenario'] == hlabel)].copy()
            salt_spec = {
                'field_tag': 'solar_salt_540_290', 'fluid': 'solar_salt', 'hot_C': 540.0, 'cold_C': 290.0,
                'strategy': 'steady', 'header': hdr,
            }
            rc = raw_cache_by_hdr[hlabel]
            for fixed_per_mw in [0.0, 1.0, 2.0, 3.0]:
                fixed_bop_m_cny = fixed_per_mw * target_mw
                fixed_cny = fixed_bop_m_cny * 1e6
                for cp in sorted(set(CP_GRID + [c_p_lit])):
                    for metric in ('net', 'export'):
                        o_ev = _evaluate_pricing_df(
                            sub_o, econ_sc, True, 'power', cp, fixed_cost_CNY=fixed_cny, n_loops=float(n_o),
                        )
                        lcol = 'LCOE_net_eval' if metric == 'net' else 'LCOE_export_eval'
                        o_idx = o_ev[lcol].idxmin()
                        oil_best_lcoe = float(o_ev.loc[o_idx, lcol])
                        oil_best_h = int(o_ev.loc[o_idx, 'hours'])

                        s_ev = _evaluate_pricing_df(
                            sub_s, econ_sc, False, 'power', cp, fixed_cost_CNY=fixed_cny, n_loops=float(n_s),
                        )
                        env_rows = []
                        for tau, grp in s_ev.groupby('tau_C'):
                            idx = grp[lcol].idxmin()
                            env_rows.append((float(tau), int(grp.loc[idx, 'hours']), float(grp.loc[idx, lcol]) - oil_best_lcoe))
                        env_rows.sort(key=lambda x: x[0])
                        taus = [r[0] for r in env_rows]
                        gaps = [r[2] for r in env_rows]
                        bracket = next(((taus[i], taus[i + 1]) for i in range(len(env_rows) - 1) if gaps[i] * gaps[i + 1] <= 0), None)
                        if bracket is None:
                            status = 'SALT_ALWAYS_CHEAPER' if all(g < 0 for g in gaps) else 'OIL_ALWAYS_CHEAPER'
                            res = {'status': status, 'parity_T_min_C': None, 'salt_opt_hours': env_rows[0][1], 'residual_CNY_MWh': None}
                        else:
                            res = _solve_brent_root(
                                oil_best_lcoe, metric, econ_sc, salt_spec, bracket[0], bracket[1],
                                hx_mode='power', c_P=cp, fixed_cost_CNY=fixed_cny, n_loops=float(n_s),
                                raw_cache=rc,
                            )
                        rows.append({
                            'row_type': row_t,
                            'unit_price_basis': basis_lbl,
                            'target_plant_MW_gross': target_mw,
                            'header_case': hlabel,
                            'header_length_m': hdr['length_m'],
                            'header_U_W_mK': hdr['U_W_mK'],
                            'header_inventory_m3': hdr['inventory_m3'],
                            'n_loops_salt': n_s,
                            'n_loops_oil': n_o,
                            'plant_gross_MW_salt': n_s * s_gross_1,
                            'plant_gross_MW_oil': n_o * o_gross_1,
                            'plant_rated_MWe_salt': n_s * s_re_1,
                            'plant_rated_MWe_oil': n_o * o_re_1,
                            'fixed_BOP_M_CNY': fixed_bop_m_cny,
                            'fixed_BOP_M_CNY_per_MW_gross': fixed_per_mw,
                            'c_P_CNY_kWth': cp,
                            'metric': metric,
                            'oil_opt_hours': oil_best_h,
                            'oil_best_LCOE_CNY_MWh': oil_best_lcoe,
                            **res,
                        })
            print(f'  {target_mw:.0f}MW_gross {hlabel} done', flush=True)

    # Part B: Separate HTF share / unit-price effect across 50 MW, 100 MW, and 350 MW gross plants
    sub_o_d1 = df_comb[(df_comb['fluid'] == 'therminol_vp1') & (df_comb['scenario'] == 'd1_header')].copy()
    sub_s_d1 = df_comb[(df_comb['fluid'] == 'solar_salt') & (df_comb['scenario'] == 'd1_header')].copy()
    salt_spec_d1 = {'field_tag': 'solar_salt_540_290', 'fluid': 'solar_salt', 'hot_C': 540.0, 'cold_C': 290.0, 'strategy': 'steady', 'header': MEDIAN_HEADER}
    raw_cache_d1 = raw_cache_by_hdr['d1_header']
    for ulabel, econ_u, n_s, n_o, fixed_list in [
        ('350MW_v2_on_350MW_gross', econ_350, n_salt_350, n_oil_350, [0.0, 350.0, 700.0]),
        ('350MW_v2_on_100MW_gross', econ_100, n_salt_100, n_oil_100, [0.0, 200.0]),
        ('350MW_v2_on_50MW_gross', econ_50_v2, n_salt_50, n_oil_50, [0.0, 100.0]),
        ('50MW_small_unit_prices_on_50MW_gross', econ_50_unit, n_salt_50, n_oil_50, [0.0, 100.0]),
    ]:
        for fixed_bop_m_cny in fixed_list:
            fixed_cny = fixed_bop_m_cny * 1e6
            for metric in ('net', 'export'):
                o_ev = _evaluate_pricing_df(sub_o_d1, econ_u, True, 'power', c_p_lit, fixed_cost_CNY=fixed_cny, n_loops=float(n_o))
                lcol = 'LCOE_net_eval' if metric == 'net' else 'LCOE_export_eval'
                o_idx = o_ev[lcol].idxmin()
                oil_best_lcoe = float(o_ev.loc[o_idx, lcol])
                oil_best_h = int(o_ev.loc[o_idx, 'hours'])
                s_ev = _evaluate_pricing_df(sub_s_d1, econ_u, False, 'power', c_p_lit, fixed_cost_CNY=fixed_cny, n_loops=float(n_s))
                env_rows = sorted(
                    [(float(tau), int(grp.loc[grp[lcol].idxmin(), 'hours']), float(grp.loc[grp[lcol].idxmin(), lcol]) - oil_best_lcoe)
                     for tau, grp in s_ev.groupby('tau_C')],
                    key=lambda x: x[0],
                )
                taus = [r[0] for r in env_rows]; gaps = [r[2] for r in env_rows]
                bracket = next(((taus[i], taus[i + 1]) for i in range(len(env_rows) - 1) if gaps[i] * gaps[i + 1] <= 0), None)
                res = _solve_brent_root(
                    oil_best_lcoe, metric, econ_u, salt_spec_d1, bracket[0], bracket[1],
                    hx_mode='power', c_P=c_p_lit, fixed_cost_CNY=fixed_cny, n_loops=float(n_s), raw_cache=raw_cache_d1,
                ) if bracket else {'status': 'NO_CROSSING', 'parity_T_min_C': None, 'salt_opt_hours': None, 'residual_CNY_MWh': None}
                rows.append({
                    'row_type': 'plant_scale_unit_price_comparison',
                    'unit_price_basis': ulabel,
                    'target_plant_MW_gross': float(econ_u['plant_scale_MW_gross']),
                    'header_case': 'd1_header',
                    'header_length_m': 60.0, 'header_U_W_mK': 0.40, 'header_inventory_m3': 3.0,
                    'n_loops_salt': n_s, 'n_loops_oil': n_o,
                    'plant_gross_MW_salt': n_s * s_gross_1, 'plant_gross_MW_oil': n_o * o_gross_1,
                    'plant_rated_MWe_salt': n_s * s_re_1, 'plant_rated_MWe_oil': n_o * o_re_1,
                    'fixed_BOP_M_CNY': fixed_bop_m_cny,
                    'fixed_BOP_M_CNY_per_MW_gross': fixed_bop_m_cny / (n_s * s_gross_1),
                    'c_P_CNY_kWth': c_p_lit, 'metric': metric,
                    'oil_opt_hours': oil_best_h, 'oil_best_LCOE_CNY_MWh': oil_best_lcoe,
                    **res,
                })

    out = pd.concat([df_comb, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(OUT / 't3_100mw_plant_scale.csv', index=False)
    print(f'Saved {OUT / "t3_100mw_plant_scale.csv"} ({len(out)} rows)', flush=True)
    return out


# ----------------------------------------------------------------------------- CLI
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--stage',
        default='all',
        choices=['caches', 'oil_seeds', 't2', 't3_part1', 't3_part2', 't3_sm', 'all'],
    )
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--c-p-lit', type=float, default=DEFAULT_CP_LIT)
    a = p.parse_args()
    workers = min(3, max(1, int(a.workers)))

    if a.stage in ('caches', 'all'):
        ensure_caches(workers)
    if a.stage in ('oil_seeds', 'all'):
        ensure_oil_seeds(workers)

    if a.stage in ('t2', 'all'):
        run_t2_extrapolation_standby(workers)
        df_win, df_scan, _, df_oil_d1, df_oil_inh = run_t2_table3_and_allowance(workers, a.c_p_lit)
        df_cold = run_t2_cold_tank_follows_tmin(workers, a.c_p_lit)
        compute_t2_salt_price_allowance(df_win, df_cold, df_oil_d1, df_oil_inh, a.c_p_lit)

    if a.stage in ('t3_part1', 't3_part2', 't3_sm', 'all'):
        # Load 540 C salt scan from t2 step if already written, else run t2_table3 first
        t2_csv = OUT / 't2_table3_windows_and_hitecxl.csv'
        if not t2_csv.exists():
            run_t2_table3_and_allowance(workers, a.c_p_lit)
        df_t2 = pd.read_csv(t2_csv)
        salt_scan_540 = df_t2[df_t2['row_type'] == 'parity_scan_540'].copy()

        if a.stage == 't3_sm':
            run_t3_solar_multiple(workers, salt_scan_540, a.c_p_lit)
        if a.stage in ('t3_part1', 'all'):
            run_t3_indirect_tes_temperatures(workers, salt_scan_540, a.c_p_lit)
            run_t3_solar_multiple(workers, salt_scan_540, a.c_p_lit)
            run_t3_dispatch_peak_first(workers, salt_scan_540, a.c_p_lit)

        if a.stage in ('t3_part2', 'all'):
            run_t3_pumping_and_parasitics(workers, a.c_p_lit)
            run_t3_powerblock_efficiency(workers, salt_scan_540, a.c_p_lit)
            run_t3_tank_loss_scaling(workers, salt_scan_540, a.c_p_lit)
            run_t3_100mw_gross_plant_scale(workers, salt_scan_540, a.c_p_lit)


if __name__ == '__main__':
    main()
