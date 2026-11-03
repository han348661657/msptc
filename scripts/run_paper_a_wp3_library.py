"""WP3 physical library: salt (tau, H) and oil (H) annual results on the 1 h grid.

Runs the unchanged annual model over a dense storage-hour and salt-freeze-temperature
grid so the A-layer repricing and the parity roots can share one physical library.
It does not modify msptc/, config/default.json, run_paper_a_revision.py or
run_system_annual.py, so the reported model fingerprint must stay unchanged.

Parallel over (fluid, tau) cells with multiprocessing; each cell writes its own
JSON so an interrupted run resumes. Nothing here writes the reported 103-case
matrix or any prior acceptance artefact.

Usage (repository root):
    python -m scripts.run_paper_a_wp3_library --check
    python -m scripts.run_paper_a_wp3_library --workers 64
    python -m scripts.run_paper_a_wp3_library --taus 238 --hours 0,3,6 --workers 8
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
from multiprocessing import Pool

import pandas as pd

from msptc.io import load_config
from msptc.weather import load_tmy3
from msptc.paper_a_revision import ControlledField, annual
from scripts.run_paper_a_revision import field_series, fingerprint, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/paper_a_revision/wp3'
SEG = ROOT / 'results/paper_a_revision/segment-convergence'
WEATHER = ROOT / 'data/CHN_QH_GEERMU_TMY3.csv'
SEGMENTS = 16
ELEVATION = 2801.0
GUARD_K = 12.0
SALT_HOT_C = 540.0
OIL_HOT_C = 390.0
OIL_MINIMUM_C = 12.0

# The eight temperature nodes already used by the reported matrix.
NODE_TAUS = [90.0, 110.0, 126.0, 136.3, 160.0, 200.0, 220.0, 238.0]
# A 1 C sweep spanning every 1 h root seen on the coarse grid (91.5 .. 235.7 C).
FINE_TAUS = [round(90.0 + i, 1) for i in range(151)]
DEFAULT_TAUS = sorted(set(NODE_TAUS) | set(FINE_TAUS))

KEEP = ['net_MWh', 'export_MWh', 'import_MWh', 'purchase_CNY', 'revenue_CNY',
        'storage_kWhth', 'rated_thermal_MW', 'rated_electric_MW',
        'CAPEX_CNY', 'annual_cost_CNY', 'LCOE_net_CNY_MWh', 'LCOE_export_CNY_MWh',
        'receiver_heat_MWh', 'tank_heat_MWh', 'startup_MWh', 'dumped_MWh',
        'hx_unstored_MWh', 'charge_MWh', 'discharge_MWh', 'generated_MWh',
        'max_tes_residual_J', 'max_field_energy_residual_J',
        'inventory_gap_MWhth', 'system_inventory_gap_MWhth']

_G = {}


def _build(fluid, hot):
    """Build one fluid's field, cached hourly weather and equipment rating."""
    cfg = load_config(str(ROOT / 'config/default.json'))
    tmy = load_tmy3(str(WEATHER))
    site = {**cfg['site'], **tmy.site}
    records = [(r.dt_utc, r.dni, r.t_amb_C, r.wind) for r in tmy.records]
    field = ControlledField(cfg, fluid, hot, ELEVATION, segments=SEGMENTS)
    cache = SEG / f'field-{fluid}-{SEGMENTS}seg-{fingerprint(WEATHER)[:12]}.npz'
    weather = field_series(field, records, site, cache)
    rating = field.point(900, 0, 25, 3).Q_W / 2.5
    return cfg, field, weather, site, rating


def _init(hours):
    """Worker initialiser: both fluids live in every worker."""
    _G['hours'] = hours
    _G['fp'] = fingerprint(WEATHER)
    for fluid, hot in [('solar_salt', SALT_HOT_C), ('therminol_vp1', OIL_HOT_C)]:
        _G[fluid] = _build(fluid, hot)


def _cell_path(fluid, tau, hours, fp):
    key = hashlib.sha256(
        json.dumps({'fluid': fluid, 'tau': tau, 'hours': hours, 'fp': fp,
                    'segments': SEGMENTS, 'elevation': ELEVATION, 'guard': GUARD_K,
                    'strategy': 'steady', 'recycle': False},
                   sort_keys=True).encode()).hexdigest()[:16]
    return OUT / 'cells' / f'{key}.json'


def _run_cell(task):
    fluid, tau = task
    cfg, field, weather, site, rating = _G[fluid]
    fp, hours_list = _G['fp'], _G['hours']
    rows = []
    for hours in hours_list:
        r, _ = annual(cfg, field, weather, site, hours, 'steady', tau, GUARD_K,
                      False, False, rating)
        row = {'fingerprint': fp, 'fluid': fluid, 'segments': SEGMENTS,
               'tau_C': float(tau), 'hours': int(hours), 'minimum_C': float(r['minimum_C']),
               'guard_C': float(r['guard_C']), 'hot_C': float(r['hot_C']),
               'elevation_m': float(r['elevation_m']),
               'store_hot_C': float(r['store_hot_C']), 'store_cold_C': float(r['store_cold_C']),
               'strategy': 'steady', 'recycle_charge_return': False}
        row.update({k: float(r[k]) for k in KEEP})
        target = _cell_path(fluid, tau, hours, fp)
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, row)
        rows.append(row)
    lcoes = ' '.join(f"H{int(h)}={r['LCOE_net_CNY_MWh']:.3f}"
                     for h, r in zip(hours_list, rows))
    print(f'[{os.getpid()}] {fluid} tau={tau} {lcoes}', flush=True)
    return rows


def _tasks(fluids, taus, hours):
    out = []
    if 'solar_salt' in fluids:
        out += [('solar_salt', t) for t in taus]
    if 'therminol_vp1' in fluids:
        out += [('therminol_vp1', OIL_MINIMUM_C)]
    return out


def _assemble(fp, taus, hours):
    files = sorted((OUT / 'cells').glob('*.json'))
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in files]
    df = pd.DataFrame(rows)
    df = df[df.fingerprint == fp]
    df = df[df.hours.isin(hours)]
    df = df.drop_duplicates(['fluid', 'tau_C', 'hours']).sort_values(['fluid', 'tau_C', 'hours'])
    OUT.mkdir(parents=True, exist_ok=True)
    csv = OUT / 'wp3-physical-library.csv'
    df.to_csv(csv, index=False)
    salt = df[df.fluid == 'solar_salt']
    oil = df[df.fluid == 'therminol_vp1']
    summary = {
        'fingerprint': fp, 'segments': SEGMENTS, 'elevation_m': ELEVATION,
        'guard_K': GUARD_K, 'hours': list(hours), 'taus_C': list(taus),
        'cells': int(len(df)), 'csv': str(csv.relative_to(ROOT)),
        'salt_taus_present': sorted(salt.tau_C.unique().tolist()),
        'oil_rows': int(len(oil)),
        'max_field_residual_J': float(df.max_field_energy_residual_J.max()) if len(df) else None,
        'max_tes_residual_J': float(df.max_tes_residual_J.max()) if len(df) else None,
        'max_abs_system_inventory_gap_MWhth': float(df.system_inventory_gap_MWhth.abs().max()) if len(df) else None,
        'note': 'Steady freeze protection, 2801 m, dump-return path, 16 axial segments; physical library only, no cost repricing.',
    }
    write_json(OUT / 'wp3-library-summary.json', summary)
    return df, summary


def check():
    """Validate the deployed model against the reported 16-segment matrix."""
    fp = fingerprint(WEATHER)
    report = {'fingerprint': fp, 'expected_fingerprint':
              'd994a0dfa59e077a8a18094f9459536097cddddf38dbdb09a661129382ce41f5'}
    report['fingerprint_ok'] = bool(fp == report['expected_fingerprint'])
    _init([6, 3])
    salt = _run_cell(('solar_salt', 238.0))
    oil = _run_cell(('therminol_vp1', OIL_MINIMUM_C))
    salt6 = next(r for r in salt if r['hours'] == 6)
    oil3 = next(r for r in oil if r['hours'] == 3)
    report['salt_238_H6_LCOE'] = float(salt6['LCOE_net_CNY_MWh'])
    report['salt_238_H6_reported'] = 905.5417124129464
    report['oil_12_H3_LCOE'] = float(oil3['LCOE_net_CNY_MWh'])
    report['oil_12_H3_reported'] = 845.9761529129427
    report['salt_238_H6_ok'] = bool(abs(salt6['LCOE_net_CNY_MWh'] - 905.5417124129464) < 1e-6)
    report['oil_12_H3_ok'] = bool(abs(oil3['LCOE_net_CNY_MWh'] - 845.9761529129427) < 1e-6)
    # Clean up the probe cells so they do not pollute the assembled library.
    for r in salt + oil:
        p = _cell_path(r['fluid'], r['tau_C'], r['hours'], fp)
        if p.exists():
            p.unlink()
    write_json(OUT / 'wp3-fingerprint-check.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if not (report['fingerprint_ok'] and report['salt_238_H6_ok'] and report['oil_12_H3_ok']):
        raise SystemExit('WP3 deployment check failed')


def run(workers, taus, hours, fluids):
    fp = fingerprint(WEATHER)
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = _tasks(fluids, taus, hours)
    (OUT / 'cells').mkdir(parents=True, exist_ok=True)
    start = time.time()
    print(f'workers={workers} cells={len(tasks)} fp={fp[:12]}', flush=True)
    with Pool(processes=workers, initializer=_init, initargs=(list(hours),)) as pool:
        for done, _ in enumerate(pool.imap_unordered(_run_cell, tasks), 1):
            print(f'progress {done}/{len(tasks)} elapsed={time.time()-start:.1f}s', flush=True)
    df, summary = _assemble(fp, taus, hours)
    summary['wall_s'] = time.time() - start
    write_json(OUT / 'wp3-library-summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 8))
    p.add_argument('--taus', default='all', help='all or comma-separated salt tau values')
    p.add_argument('--hours', default='all', help='all or comma-separated storage hours')
    p.add_argument('--fluids', default='both', choices=['both', 'salt', 'oil'])
    p.add_argument('--check', action='store_true', help='fingerprint and matrix cross-check only')
    a = p.parse_args()
    if a.check:
        check()
        return
    taus = DEFAULT_TAUS if a.taus == 'all' else [float(x) for x in a.taus.split(',')]
    hours = list(range(13)) if a.hours == 'all' else [int(x) for x in a.hours.split(',')]
    fluids = ['solar_salt', 'therminol_vp1'] if a.fluids == 'both' else \
        ['solar_salt'] if a.fluids == 'salt' else ['therminol_vp1']
    run(a.workers, taus, hours, fluids)


if __name__ == '__main__':
    main()
