"""Annual 4/8/16-segment convergence for the Paper A dump-return path.

Freezes the 4-segment design-point PB rating. Interpolated 8/16 roots are not
the spatial-convergence screen; WP2 adds bracketed annual roots on the same
five-level storage grid. The reported 103-case matrix stays 16-segment with
resized rating until this selection file says otherwise.
"""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from msptc.io import load_config
from msptc.weather import load_tmy3
from msptc.paper_a_revision import ControlledField, annual
from scripts.paper_a_grids import COARSE_STORAGE_HOURS
from scripts.run_paper_a_revision import field_series, fingerprint, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/paper_a_revision/segment-convergence'
WEATHER = ROOT / 'data/CHN_QH_GEERMU_TMY3.csv'
SEGMENTS = (4, 8, 16)
HOURS = tuple(COARSE_STORAGE_HOURS)
SALT_TAU = (160.0, 200.0, 220.0, 238.0)
PARENT_NAME = 'selection-parent-a5315b94.json'
SCREEN_NET_PERCENT = 0.2
SCREEN_THRESHOLD_C = 0.5
ROOT_XTOL_C = 0.01


def py(value):
    if value is None:
        return None
    if pd.isna(value):
        return None
    if hasattr(value, 'item'):
        return value.item()
    return value


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preserve_parent_selection():
    src = OUT / 'selection.json'
    dest = OUT / PARENT_NAME
    if dest.exists():
        return json.loads(dest.read_text(encoding='utf-8')), file_sha256(dest)
    if not src.exists():
        return None, None
    data = json.loads(src.read_text(encoding='utf-8'))
    if not str(data.get('fingerprint', '')).startswith('a5315b94'):
        return None, None
    shutil.copy2(src, dest)
    return data, file_sha256(dest)


def case_key(fp, n, fluid, hot, tau, hours):
    payload = {
        'fp': fp, 'n': int(n), 'fluid': fluid, 'hot': float(hot),
        'tau': round(float(tau), 5), 'hours': float(hours), 'frozen_pb': True,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:14]


def load_or_run_annual(cfg, caches, ratings, site, fp, n, fluid, hot, tau, hours):
    key = case_key(fp, n, fluid, hot, tau, hours)
    target = OUT / f'{key}.json'
    if target.exists():
        old = json.loads(target.read_text(encoding='utf-8'))
        if old.get('fingerprint') == fp and old.get('frozen_pb_rating') is True:
            return old
    field, weather = caches[(fluid, n)]
    result, _ = annual(cfg, field, weather, site, hours, 'steady', tau, 12, False, False, ratings[fluid])
    row = {
        'fingerprint': fp, 'segments': n, 'fluid': fluid, 'hot': hot, 'minimum': float(tau),
        'hours': hours, 'frozen_pb_rating': True, 'rated_thermal_MW': ratings[fluid] / 1e6,
        **result,
    }
    write_json(target, row)
    return row


def ensure_fields(cfg, records, site, fp, fluids, ratings, caches, segments):
    cutoff_hours = []
    for fluid, hot, _ in fluids:
        if fluid not in ratings:
            ref = ControlledField(cfg, fluid, hot, 2801, segments=4)
            ratings[fluid] = ref.point(900, 0, 25, 3).Q_W / 2.5
        ops = {}
        qs = {}
        for n in segments:
            if (fluid, n) in caches:
                field, weather = caches[(fluid, n)]
            else:
                field = ControlledField(cfg, fluid, hot, 2801, segments=n)
                cache = OUT / f'field-{fluid}-{n}seg-{fp[:12]}.npz'
                weather = field_series(field, records, site, cache)
                caches[(fluid, n)] = (field, weather)
            ops[n] = np.array([p.operating for *_, p in weather])
            qs[n] = np.array([p.Q_W for *_, p in weather])
        if 4 in segments and 8 in segments and 16 in segments:
            energy16 = qs[16].sum()
            cutoff_hours.append({
                'fluid': fluid, 'fingerprint': fp,
                'hours_4_off_16_on': int(((~ops[4]) & ops[16]).sum()),
                'hours_4_on_16_off': int((ops[4] & (~ops[16])).sum()),
                'hours_8_off_16_on': int(((~ops[8]) & ops[16]).sum()),
                'hours_8_on_16_off': int((ops[8] & (~ops[16])).sum()),
                'Q4_minus_Q16_MWh': float((qs[4] - qs[16]).sum() * 3600 / 3.6e9),
                'Q8_minus_Q16_MWh': float((qs[8] - qs[16]).sum() * 3600 / 3.6e9),
                'Q16_MWh': float(energy16 * 3600 / 3.6e9),
                'rel_Q4_vs_Q16_percent': None if energy16 == 0 else 100 * (qs[4].sum() / energy16 - 1),
                'rel_Q8_vs_Q16_percent': None if energy16 == 0 else 100 * (qs[8].sum() / energy16 - 1),
            })
            rows = []
            weather = caches[(fluid, 16)][1]
            for i, ((dt, dni, amb, wind, _), op4, op8, op16, q4, q8, q16) in enumerate(
                    zip(weather, ops[4], ops[8], ops[16], qs[4], qs[8], qs[16])):
                mismatch = (bool(op4) != bool(op16)) or (bool(op8) != bool(op16))
                rel = None if q16 == 0 else abs(q4 / q16 - 1)
                if mismatch or (rel is not None and rel > 0.01):
                    rows.append({'fluid': fluid, 'hour': i, 'dt_utc': dt.isoformat(), 'dni': dni,
                                 'ambient_C': amb, 'wind': wind, 'op4': bool(op4), 'op8': bool(op8),
                                 'op16': bool(op16), 'Q4_W': q4, 'Q8_W': q8, 'Q16_W': q16})
            pd.DataFrame(rows).to_csv(OUT / f'cutoff-hours-{fluid}.csv', index=False)
            print(f'field {fluid}: 4vs16 Q {cutoff_hours[-1]["rel_Q4_vs_Q16_percent"]:.4f}%', flush=True)
    return cutoff_hours


def interpolated_threshold(annual_df, n):
    oil = annual_df[(annual_df.segments == n) & (annual_df.fluid == 'therminol_vp1')]
    oil_best = oil.loc[oil.LCOE_net_CNY_MWh.idxmin()]
    salt = annual_df[(annual_df.segments == n) & (annual_df.fluid == 'solar_salt')]
    frontier = salt.loc[salt.groupby('minimum').LCOE_net_CNY_MWh.idxmin()].sort_values('minimum')
    gaps = frontier.LCOE_net_CNY_MWh.values - oil_best.LCOE_net_CNY_MWh
    x = frontier.minimum.values
    crossing = None
    bracket = None
    for i in range(len(gaps) - 1):
        if abs(gaps[i]) < 1e-12:
            crossing = float(x[i])
            bracket = [float(x[i]), float(x[i])]
            break
        if gaps[i] * gaps[i + 1] < 0:
            crossing = float(x[i] + (x[i + 1] - x[i]) * (-gaps[i]) / (gaps[i + 1] - gaps[i]))
            bracket = [float(x[i]), float(x[i + 1])]
            break
    return {
        'segments': n, 'oil_best_hours': float(oil_best.hours),
        'oil_best_LCOE': float(oil_best.LCOE_net_CNY_MWh), 'oil_net_MWh': float(oil_best.net_MWh),
        'salt_238_best_hours': float(frontier.loc[frontier.minimum == 238, 'hours'].iloc[0]),
        'salt_238_best_LCOE': float(frontier.loc[frontier.minimum == 238, 'LCOE_net_CNY_MWh'].iloc[0]),
        'salt_238_net_MWh': float(frontier.loc[frontier.minimum == 238, 'net_MWh'].iloc[0]),
        'interpolated_threshold_C': crossing,
        'salt_minima_C': frontier.minimum.tolist(),
        'salt_best_hours': frontier.hours.tolist(),
        'salt_best_LCOE': frontier.LCOE_net_CNY_MWh.tolist(),
        'bracket_C': bracket,
    }


def refine_root(cfg, caches, ratings, site, fp, annual_df, n):
    oil = annual_df[(annual_df.segments == n) & (annual_df.fluid == 'therminol_vp1')]
    oil_best = oil.loc[oil.LCOE_net_CNY_MWh.idxmin()]
    oil_lcoe = float(oil_best.LCOE_net_CNY_MWh)
    salt = annual_df[(annual_df.segments == n) & (annual_df.fluid == 'solar_salt')]
    frontier = salt.loc[salt.groupby('minimum').LCOE_net_CNY_MWh.idxmin()].sort_values('minimum')
    gaps = frontier.LCOE_net_CNY_MWh.values - oil_lcoe
    lo = hi = None
    for i in range(len(gaps) - 1):
        if gaps[i] * gaps[i + 1] < 0:
            lo, hi = float(frontier.minimum.values[i]), float(frontier.minimum.values[i + 1])
            break
    if lo is None:
        payload = {
            'segments': n, 'status': 'NO_SIGN_CHANGE', 'threshold_C': None,
            'oil_best_hours': float(oil_best.hours), 'oil_best_LCOE': oil_lcoe,
            'H_grid': list(HOURS), 'evaluations': [],
        }
        write_json(OUT / f'root-{n}seg.json', payload)
        return payload
    log = []
    log_path = OUT / f'root-{n}seg-evaluations.csv'

    def gap(T):
        records = []
        for hours in HOURS:
            row = load_or_run_annual(cfg, caches, ratings, site, fp, n, 'solar_salt', 540, T, hours)
            records.append(row)
        cost, hours = min((r['LCOE_net_CNY_MWh'], r['hours']) for r in records)
        entry = {
            'minimum_C': float(T), 'best_hours': hours, 'best_LCOE': cost,
            'gap_CNY_MWh': cost - oil_lcoe,
        }
        for r in records:
            entry[f"LCOE_{r['hours']:g}h"] = r['LCOE_net_CNY_MWh']
            entry[f"net_{r['hours']:g}h"] = r['net_MWh']
        log.append(entry)
        pd.DataFrame(log).to_csv(log_path, index=False)
        print(f'root n={n} T={T:.5f}; gap={cost - oil_lcoe:.6f}; hours={hours}', flush=True)
        return cost - oil_lcoe

    T = brentq(gap, lo, hi, xtol=ROOT_XTOL_C)
    last = log[-1]
    payload = {
        'segments': n, 'status': 'ROOT_FOUND', 'root_method': 'brentq_annual',
        'threshold_C': float(T), 'guard_K': 12, 'maintenance_threshold_C': float(T) + 12,
        'root_temperature_tolerance_C': ROOT_XTOL_C,
        'last_gap_CNY_MWh': last['gap_CNY_MWh'],
        'oil_best_hours': float(oil_best.hours), 'oil_best_LCOE': oil_lcoe,
        'oil_near_hours': sorted(oil[oil.LCOE_net_CNY_MWh <= 1.001 * oil_lcoe].hours.tolist()),
        'salt_best_hours_at_root': last['best_hours'],
        'salt_best_LCOE_at_root': last['best_LCOE'],
        'bracket_C': [lo, hi], 'H_grid': list(HOURS),
        'evaluations': len(log), 'frozen_pb_rating': True,
        'fingerprint': fp, 'not_material_validation': True,
    }
    write_json(OUT / f'root-{n}seg.json', payload)
    print(f'REFINED n={n} T={T:.5f} gap={last["gap_CNY_MWh"]:.6f}', flush=True)
    return payload


def pick(annual_df, n, fluid, minimum):
    r = annual_df[(annual_df.segments == n) & (annual_df.fluid == fluid) & (annual_df.minimum == minimum)]
    return r.loc[r.LCOE_net_CNY_MWh.idxmin()]


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'wp2-status.json', {'status': 'RUNNING'})
    try:
        _run()
    except Exception as exc:
        write_json(OUT / 'wp2-status.json', {'status': 'FAILED', 'error': repr(exc)})
        raise


def _run():
    parent, parent_sha = preserve_parent_selection()
    cfg = load_config(str(ROOT / 'config/default.json'))
    fp = fingerprint(WEATHER)
    tmy = load_tmy3(str(WEATHER))
    site = {**cfg['site'], **tmy.site}
    records = [(r.dt_utc, r.dni, r.t_amb_C, r.wind) for r in tmy.records]
    fluids = [
        ('solar_salt', 540, 238.0),
        ('therminol_vp1', 390, 12.0),
    ]
    ratings = {}
    caches = {}
    cutoff_hours = ensure_fields(cfg, records, site, fp, fluids, ratings, caches, SEGMENTS)

    jobs = []
    for n in SEGMENTS:
        for fluid, hot, minimum in fluids:
            mins = SALT_TAU if fluid == 'solar_salt' else (minimum,)
            for tau in mins:
                for hours in HOURS:
                    jobs.append((n, fluid, hot, tau, hours))
    annual_rows = []
    for i, (n, fluid, hot, tau, hours) in enumerate(jobs):
        row = load_or_run_annual(cfg, caches, ratings, site, fp, n, fluid, hot, tau, hours)
        annual_rows.append(row)
        print(f'DONE {i + 1}/{len(jobs)} n={n} {fluid} T={tau:g} H={hours} '
              f'LCOE={row["LCOE_net_CNY_MWh"]:.3f}', flush=True)

    annual_df = pd.DataFrame(annual_rows)
    annual_df.to_csv(OUT / 'annual-segment-convergence.csv', index=False)
    if cutoff_hours:
        pd.DataFrame(cutoff_hours).to_csv(OUT / 'cutoff-hours.csv', index=False)

    threshold_rows = [interpolated_threshold(annual_df, n) for n in SEGMENTS]
    thr = pd.DataFrame(threshold_rows)
    thr.to_csv(OUT / 'threshold-by-segments.csv', index=False)

    refined = {n: refine_root(cfg, caches, ratings, site, fp, annual_df, n) for n in (8, 16)}
    extra_segments = []
    t8 = refined[8].get('threshold_C')
    t16 = refined[16].get('threshold_C')
    dT = None if t8 is None or t16 is None else abs(t8 - t16)
    if dT is None or dT > SCREEN_THRESHOLD_C:
        print(f'8/16 refined |dT|={dT}; running 32-segment frozen-PB root', flush=True)
        extra_segments = [32]
        ensure_fields(cfg, records, site, fp, fluids, ratings, caches, extra_segments)
        extra_jobs = []
        for fluid, hot, minimum in fluids:
            mins = SALT_TAU if fluid == 'solar_salt' else (minimum,)
            for tau in mins:
                for hours in HOURS:
                    extra_jobs.append((32, fluid, hot, tau, hours))
        extra_rows = []
        for i, (n, fluid, hot, tau, hours) in enumerate(extra_jobs):
            row = load_or_run_annual(cfg, caches, ratings, site, fp, n, fluid, hot, tau, hours)
            extra_rows.append(row)
            print(f'DONE32 {i + 1}/{len(extra_jobs)} {fluid} T={tau:g} H={hours} '
                  f'LCOE={row["LCOE_net_CNY_MWh"]:.3f}', flush=True)
        annual_df = pd.concat([annual_df, pd.DataFrame(extra_rows)], ignore_index=True)
        annual_df.to_csv(OUT / 'annual-segment-convergence.csv', index=False)
        threshold_rows.append(interpolated_threshold(annual_df, 32))
        pd.DataFrame(threshold_rows).to_csv(OUT / 'threshold-by-segments.csv', index=False)
        refined[32] = refine_root(cfg, caches, ratings, site, fp, annual_df, 32)

    oil8, oil16 = pick(annual_df, 8, 'therminol_vp1', 12.0), pick(annual_df, 16, 'therminol_vp1', 12.0)
    salt8, salt16 = pick(annual_df, 8, 'solar_salt', 238.0), pick(annual_df, 16, 'solar_salt', 238.0)
    net_oil = 100 * (oil8.net_MWh / oil16.net_MWh - 1)
    net_salt = 100 * (salt8.net_MWh / salt16.net_MWh - 1)
    t8i = thr.loc[thr.segments == 8, 'interpolated_threshold_C'].iloc[0]
    t16i = thr.loc[thr.segments == 16, 'interpolated_threshold_C'].iloc[0]
    dTi = None if pd.isna(t8i) or pd.isna(t16i) else abs(float(t8i) - float(t16i))
    passed_net = abs(net_oil) <= SCREEN_NET_PERCENT and abs(net_salt) <= SCREEN_NET_PERCENT
    passed_root = dT is not None and dT <= SCREEN_THRESHOLD_C
    passed = bool(passed_net and passed_root)
    oil4 = pick(annual_df, 4, 'therminol_vp1', 12.0)
    salt4 = pick(annual_df, 4, 'solar_salt', 238.0)
    t4i = thr.loc[thr.segments == 4, 'interpolated_threshold_C'].iloc[0]
    dT4i = None if pd.isna(t4i) or pd.isna(t16i) else abs(float(t4i) - float(t16i))
    net4_oil = 100 * (oil4.net_MWh / oil16.net_MWh - 1)
    net4_salt = 100 * (salt4.net_MWh / salt16.net_MWh - 1)
    hours_8_16_stable = bool((oil8.hours == oil16.hours) and (salt8.hours == salt16.hours) and
                             refined[8].get('salt_best_hours_at_root') == refined[16].get('salt_best_hours_at_root'))
    dT16_32 = None
    if 32 in refined and refined[32].get('threshold_C') is not None and t16 is not None:
        dT16_32 = abs(refined[32]['threshold_C'] - t16)

    if passed:
        recommended = 16
        note = ('Frozen 4-segment PB rating; 8/16 refined roots pass the 0.5 C screen on the '
                'five-level H grid. Reported 103-case matrix remains 16-segment with resized rating.')
    elif dT16_32 is not None and dT16_32 <= SCREEN_THRESHOLD_C:
        recommended = 16
        note = ('8/16 refined roots miss the 0.5 C screen, but 16/32 pass it. Keep the reported '
                '16-segment resized matrix; do not treat 8 segments as closed. Threshold not loosened.')
    else:
        recommended = 16
        note = ('8/16 refined roots do not pass the 0.5 C screen. Reported matrix stays 16-segment '
                'resized rating. Do not relax the 0.5 C target.')

    selection = {
        'fingerprint': fp,
        'parent_baseline_fingerprint': None if parent is None else parent.get('fingerprint'),
        'parent_selection_file': None if parent is None else PARENT_NAME,
        'parent_selection_sha256': parent_sha,
        'parent_note': ('Historical interpolated 4/8/16 screen at the pre-recycle fingerprint, '
                        'frozen 4-segment PB rating. Not the current 16-segment resized 103-case matrix.'),
        'frozen_pb_rating': True,
        'H_grid': list(HOURS),
        'root_method_screen': 'brentq_annual',
        'net_8_vs_16_oil_percent': py(net_oil),
        'net_8_vs_16_salt_percent': py(net_salt),
        'interpolated_threshold_4_C': py(t4i),
        'interpolated_threshold_8_C': py(t8i),
        'interpolated_threshold_16_C': py(t16i),
        'interpolated_threshold_abs_diff_8_16_C': py(dTi),
        'interpolated_threshold_abs_diff_4_16_C': py(dT4i),
        'threshold_8_C': py(t8),
        'threshold_16_C': py(t16),
        'threshold_32_C': None if 32 not in refined else py(refined[32].get('threshold_C')),
        'threshold_abs_diff_8_16_C': py(dT),
        'threshold_abs_diff_16_32_C': py(dT16_32),
        'screen_net_percent': SCREEN_NET_PERCENT,
        'screen_threshold_C': SCREEN_THRESHOLD_C,
        'screen_passed_net_8_vs_16': bool(passed_net),
        'screen_passed_root_8_vs_16': bool(passed_root),
        'screen_passed_8_vs_16': passed,
        'net_4_vs_16_oil_percent': py(net4_oil),
        'net_4_vs_16_salt_percent': py(net4_salt),
        'oil_best_hours_8': float(oil8.hours),
        'oil_best_hours_16': float(oil16.hours),
        'salt_238_best_hours_8': float(salt8.hours),
        'salt_238_best_hours_16': float(salt16.hours),
        'salt_root_hours_8': refined[8].get('salt_best_hours_at_root'),
        'salt_root_hours_16': refined[16].get('salt_best_hours_at_root'),
        'best_hours_stable': hours_8_16_stable,
        'root_last_gap_8_CNY_MWh': refined[8].get('last_gap_CNY_MWh'),
        'root_last_gap_16_CNY_MWh': refined[16].get('last_gap_CNY_MWh'),
        'recommended_segments': recommended,
        'reported_matrix_segments': 16,
        'reported_matrix_resizes_rating': True,
        'note': note,
    }
    write_json(OUT / 'selection.json', selection)
    write_json(OUT / 'wp2-status.json', {
        'status': 'COMPLETED',
        'fingerprint': fp,
        'screen_passed_8_vs_16': passed,
        'threshold_abs_diff_8_16_C': py(dT),
        'threshold_abs_diff_16_32_C': py(dT16_32),
        'recommended_segments': recommended,
    })
    print(json.dumps(selection, indent=2), flush=True)


if __name__ == '__main__':
    run()
