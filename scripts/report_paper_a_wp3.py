"""Summarise WP3: five-level vs 1 h storage grid, and the refined parity roots.

Reads the coarse A-layer outputs (results/paper_a_revision/cost-sensitivity/) and
the WP3 1 h outputs (results/paper_a_revision/cost-sensitivity-1h/) and writes a
side-by-side comparison plus a findings file. Pure post-processing: it runs no
model and writes nothing the model uses.

Usage (repository root):
    python -m scripts.report_paper_a_wp3
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/paper_a_revision'
COARSE = OUT / 'cost-sensitivity'
ONE_H = OUT / 'cost-sensitivity-1h'
DEST = OUT / 'wp3'

COARSE_THRESHOLDS = {  # from cost-sensitivity/baseline-reproduction.json
    'net': 198.4284465601171,
    'export': 235.69100684753937,
}


def compare():
    coarse = pd.read_csv(COARSE / 'cost-sensitivity-49.csv')
    one_h = pd.read_csv(ONE_H / 'cost-sensitivity-1h-49.csv')
    rows = []
    for metric, col, status_col in [('net', 'net_root_C', 'net_status'),
                                    ('export', 'export_root_C', 'export_status')]:
        a = coarse[['mult_s', 'mult_o', col, status_col]].rename(
            columns={col: 'coarse_root_C', status_col: 'coarse_status'})
        a['metric'] = metric
        b = one_h[one_h.metric == metric][['mult_s', 'mult_o', 'grid_root_C', 'refined_root_C',
                                           'refined_gap_CNY_MWh', 'refined_status', 'grid_status',
                                           'oil_best_hours', 'salt_best_hours']]
        rows.append(a.merge(b, on=['mult_s', 'mult_o'], how='outer'))
    allm = pd.concat(rows)
    allm['delta_C'] = allm.refined_root_C - allm.coarse_root_C
    allm = allm.sort_values(['metric', 'mult_s', 'mult_o'])
    allm.to_csv(DEST / 'five-level-vs-1h-comparison.csv', index=False)
    return allm


def findings(allm):
    baseline = allm[(allm.mult_s == 1.0) & (allm.mult_o == 1.0)]
    sub = allm.dropna(subset=['coarse_root_C', 'refined_root_C'])
    one = json.loads((ONE_H / 'optima-and-parity-1h.json').read_text(encoding='utf-8'))
    grid = pd.read_csv(ONE_H / 'cost-sensitivity-1h-49.csv')

    base = {}
    for metric in ['net', 'export']:
        b = one['baseline'][metric]
        row = baseline[baseline.metric == metric].iloc[0]
        base[metric] = {
            'five_level_refined_root_C': COARSE_THRESHOLDS[metric],
            'five_level_interpolated_root_C': (None if pd.isna(row.coarse_root_C) else float(row.coarse_root_C)),
            'one_hour_true_root_C': float(row.refined_root_C),
            'delta_vs_five_level_refined_C': float(row.refined_root_C - COARSE_THRESHOLDS[metric]),
            'oil_best_hours_1h': int(b['oil_best_hours']),
            'oil_best_LCOE_1h': float(b['oil_best_LCOE']),
            'oil_near_hours_1h': b['oil_near_hours'],
            'salt_best_overall': b['salt_best'],
            'salt_best_hours_set_over_tau': b['salt_best_hours_set'],
        }
    return {
        'fingerprint': one['fingerprint'],
        'segments': 16, 'elevation_m': 2801,
        'reported_matrix_unchanged': True,
        'coarse_H_grid': one['compare_to_coarse']['coarse_H_grid'],
        'one_hour_H_grid': one['H_grid'],
        'root_method': 'brentq_annual_live',
        'root_temperature_tolerance_C': one['root_temperature_tolerance_C'],
        'baseline_155_295': base,
        'combos': {
            'total_rows': int(len(allm)),
            'roots_in_both': int(len(sub)),
            'one_hour_roots_found': int((grid.refined_status == 'ROOT_FOUND').sum()),
            'one_hour_no_root': int((grid.refined_status == 'NOT_REFINED').sum()),
            'grid_status_counts': grid.grid_status.value_counts().to_dict(),
            'max_abs_root_gap_CNY_MWh': float(grid.refined_gap_CNY_MWh.abs().max()),
            'median_abs_delta_C': float(sub.delta_C.abs().median()),
            'max_abs_delta_C': float(sub.delta_C.abs().max()),
            'n_abs_delta_gt_1C': int((sub.delta_C.abs() > 1).sum()),
            'n_abs_delta_gt_2C': int((sub.delta_C.abs() > 2).sum()),
            'salt_optimal_hours_1h': sorted(int(x) for x in grid.salt_best_hours.dropna().unique()),
            'oil_optimal_hours_1h': sorted(int(x) for x in grid.oil_best_hours.dropna().unique()),
        },
        'note': ('The 16-segment reported matrix is unchanged; WP3 only densifies the storage-hour '
                 'candidate set and replaces interpolated crossing points with annual-model roots. '
                 'The five-level threshold 198.428 C stays valid only as a five-level-grid value.'),
    }


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    allm = compare()
    payload = findings(allm)
    (DEST / 'wp3-findings.json').write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
