"""A-layer 1 h storage grid: re-optimise H per tau and solve the parity roots.

WP3 (acceptance A01 + A03). Consumes the WP3 physical library
(results/paper_a_revision/wp3/wp3-physical-library.csv) built by
scripts/run_paper_a_wp3_library.py.

* H is re-selected from the whole 0..12 h candidate set at every tau (A01),
  instead of the coarse five-level {0,3,6,9,12} table.
* The parity temperature is a true annual-model root (A03): the coarse grid is
  used only to bracket, then brentq drives the temperature residual to tolerance
  with live annual() calls, and every candidate H at the root is saved together
  with the temperature and cost gaps.

Nothing here edits msptc/, config/default.json or the reported 103-case matrix,
so the model fingerprint is unchanged.

Usage (repository root, or the mirror on henry):
    python -m scripts.run_paper_a_cost_sensitivity_1h --workers 60
    python -m scripts.run_paper_a_cost_sensitivity_1h --max-refine 98 --workers 8
"""
from pathlib import Path
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from msptc.economics import crf
from msptc.io import load_config
from msptc.paper_a_revision import annual
from scripts.paper_a_grids import RANKING_STORAGE_HOURS
from scripts.run_paper_a_cost_sensitivity import MULT
from scripts.run_paper_a_revision import write_json
from scripts.run_paper_a_wp3_library import GUARD_K, SALT_HOT_C, _build

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/paper_a_revision'
DEST = OUT / 'cost-sensitivity-1h'
LIBRARY = OUT / 'wp3/wp3-physical-library.csv'
LIB_SUMMARY = OUT / 'wp3/wp3-library-summary.json'
HOURS = list(RANKING_STORAGE_HOURS)          # 0..12 h ranking grid
AREA = 3462.0
ROOT_TOL_C = 0.01
ROOT_TOL_CNY = 0.01

_G = {}


# ----------------------------------------------------------------------------- cost model
def a_factor(econ):
    return crf(econ['discount_rate'], econ['lifetime_years']) + econ['opex_frac']


def c_tes_of(econ, fluid):
    return econ['storage_cost_per_kWhth'] + (
        econ['oil_salt_hx_cost_per_kWhth'] if fluid == 'therminol_vp1' else 0.0)


def capex_base(econ, rated_electric_MW):
    return econ['field_cost_per_m2'] * AREA + econ['powerblock_cost_per_MW'] * rated_electric_MW


def lcoe_from(annual_cost, purchase_CNY, net_MWh, export_MWh, metric):
    if metric == 'net':
        return annual_cost / net_MWh if net_MWh > 0 else float('inf')
    return (annual_cost + purchase_CNY) / export_MWh if export_MWh > 0 else float('inf')


def price_row(row, econ, a, c_tes, metric):
    capex = capex_base(econ, row['rated_electric_MW']) + c_tes * row['storage_kWhth']
    return lcoe_from(a * capex, row['purchase_CNY'], row['net_MWh'], row['export_MWh'], metric)


def price_group(rows, econ, a, c_tes, metric):
    return {int(row['hours']): price_row(row, econ, a, c_tes, metric) for row in rows}


# ----------------------------------------------------------------------------- live annual model
def _live_worker_init(hours, econ):
    cfg, field, weather, site, rating = _build('solar_salt', SALT_HOT_C)
    _G.update({'cfg': cfg, 'field': field, 'weather': weather, 'site': site,
               'rating': rating, 'hours': hours, 'econ': econ, 'a': a_factor(econ)})


def _live_salt_lcoes(tau, c_s, metric):
    """Best salt LCOE at tau plus the full candidate-H list, from the annual model."""
    g = _G
    cands = []
    for hours in g['hours']:
        r, _ = annual(g['cfg'], g['field'], g['weather'], g['site'], hours, 'steady', tau,
                      GUARD_K, False, False, g['rating'])
        L = lcoe_from(g['a'] * (capex_base(g['econ'], r['rated_electric_MW']) + c_s * r['storage_kWhth']),
                      r['purchase_CNY'], r['net_MWh'], r['export_MWh'], metric)
        cands.append({'hours': int(hours), 'LCOE_CNY_MWh': float(L), 'net_MWh': float(r['net_MWh'])})
    best = min(cands, key=lambda c: c['LCOE_CNY_MWh'])
    return best['LCOE_CNY_MWh'], cands


def _live_task(task):
    metric, ms, mo, c_s0, c_o0, oil_best, brackets = task
    c_s = c_s0 * ms
    roots = []
    for lo, hi in brackets:
        last = {}

        def gap_fn(tau, _last=last):
            best, cands = _live_salt_lcoes(tau, c_s, metric)
            _last['best'] = best
            _last['cands'] = cands
            return best - oil_best

        rec = evaluate_bracket(lo, hi, gap_fn)
        cands = last.get('cands')
        if cands:
            rec['salt_best_hours'] = min(cands, key=lambda c: c['LCOE_CNY_MWh'])['hours']
            rec['candidate_H'] = cands
        roots.append(rec)
    return {'metric': metric, 'mult_s': ms, 'mult_o': mo, 'c_s': c_s, 'c_o': c_o0 * mo, 'roots': roots}


# ----------------------------------------------------------------------------- grid stage
def _load_library():
    df = pd.read_csv(LIBRARY)
    summary = json.loads(LIB_SUMMARY.read_text(encoding='utf-8'))
    assert summary['fingerprint'] == df.fingerprint.iloc[0], 'library fingerprint mismatch'
    salt = df[df.fluid == 'solar_salt'].to_dict('records')
    oil = df[df.fluid == 'therminol_vp1'].to_dict('records')
    return df, salt, oil, summary


def _grid_frontier(salt, econ, a, c_s, metric):
    priced = {}
    for row in salt:
        if int(row['hours']) not in HOURS:
            continue
        priced.setdefault(row['tau_C'], []).append((int(row['hours']), price_row(row, econ, a, c_s, metric)))
    frontier = []
    for tau in sorted(priced):
        cands = sorted(priced[tau], key=lambda t: t[1])
        best_h, best_L = cands[0]
        near = sorted(h for h, L in cands if L <= 1.001 * best_L)
        frontier.append({'tau_C': float(tau), 'best_hours': int(best_h), 'best_LCOE': float(best_L),
                         'near_hours': near})
    return frontier


def _grid_gap(frontier, oil_best):
    x = np.array([f['tau_C'] for f in frontier])
    g = np.array([f['best_LCOE'] - oil_best for f in frontier])
    return x, g


def _grid_roots(x, g):
    """Interpolated crossings plus exact node zeros, including the last node.

    The sign-change branch is unchanged for every interior node; the loop now also
    inspects the final node, whose exact zero was previously dropped (a bracketing
    grid that ends exactly on parity used to be reported as having no root).
    """
    roots = []
    for i in range(len(g)):
        if g[i] == 0:
            roots.append(float(x[i]))
        elif i + 1 < len(g) and g[i] * g[i + 1] < 0:
            roots.append(float(x[i] + (x[i + 1] - x[i]) * (-g[i]) / (g[i + 1] - g[i])))
    return roots


def _status(g, n_roots):
    near = len(g) > 0 and float(np.min(np.abs(g))) <= ROOT_TOL_CNY
    if n_roots == 1:
        return 'GRID_ROOT'
    if n_roots > 1:
        return 'MULTIPLE_GRID_ROOTS'
    if (g < 0).all():
        return 'TOUCHING_OR_NEAR_PARITY' if near else 'SALT_DOMINANT_IN_RANGE'
    if (g > 0).all():
        return 'TOUCHING_OR_NEAR_PARITY' if near else 'OIL_DOMINANT_IN_RANGE'
    return 'UNRESOLVED_BRACKET'


class PartialComputation(Exception):
    """The annual gap for a dispatched candidate was not computed."""


def _finite_number(value):
    """True for a finite Python or NumPy number. Rejects None, NaN and text."""
    try:
        return bool(np.isfinite(value))
    except (TypeError, ValueError):
        return False


def _residual_within_tol(residual):
    """Whether a refined root's cost residual is inside the acceptance tolerance.

    ROOT_TOL_CNY used to be written to metadata and never applied, so any brentq
    return was accepted. It is now the actual acceptance rule. It is independent
    of ROOT_TOL_C, which is only the brentq temperature tolerance.
    """
    return bool(residual is not None and np.isfinite(residual)
                and abs(residual) <= ROOT_TOL_CNY)


def collect_formal_brackets(x, g):
    """Dispatch each exact node zero and each strict sign change once.

    A zero at the first, interior, or last node is its own candidate. An adjacent
    interval that only touches that zero is not dispatched again. A strict sign
    change (product < 0) is a separate candidate. Non-finite grid values are not
    treated as sign changes; a non-finite live gap is classified at evaluation.
    """
    x = [float(v) for v in x]
    g = [float(v) for v in g]
    brackets = []
    seen_nodes = set()
    n = len(g)
    for i in range(n):
        gi = g[i]
        if _finite_number(gi) and gi == 0.0:
            if i not in seen_nodes:
                seen_nodes.add(i)
                brackets.append((x[i], x[i]))
            continue
        if i + 1 >= n:
            continue
        gj = g[i + 1]
        if _finite_number(gj) and gj == 0.0:
            continue
        if _finite_number(gi) and _finite_number(gj) and gi * gj < 0.0:
            brackets.append((x[i], x[i + 1]))
    return brackets


def root_is_accepted(status, gap, root_C):
    """Whether a stored row may be shown or quoted as an accepted root.

    The status label, the cost residual and a finite temperature all have to
    agree. ROOT_TOL_CNY is applied here and is independent of ROOT_TOL_C.
    """
    if status not in ('ROOT_FOUND', 'BOUNDARY_ZERO'):
        return False
    if not _finite_number(root_C):
        return False
    return _residual_within_tol(gap)


def scan_row_bucket(status, gap, root_C, n_brackets=0):
    """Separate accepted, rejected, in-scan, pending and input-error rows."""
    status = '' if status is None else str(status)
    if status == 'nan':
        status = ''
    if root_is_accepted(status, gap, root_C):
        return 'accepted'
    if status == 'MULTIPLE_ROOTS':
        return 'multiple'
    if status == 'INPUT_ERROR':
        return 'input_error'
    if status in ('RESIDUAL_REJECTED', 'NON_FINITE', 'ROOT_FOUND', 'BOUNDARY_ZERO'):
        return 'rejected'
    try:
        if n_brackets is None or not _finite_number(n_brackets):
            brackets = 0
        else:
            brackets = int(n_brackets)
    except (TypeError, ValueError):
        brackets = 0
    if status == 'PARTIAL' or (status == 'NOT_REFINED' and brackets > 0):
        return 'pending'
    return 'in_scan_no_root'


def classify_candidate(root_C, residual, boundary=False, partial=False, root_required=True):
    """Accept one candidate. Cost and temperature tolerances stay independent."""
    if partial:
        return 'PARTIAL', 'partial or uncomputed'
    if residual is None or not _finite_number(residual):
        return 'NON_FINITE', 'non-finite residual'
    if root_required and (root_C is None or not _finite_number(root_C)):
        return 'NON_FINITE', 'non-finite root value'
    if abs(float(residual)) > ROOT_TOL_CNY:
        return 'RESIDUAL_REJECTED', 'jump or residual beyond ROOT_TOL_CNY'
    if boundary:
        return 'BOUNDARY_ZERO', 'exact node zero within ROOT_TOL_C and ROOT_TOL_CNY'
    return 'ROOT_FOUND', 'residual within ROOT_TOL_CNY'


def _with_acceptance(root):
    """Attach acceptance to a candidate that only carries a residual."""
    if root.get('acceptance'):
        return root
    out = dict(root)
    has_root = 'root_C' in out and out.get('root_C') is not None
    acceptance, reason = classify_candidate(
        out.get('root_C'), out.get('root_gap_CNY_MWh'),
        boundary=bool(out.get('boundary')),
        partial=bool(out.get('partial') or out.get('computed') is False),
        root_required=has_root)
    out['acceptance'] = acceptance
    out['reason'] = reason
    return out


def _candidate(lo, hi, root, residual, boundary, acceptance, reason):
    return {
        'bracket_C': [float(lo), float(hi)],
        'root_C': None if root is None else float(root),
        'root_gap_CNY_MWh': None if residual is None else float(residual),
        'boundary': bool(boundary),
        'acceptance': acceptance,
        'reason': reason,
    }


def evaluate_bracket(lo, hi, gap_fn):
    """Evaluate one dispatched bracket and keep its own status and reason.

    ``gap_fn(tau)`` returns the annual cost gap. Raise ``PartialComputation``
    or return None when that gap was not computed.
    """
    lo = float(lo)
    hi = float(hi)
    try:
        g_lo = gap_fn(lo)
        g_hi = g_lo if hi == lo else gap_fn(hi)
    except PartialComputation:
        return _candidate(lo, hi, None, None, hi == lo, 'PARTIAL', 'partial or uncomputed')
    if g_lo is None or (hi != lo and g_hi is None):
        return _candidate(lo, hi, None, None, hi == lo, 'PARTIAL', 'partial or uncomputed')
    if not _finite_number(g_lo) or not _finite_number(g_hi):
        return _candidate(lo, hi, None, None, False, 'NON_FINITE', 'non-finite gap on the bracket')
    g_lo = float(g_lo)
    g_hi = float(g_hi)
    if hi == lo:
        acceptance, reason = classify_candidate(lo, g_lo, boundary=True)
        return _candidate(lo, hi, lo, g_lo, True, acceptance, reason)
    if g_lo == 0.0 or g_hi == 0.0:
        root = lo if g_lo == 0.0 else hi
        acceptance, reason = classify_candidate(root, 0.0, boundary=True)
        return _candidate(lo, hi, root, 0.0, True, acceptance, reason)
    if g_lo * g_hi > 0.0:
        residual = g_lo if abs(g_lo) >= abs(g_hi) else g_hi
        acceptance, reason = classify_candidate(None, residual, root_required=False)
        if acceptance == 'ROOT_FOUND':
            acceptance = 'NO_ROOT'
            reason = 'same sign inside ROOT_TOL_CNY; no root in this bracket'
        elif acceptance == 'RESIDUAL_REJECTED':
            reason = 'jump beyond ROOT_TOL_CNY without a sign change'
        return _candidate(lo, hi, None, residual, False, acceptance, reason)
    try:
        root = float(brentq(gap_fn, lo, hi, xtol=ROOT_TOL_C, rtol=1e-12))
    except PartialComputation:
        return _candidate(lo, hi, None, None, False, 'PARTIAL', 'partial or uncomputed during root solve')
    except (ValueError, RuntimeError) as exc:
        return _candidate(lo, hi, None, None, False, 'PARTIAL', f'root solve failed: {exc}')
    try:
        residual = gap_fn(root)
    except PartialComputation:
        return _candidate(lo, hi, root, None, False, 'PARTIAL', 'partial or uncomputed at the root')
    if residual is None:
        return _candidate(lo, hi, root, None, False, 'PARTIAL', 'partial or uncomputed at the root')
    if not _finite_number(residual):
        return _candidate(lo, hi, root, None, False, 'NON_FINITE', 'non-finite residual at the root')
    residual = float(residual)
    acceptance, reason = classify_candidate(root, residual, boundary=False)
    if acceptance == 'RESIDUAL_REJECTED':
        reason = 'jump or residual beyond ROOT_TOL_CNY'
    return _candidate(lo, hi, root, residual, False, acceptance, reason)


def merge_candidates(candidates):
    """Keep every candidate. A later accepted root is not dropped after an earlier failure."""
    if candidates is None:
        return {
            'refined_status': 'NOT_REFINED',
            'refined_root_C': None,
            'refined_gap_CNY_MWh': None,
            'refined_salt_best_hours': None,
            'refined_residual_within_tol': None,
            'refined_candidates': None,
            'refined_n_accepted': None,
            'refined_n_candidates': None,
        }
    annotated = [_with_acceptance(c) for c in candidates]
    accepted = [c for c in annotated if c.get('acceptance') in ('ROOT_FOUND', 'BOUNDARY_ZERO')]
    if len(accepted) > 1:
        status, headline, within = 'MULTIPLE_ROOTS', None, True
    elif len(accepted) == 1:
        status, headline, within = accepted[0]['acceptance'], accepted[0], True
    elif not annotated:
        status, headline, within = 'NO_ROOT', None, None
    else:
        rank = ('PARTIAL', 'NON_FINITE', 'RESIDUAL_REJECTED', 'NO_ROOT')
        present = [c.get('acceptance') for c in annotated]
        status = next((name for name in rank if name in present), 'NO_ROOT')
        headline, within = None, False
    return {
        'refined_status': status,
        'refined_root_C': None if headline is None else headline.get('root_C'),
        'refined_gap_CNY_MWh': None if headline is None else headline.get('root_gap_CNY_MWh'),
        'refined_salt_best_hours': None if headline is None else headline.get('salt_best_hours'),
        'refined_residual_within_tol': within,
        'refined_candidates': annotated,
        'refined_n_accepted': len(accepted),
        'refined_n_candidates': len(annotated),
    }


def formal_dispatch(x, g, gap_fn):
    """Collect, dispatch once, evaluate, and merge. This is the path ``run`` uses."""
    brackets = collect_formal_brackets(x, g)
    candidates = [evaluate_bracket(lo, hi, gap_fn) for lo, hi in brackets]
    merged = merge_candidates(candidates)
    merged['n_brackets'] = len(brackets)
    merged['brackets_C'] = [list(bracket) for bracket in brackets]
    return merged


def _refined_status_for(roots):
    """Classify a refined root list. None means the row was not evaluated."""
    if roots is None:
        return 'NOT_REFINED'
    return merge_candidates(roots)['refined_status']


def run(workers, max_refine):
    cfg = load_config(str(ROOT / 'config/default.json'))
    econ = cfg['economics']
    a = a_factor(econ)
    _, salt, oil, summary = _load_library()
    c_s0 = econ['storage_cost_per_kWhth']
    c_o0 = c_s0 + econ['oil_salt_hx_cost_per_kWhth']
    fp = summary['fingerprint']
    from scripts.paper_a_dependencies import model_fingerprint, record_cost_provenance
    assert fp == model_fingerprint(), (
        'physical-library fingerprint does not match the current model/config/weather inputs')
    status = json.loads((OUT / 'run-status.json').read_text(encoding='utf-8'))
    assert status['fingerprint'] == fp, 'run-status fingerprint does not match the physical library'
    taus = sorted({r['tau_C'] for r in salt})
    DEST.mkdir(parents=True, exist_ok=True)

    baseline, tasks, grid_rows = {}, [], []
    for metric in ['net', 'export']:
        oil_priced = price_group(oil, econ, a, c_tes_of(econ, 'therminol_vp1'), metric)
        oil_best = min(oil_priced.values())
        frontier = _grid_frontier(salt, econ, a, c_s0, metric)
        x, g = _grid_gap(frontier, oil_best)
        baseline[metric] = {
            'oil_best_hours': int(min(oil_priced, key=oil_priced.get)),
            'oil_best_LCOE': float(oil_best),
            'oil_near_hours': sorted(h for h, L in oil_priced.items() if L <= 1.001 * oil_best),
            'salt_best': min(frontier, key=lambda f: f['best_LCOE']),
            'salt_best_hours_set': sorted({f['best_hours'] for f in frontier}),
            'grid_roots_C': _grid_roots(x, g),
            'brackets_C': [list(bracket) for bracket in collect_formal_brackets(x, g)],
            'salt_frontier': frontier,
            'H_grid': HOURS,
        }
        for ms in MULT:
            for mo in MULT:
                c_s, c_o = c_s0 * ms, c_o0 * mo
                op = price_group(oil, econ, a, c_o, metric)
                ob = min(op.values())
                fr = _grid_frontier(salt, econ, a, c_s, metric)
                x, g = _grid_gap(fr, ob)
                roots = _grid_roots(x, g)
                brackets = collect_formal_brackets(x, g)
                sb = min(fr, key=lambda f: f['best_LCOE'])
                grid_rows.append({'metric': metric, 'mult_s': ms, 'mult_o': mo, 'c_s': c_s, 'c_o': c_o,
                                  'grid_status': _status(g, len(roots)),
                                  'grid_root_C': roots[0] if len(roots) == 1 else None,
                                  'grid_roots_C': ';'.join(f'{r:.4f}' for r in roots),
                                  'n_grid_roots': len(roots), 'n_brackets': len(brackets),
                                  'grid_node_zero': bool(bool((g == 0).any())),
                                  'grid_min_abs_gap_CNY_MWh': float(np.min(np.abs(g))) if len(g) else float('nan'),
                                  'oil_best_hours': int(min(op, key=op.get)), 'oil_best_LCOE': float(ob),
                                  'oil_near_hours': ';'.join(str(h) for h in sorted(h for h, L in op.items() if L <= 1.001 * ob)),
                                  'salt_best_minimum_C': sb['tau_C'], 'salt_best_hours': sb['best_hours'],
                                  'salt_best_LCOE': sb['best_LCOE'],
                                  'salt_best_hours_set': ';'.join(str(h) for h in sorted({f['best_hours'] for f in fr}))})
                tasks.append((metric, ms, mo, c_s0, c_o0, ob, brackets))
    pd.DataFrame(grid_rows).to_csv(DEST / 'cost-sensitivity-1h-49-grid.csv', index=False)

    bracketed = [t for t in tasks if t[6]]
    refine_tasks = bracketed if max_refine < 0 else bracketed[:max_refine]
    start = time.time()
    print(f'grid rows={len(grid_rows)} bracketed={len(bracketed)} refine={len(refine_tasks)} workers={workers}', flush=True)
    refined = []
    if refine_tasks:
        with Pool(processes=min(workers, max(1, len(refine_tasks))),
                  initializer=_live_worker_init, initargs=(HOURS, econ)) as pool:
            for done, res in enumerate(pool.imap_unordered(_live_task, refine_tasks), 1):
                refined.append(res)
                print(f'refined {done}/{len(refine_tasks)} {res["metric"]} ms={res["mult_s"]} '
                      f'mo={res["mult_o"]} n_roots={len(res["roots"])}', flush=True)

    remap = {(r['metric'], r['mult_s'], r['mult_o']): r for r in refined}
    merged = []
    for row in grid_rows:
        out = dict(row)
        key = (row['metric'], row['mult_s'], row['mult_o'])
        rr = remap[key]['roots'] if key in remap else None
        # Each candidate keeps its own value, residual, status and reason. The
        # headline root is an accepted candidate, never an earlier rejected one.
        fields = merge_candidates(rr)
        reasons = None if rr is None else ' | '.join(c.get('reason', '') for c in fields['refined_candidates'])
        statuses = None if rr is None else ';'.join(c.get('acceptance', '') for c in fields['refined_candidates'])
        out.update({'refined_root_C': fields['refined_root_C'],
                    'refined_gap_CNY_MWh': fields['refined_gap_CNY_MWh'],
                    'refined_salt_best_hours': fields['refined_salt_best_hours'],
                    'refined_residual_within_tol': fields['refined_residual_within_tol'],
                    'refined_status': fields['refined_status'],
                    'refined_n_candidates': fields['refined_n_candidates'],
                    'refined_n_accepted': fields['refined_n_accepted'],
                    'refined_candidate_status': statuses,
                    'refined_candidate_reasons': reasons})
        merged.append(out)
    merged_df = pd.DataFrame(merged)
    merged_df.to_csv(DEST / 'cost-sensitivity-1h-49.csv', index=False)
    grid_status_counts = {str(k): int(v) for k, v in merged_df.grid_status.value_counts().items()}
    refined_status_counts = {str(k): int(v) for k, v in merged_df.refined_status.value_counts().items()}
    n_roots_found = int((merged_df.refined_status == 'ROOT_FOUND').sum())

    write_json(DEST / 'optima-and-parity-1h.json', {
        'fingerprint': fp,
        'cost_basis': 'inherited CNY screening scenario; not a traced procurement price',
        'recycle_charge_return': False,
        'H_grid': HOURS,
        'root_method': 'brentq_annual_live',
        'not_annual_refined_root': False,
        'root_temperature_tolerance_C': ROOT_TOL_C,
        'root_cost_tolerance_CNY_MWh': ROOT_TOL_CNY,
        'residual_tolerance_enforced': True,
        'grid_status_counts': grid_status_counts,
        'refined_status_counts': refined_status_counts,
        'salt_tau_C': taus,
        'tau_grid_step_C': 1.0,
        'baseline': baseline,
        'combos': refined,
        'combo_grid': merged,
        'compare_to_coarse': {
            'coarse_threshold_refined_C': 198.4284465601171,
            'coarse_H_grid': [0, 3, 6, 9, 12],
            'coarse_root_method': 'linear_interpolation_on_temperature_nodes',
        },
        'wall_s': time.time() - start,
    })
    record_cost_provenance(DEST, Path(__file__), {
        'H_grid': HOURS, 'root_method': 'brentq_annual_live',
        'not_annual_refined_root': False, 'n_grid_rows': len(grid_rows),
        'n_roots_found': n_roots_found,
        'grid_status_counts': grid_status_counts,
        'refined_status_counts': refined_status_counts,
        'cost_multipliers': list(MULT)}, inputs=[
        'results/paper_a_revision/run-status.json',
        'results/paper_a_revision/wp3/wp3-physical-library.csv',
        'results/paper_a_revision/wp3/wp3-library-summary.json'])
    print(json.dumps({'fp': fp[:12], 'baseline': {m: {'oil_hours': baseline[m]['oil_best_hours'],
                                                     'oil_LCOE': baseline[m]['oil_best_LCOE'],
                                                     'grid_roots_C': baseline[m]['grid_roots_C'],
                                                     'salt_best': baseline[m]['salt_best'],
                                                     'salt_best_hours_set': baseline[m]['salt_best_hours_set']}
                                                 for m in baseline}, 'wall_s': time.time() - start}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 8))
    p.add_argument('--max-refine', type=int, default=120,
                   help='cap on live-refined combos; 0 = grid only, negative = all bracketed')
    a = p.parse_args()
    run(a.workers, a.max_refine)


if __name__ == '__main__':
    main()
