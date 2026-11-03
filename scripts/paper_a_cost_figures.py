"""Cost-scan figures for Paper A (acceptance A05 / WP5).

Two builders used by scripts/build_paper_a_revision.py:

* ``optimal_hours``  - where the LCOE-optimal storage duration sits, both as a
  function of the assumed minimum salt temperature and across the 49 cost
  scenarios. It exists because the five-level reporting grid would otherwise
  hide that no single storage duration is optimal.
* ``parity_map``     - the 7x7 cost-multiplier map of annual-model parity
  temperatures, with the regions where no crossing exists inside the scanned
  temperature range marked explicitly instead of being dropped.

Both read only the WP3/WP4 cost products, which carry their own
``cost-provenance.json``. They never re-solve the annual model, so adding them
cannot change the model fingerprint or the reported 103-case matrix.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from scripts.run_paper_a_cost_sensitivity_1h import root_is_accepted, scan_row_bucket

SALT = '#276c9e'
OIL = '#b56029'
BASELINE_BOX = '#c0392b'

HOURS = list(range(13))
CONVENTIONS = [('net', 'Net-energy convention'), ('export', 'Export-based convention')]


def load_products(out):
    """Return (parity_json, hourly_table) or (None, None) when WP3/WP4 are absent."""
    out = Path(out)
    parity_path = out / 'cost-sensitivity-1h/optima-and-parity-1h.json'
    table_path = out / 'cost-sensitivity-1h/cost-sensitivity-1h-49.csv'
    if not (parity_path.exists() and table_path.exists()):
        return None, None
    parity = json.loads(parity_path.read_text(encoding='utf-8'))
    table = pd.read_csv(table_path)
    return parity, table


def load_coarse(out):
    """The five-level cost table, or None. Both tables are provenance-gated by the builder."""
    path = Path(out) / 'cost-sensitivity/cost-sensitivity-49.csv'
    return pd.read_csv(path) if path.exists() else None


def _row_acceptance(row):
    """Read the shared acceptance fields from one cost-table row."""
    status = row['refined_status'] if 'refined_status' in row.index else ''
    if pd.isna(status):
        status = ''
    gap = row['refined_gap_CNY_MWh'] if 'refined_gap_CNY_MWh' in row.index else None
    root = row['refined_root_C'] if 'refined_root_C' in row.index else None
    brackets = row['n_brackets'] if 'n_brackets' in row.index else 0
    return str(status), gap, root, brackets


def _cell_glyph(row):
    """Mark a cell that is not an accepted root. S/O means not found in the scan."""
    status, gap, root, brackets = _row_acceptance(row)
    if root_is_accepted(status, gap, root):
        return None
    bucket = scan_row_bucket(status, gap, root, brackets)
    if bucket == 'rejected':
        return 'R'
    if bucket == 'multiple':
        return 'M'
    if bucket == 'input_error':
        return 'E'
    if bucket == 'pending':
        return 'P'
    grid = '' if 'grid_status' not in row.index or pd.isna(row.grid_status) else str(row.grid_status)
    if grid.startswith('SALT'):
        return 'S'
    if grid.startswith('OIL'):
        return 'O'
    return '?'


def comparison(one_hour, coarse):
    """Root difference between the hourly and the five-level candidate sets.

    Computed only from the two gated cost tables, so it cannot silently depend on
    a hand-copied number. Only accepted hourly roots are compared.
    """
    if one_hour is None or coarse is None:
        return {'n_comparable': 0}
    index = coarse.set_index(['mult_s', 'mult_o'])
    rows = []
    for metric, coarse_col in [('net', 'net_root_C'), ('export', 'export_root_C')]:
        sub = one_hour[one_hour.metric == metric]
        for _, row in sub.iterrows():
            status, gap, root, _brackets = _row_acceptance(row)
            if not root_is_accepted(status, gap, root):
                continue
            key = (row.mult_s, row.mult_o)
            if key not in index.index:
                continue
            five = index.loc[key, coarse_col]
            if pd.notna(five):
                rows.append({'metric': metric, 'mult_s': key[0], 'mult_o': key[1],
                             'one_hour_C': float(root),
                             'five_level_C': float(five),
                             'delta_C': float(root) - float(five)})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {'n_comparable': 0}
    gap = frame.delta_C.abs()
    return {'n_comparable': int(len(frame)),
            'median_abs_delta_C': float(gap.median()),
            'max_abs_delta_C': float(gap.max()),
            'n_abs_delta_gt_1C': int((gap > 1).sum()),
            'n_abs_delta_gt_2C': int((gap > 2).sum())}


def _counts(series):
    return [int((series.round().astype('Int64') == h).sum()) for h in HOURS]


def salt_floor_C(table, metric='net'):
    """The salt-temperature lower bound the per-scenario optima are evaluated at.

    ``salt_best_hours`` is the optimum over the whole tau scan, which always sits
    at this floor. Figure 6b is therefore a floor-conditioned distribution, not one
    at an arbitrary temperature, and the caption must say so.
    """
    values = sorted({round(float(v), 6)
                     for v in table[table.metric == metric].salt_best_minimum_C.dropna()})
    if len(values) != 1:
        raise SystemExit(f'salt scan floor is not unique for {metric}: {values}')
    return values[0]


def optimal_hours(parity, table):
    """Figure 7: optimal storage duration, by temperature and across cost scenarios."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))

    raw = pd.DataFrame(parity['baseline']['net']['salt_frontier'])
    raw['near_lo'] = raw.near_hours.apply(min)
    raw['near_hi'] = raw.near_hours.apply(max)
    frontier = raw.sort_values('tau_C')
    ax = axes[0]
    ax.fill_between(frontier.tau_C.values, frontier.near_lo.values - .45,
                    frontier.near_hi.values + .45, color=SALT, alpha=.13, step='mid',
                    label='Within 0.1% of the best')
    ax.step(frontier.tau_C, frontier.best_hours, where='mid', color=SALT, lw=1.6,
            label='Salt, hourly candidates')
    ax.scatter(frontier.tau_C, frontier.best_hours, s=5, color=SALT, zorder=3)
    oil_h = parity['baseline']['net']['oil_best_hours']
    ax.axhline(oil_h, color=OIL, ls='--', lw=1.4, label=f'Oil optimum ({oil_h:g} h)')
    ax.set(xlabel='Assumed minimum salt operating temperature ($^\\circ$C)',
           ylabel='LCOE-optimal storage duration (h)',
           ylim=(-0.6, 12.6), yticks=range(0, 13, 2), title='(a) Baseline cost basis')
    ax.grid(alpha=.2)
    ax.legend(fontsize=7, loc='upper left')

    ax = axes[1]
    net = table[table.metric == 'net']
    floor_txt = f'{salt_floor_C(table):g}'
    x = np.arange(len(HOURS))
    ax.bar(x - .2, _counts(net.salt_best_hours), .4, color=SALT, label='Salt')
    ax.bar(x + .2, _counts(net.oil_best_hours), .4, color=OIL, label='Oil')
    ax.set_xticks(x, [f'{h:g}' for h in HOURS], fontsize=7)
    ax.set(xlabel='LCOE-optimal storage duration (h)',
           ylabel=f'Cost scenarios (of {int(len(net))})',
           title=f'(b) Optimal duration at the salt {floor_txt}$^\\circ$C floor\n'
                 f'({int(len(net))} net-energy cost scenarios)')
    ax.grid(alpha=.2, axis='y')
    ax.legend(fontsize=7)
    return fig


def parity_map(table):
    """Figure 8: annual-model parity temperature over the 7x7 cost-multiplier grid.

    A temperature is drawn only when ``root_is_accepted`` is true. Rejected,
    pending, input-error and in-scan cells stay masked.
    """
    accepted = []
    for _, row in table.iterrows():
        status, gap, root, _brackets = _row_acceptance(row)
        if root_is_accepted(status, gap, root):
            accepted.append(float(root))
    if accepted:
        vmin, vmax = min(accepted), max(accepted)
    else:
        vmin, vmax = 90.0, 240.0
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#e6e6e6')

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    for ax, (metric, title) in zip(axes, CONVENTIONS):
        sub = table[table.metric == metric]
        ms = sorted(sub.mult_s.unique())
        mo = sorted(sub.mult_o.unique())
        grid = np.full((len(mo), len(ms)), np.nan)
        for _, row in sub.iterrows():
            status, gap, root, _brackets = _row_acceptance(row)
            if root_is_accepted(status, gap, root):
                grid[mo.index(row.mult_o), ms.index(row.mult_s)] = float(root)
        image = ax.imshow(grid, origin='lower', aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
        for i, m_o in enumerate(mo):
            for j, m_s in enumerate(ms):
                row = sub[(sub.mult_s == m_s) & (sub.mult_o == m_o)].iloc[0]
                status, gap, root, _brackets = _row_acceptance(row)
                if root_is_accepted(status, gap, root):
                    frac = (float(root) - vmin) / (vmax - vmin) if vmax > vmin else 0.0
                    ax.text(j, i, f'{float(root):.1f}', ha='center', va='center',
                            fontsize=6.5, color='white' if frac < 0.62 else '#111111')
                else:
                    ax.text(j, i, _cell_glyph(row), ha='center', va='center',
                            fontsize=8, color='#4a4a4a')
        j0, i0 = ms.index(1.0), mo.index(1.0)
        ax.add_patch(plt.Rectangle((j0 - .5, i0 - .5), 1, 1, fill=False,
                                   ec=BASELINE_BOX, lw=1.6))
        # Columns are mult_s (salt), rows are mult_o (oil); the labels must follow
        # the data, or a non-diagonal 'S'/'O' cell reads as the opposite scenario.
        ax.set_xticks(range(len(ms)), [f'{m:g}' for m in ms], fontsize=7)
        ax.set_yticks(range(len(mo)), [f'{m:g}' for m in mo], fontsize=7)
        ax.set(xlabel='Salt stored-energy cost multiplier',
               ylabel='Oil stored-energy cost multiplier', title=title)
        fig.colorbar(image, ax=ax, fraction=.046, pad=.03, label='Parity temperature ($^\\circ$C)')
    fig.subplots_adjust(wspace=.42)
    return fig


def _baseline_root(metric, baseline_block, table):
    """Headline parity root for one convention, taken from the accepted refined value.

    A rejected or missing baseline is a diagnostic. The grid interpolation in the
    baseline block is not a substitute for that annual root.
    """
    refused = baseline_block.get('grid_roots_C')
    row = table[(table.metric == metric) & (table.mult_s == 1.0) & (table.mult_o == 1.0)]
    if not len(row):
        raise SystemExit(f'{metric}: baseline row is missing; refusing grid fallback {refused}')
    rec = row.iloc[0]
    status, gap, root, _brackets = _row_acceptance(rec)
    if not root_is_accepted(status, gap, root):
        raise SystemExit(
            f'{metric}: baseline root is not accepted (status={status}, residual={gap}); '
            f'refusing grid fallback {refused}')
    refined = float(root)
    if refused:
        grid = float(refused[0])
        if abs(refined - grid) > 1e-6:
            raise SystemExit(f'{metric}: refined root {refined} disagrees with grid root {grid}')
    return refined


def summary(parity, table, coarse=None):
    """Numbers the generated manuscript fragment quotes, all taken from the products."""
    base = parity['baseline']
    buckets = []
    net_buckets = []
    for _, row in table.iterrows():
        status, gap, root, brackets = _row_acceptance(row)
        bucket = scan_row_bucket(status, gap, root, brackets)
        buckets.append(bucket)
        if row.metric == 'net':
            net_buckets.append(bucket)
    n_root_found = buckets.count('accepted')
    out = {
        'n_rows': int(len(table)),
        'n_root_found': int(n_root_found),
        'n_no_root': int(buckets.count('in_scan_no_root')),
        'n_rejected': int(buckets.count('rejected')),
        'n_in_scan_no_root': int(buckets.count('in_scan_no_root')),
        'n_pending_recompute': int(buckets.count('pending')),
        'n_input_error': int(buckets.count('input_error')),
        'n_multiple_roots': int(buckets.count('multiple')),
        'n_root_found_net': int(net_buckets.count('accepted')),
        # Scenario-wise optima, kept per convention because Figure 7b plots the
        # net-energy subset only; mixing the two conventions would let the text
        # quote a duration the figure does not show.
        'salt_best_hours_set_net': sorted({int(h) for h in
                                           table[table.metric == 'net'].salt_best_hours.dropna().round().astype(int)}),
        'oil_best_hours_set_net': sorted({int(h) for h in
                                          table[table.metric == 'net'].oil_best_hours.dropna().round().astype(int)}),
        'salt_best_hours_set_export': sorted({int(h) for h in
                                              table[table.metric == 'export'].salt_best_hours.dropna().round().astype(int)}),
        'oil_best_hours_set_export': sorted({int(h) for h in
                                             table[table.metric == 'export'].oil_best_hours.dropna().round().astype(int)}),
        'H_grid': list(parity['H_grid']),
        'salt_floor_C': salt_floor_C(table),
        'grid_status_counts': {str(k): int(v) for k, v in table.grid_status.value_counts().items()},
        'refined_status_counts': {str(k): int(v) for k, v in table.refined_status.value_counts().items()},
    }
    for metric, _ in CONVENTIONS:
        b = base[metric]
        out[f'{metric}_one_hour_root_C'] = _baseline_root(metric, b, table)
        out[f'{metric}_oil_best_hours'] = int(b['oil_best_hours'])
        out[f'{metric}_oil_best_LCOE'] = float(b['oil_best_LCOE'])
        out[f'{metric}_salt_best_hours_set'] = sorted({int(h) for h in b['salt_best_hours_set']})
        out[f'{metric}_salt_best'] = {'tau_C': float(b['salt_best']['tau_C']),
                                      'hours': int(b['salt_best']['best_hours']),
                                      'LCOE': float(b['salt_best']['best_LCOE'])}
    out['compare_to_coarse'] = parity['compare_to_coarse']
    out['comparison'] = comparison(table, coarse)
    return out
