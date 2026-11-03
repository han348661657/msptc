"""Unit tests for the WP5 cost-scan figures and the grid-to-grid root comparison."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.paper_a_cost_figures import (_baseline_root, comparison, load_coarse,
                                          load_products, optimal_hours, parity_map,
                                          salt_floor_C, summary)

OUT = Path(__file__).resolve().parents[1] / 'results/paper_a_revision'


def _main_axes(fig):
    """The two plotting axes, excluding any colorbar axes (which carry no xlabel)."""
    return [ax for ax in fig.axes if ax.get_xlabel()]


def _text_at(ax, j, i):
    for t in ax.texts:
        x, y = t.get_position()
        if round(x) == j and round(y) == i:
            return t.get_text()
    raise AssertionError(f'no text placed at cell ({j}, {i})')


def test_comparison_matches_hand_computed_deltas():
    coarse = pd.DataFrame([
        {'mult_s': 1.0, 'mult_o': 1.0, 'net_root_C': 200.0, 'export_root_C': 240.0},
        {'mult_s': 2.0, 'mult_o': 2.0, 'net_root_C': np.nan, 'export_root_C': np.nan},
    ])
    one_hour = pd.DataFrame([
        {'metric': 'net', 'mult_s': 1.0, 'mult_o': 1.0, 'refined_root_C': 198.0,
         'refined_status': 'ROOT_FOUND', 'refined_gap_CNY_MWh': 0.0},
        {'metric': 'export', 'mult_s': 1.0, 'mult_o': 1.0, 'refined_root_C': 238.0,
         'refined_status': 'ROOT_FOUND', 'refined_gap_CNY_MWh': 0.0},
        {'metric': 'net', 'mult_s': 2.0, 'mult_o': 2.0, 'refined_root_C': 150.0,
         'refined_status': 'ROOT_FOUND', 'refined_gap_CNY_MWh': 0.0},
    ])
    out = comparison(one_hour, coarse)
    assert out['n_comparable'] == 2
    assert out['median_abs_delta_C'] == pytest.approx(2.0)
    assert out['max_abs_delta_C'] == pytest.approx(2.0)
    assert out['n_abs_delta_gt_1C'] == 2
    assert out['n_abs_delta_gt_2C'] == 0


def test_comparison_without_products_is_empty():
    assert comparison(None, None)['n_comparable'] == 0


@pytest.mark.skipif(load_products(OUT)[0] is None, reason='cost-scan products not built')
def test_figures_and_summary_build_on_real_products():
    parity, table = load_products(OUT)
    scan = summary(parity, table, load_coarse(OUT))
    assert (scan['n_root_found'] + scan['n_rejected'] + scan['n_in_scan_no_root']
            + scan['n_pending_recompute'] + scan['n_input_error']
            + scan['n_multiple_roots']) == scan['n_rows']
    assert 90.0 <= scan['net_one_hour_root_C'] <= 240.0
    assert scan['net_oil_best_hours'] in scan['H_grid']
    for fig in (optimal_hours(parity, table), parity_map(table)):
        assert fig is not None


@pytest.mark.skipif(load_products(OUT)[0] is None, reason='cost-scan products not built')
def test_summary_duration_sets_are_per_convention():
    """Figure 7b is net-only, so the quoted set must not be the net+export union."""
    parity, table = load_products(OUT)
    scan = summary(parity, table)
    for metric in ('net', 'export'):
        sub = table[table.metric == metric]
        salt = sorted({int(round(h)) for h in sub.salt_best_hours.dropna()})
        oil = sorted({int(round(h)) for h in sub.oil_best_hours.dropna()})
        assert scan[f'salt_best_hours_set_{metric}'] == salt
        assert scan[f'oil_best_hours_set_{metric}'] == oil
    union = sorted(set(scan['salt_best_hours_set_net']) | set(scan['salt_best_hours_set_export']))
    if union != scan['salt_best_hours_set_net']:
        assert scan['salt_best_hours_set_net'] != union


@pytest.mark.skipif(load_products(OUT)[0] is None, reason='cost-scan products not built')
def test_parity_map_axes_follow_the_data_layout():
    """Columns hold mult_s and rows hold mult_o, so x is salt and y is oil (R01)."""
    _, table = load_products(OUT)
    fig = parity_map(table)
    axes = _main_axes(fig)
    assert len(axes) == 2
    for ax in axes:
        assert ax.get_xlabel() == 'Salt stored-energy cost multiplier'
        assert ax.get_ylabel() == 'Oil stored-energy cost multiplier'


@pytest.mark.skipif(load_products(OUT)[0] is None, reason='cost-scan products not built')
def test_parity_map_non_diagonal_dominance_lands_on_the_right_cell():
    """A cheap-salt cell must read 'S' where mult_s is small, not where mult_o is (R01)."""
    _, table = load_products(OUT)
    fig = parity_map(table)
    ms = sorted(table.mult_s.unique())
    mo = sorted(table.mult_o.unique())
    for metric, ax in zip(('net', 'export'), _main_axes(fig)):
        sub = table[table.metric == metric]
        for m_s, m_o in [(min(ms), max(mo)), (max(ms), min(mo))]:
            row = sub[(sub.mult_s == m_s) & (sub.mult_o == m_o)]
            if not len(row) or pd.notna(row.iloc[0].refined_root_C):
                continue
            status = str(row.iloc[0].grid_status)
            expect = ('S' if status.startswith('SALT') else
                      'O' if status.startswith('OIL') else '?')
            # Sanity premise: the cheapest side of the grid is the dominant one.
            if m_s == min(ms) and m_o == max(mo):
                assert status.startswith('SALT'), status
            if m_s == max(ms) and m_o == min(mo):
                assert status.startswith('OIL'), status
            assert _text_at(ax, ms.index(m_s), mo.index(m_o)) == expect


@pytest.mark.skipif(load_products(OUT)[0] is None, reason='cost-scan products not built')
def test_optimal_hours_panel_b_states_the_salt_floor():
    """Figure 6b is floor-conditioned; the caption cue must name that floor (R04)."""
    parity, table = load_products(OUT)
    fig = optimal_hours(parity, table)
    title = fig.axes[1].get_title()
    assert title.startswith('(b)')
    assert f'{salt_floor_C(table):g}$^\\circ$C' in title
    assert 'floor' in title
    assert fig.axes[1].get_ylabel() == f'Cost scenarios (of {int(len(table[table.metric == "net"]))})'


def _accepted_row(root, gap=0.0, status='ROOT_FOUND'):
    return {'metric': 'net', 'mult_s': 1.0, 'mult_o': 1.0,
            'refined_root_C': root, 'refined_gap_CNY_MWh': gap, 'refined_status': status}


def test_baseline_root_refuses_grid_refined_disagreement():
    """A stale grid root must not be quoted over an accepted refined root (R05)."""
    table = pd.DataFrame([_accepted_row(199.0)])
    with pytest.raises(SystemExit, match='disagrees with grid root'):
        _baseline_root('net', {'grid_roots_C': [196.54]}, table)


def test_baseline_root_prefers_the_refined_value():
    table = pd.DataFrame([_accepted_row(196.0000001)])
    assert _baseline_root('net', {'grid_roots_C': [196.0]}, table) == pytest.approx(196.0000001)


def test_baseline_root_diagnoses_a_missing_refined_root():
    """A missing refined root is reported. It is not replaced by the grid value."""
    table = pd.DataFrame([{'metric': 'net', 'mult_s': 1.0, 'mult_o': 1.0,
                           'refined_root_C': np.nan, 'refined_gap_CNY_MWh': np.nan,
                           'refined_status': 'NOT_REFINED'}])
    with pytest.raises(SystemExit, match='refusing grid fallback') as caught:
        _baseline_root('net', {'grid_roots_C': [196.54]}, table)
    assert '196.54' in str(caught.value)


def test_baseline_root_diagnoses_a_rejected_residual():
    table = pd.DataFrame([_accepted_row(196.540282, gap=1.0)])
    with pytest.raises(SystemExit, match='not accepted') as caught:
        _baseline_root('net', {'grid_roots_C': [196.540282]}, table)
    message = str(caught.value)
    assert 'residual=1.0' in message
    assert 'refusing grid fallback' in message


def _isolated_cost_table():
    """Full 3x3 grids. (net, 0.5, 0.5) keeps a 194.6°C value and a 1 CNY/MWh residual."""
    rows = []

    def add(metric, ms, mo, root, gap, status, grid, brackets):
        rows.append({
            'metric': metric, 'mult_s': ms, 'mult_o': mo,
            'refined_root_C': root, 'refined_gap_CNY_MWh': gap,
            'refined_status': status, 'grid_status': grid, 'n_brackets': brackets,
            'salt_best_hours': 2, 'oil_best_hours': 2, 'salt_best_minimum_C': 90.0,
        })

    add('net', 0.5, 0.5, 194.63998082659896, 1.0, 'ROOT_FOUND', 'GRID_ROOT', 1)
    add('net', 1.0, 1.0, 196.540282, 0.001, 'ROOT_FOUND', 'GRID_ROOT', 1)
    add('net', 0.5, 1.0, np.nan, np.nan, 'NOT_REFINED', 'SALT_DOMINANT_IN_RANGE', 0)
    add('net', 1.0, 0.5, np.nan, np.nan, 'NOT_REFINED', 'OIL_DOMINANT_IN_RANGE', 0)
    add('net', 1.5, 1.5, np.nan, np.nan, 'NOT_REFINED', 'UNRESOLVED_BRACKET', 2)
    add('net', 0.5, 1.5, np.nan, np.nan, 'INPUT_ERROR', 'INPUT_ERROR', 0)
    add('net', 1.5, 0.5, np.nan, np.nan, 'NOT_REFINED', 'SALT_DOMINANT_IN_RANGE', 0)
    add('net', 1.0, 1.5, np.nan, np.nan, 'NOT_REFINED', 'OIL_DOMINANT_IN_RANGE', 0)
    add('net', 1.5, 1.0, np.nan, np.nan, 'NOT_REFINED', 'SALT_DOMINANT_IN_RANGE', 0)
    add('export', 0.5, 0.5, 210.0, 0.0, 'ROOT_FOUND', 'GRID_ROOT', 1)
    add('export', 1.0, 1.0, 234.152141, 0.001, 'ROOT_FOUND', 'GRID_ROOT', 1)
    for ms, mo, grid in (
            (0.5, 1.0, 'SALT_DOMINANT_IN_RANGE'), (1.0, 0.5, 'OIL_DOMINANT_IN_RANGE'),
            (1.5, 1.5, 'OIL_DOMINANT_IN_RANGE'), (0.5, 1.5, 'SALT_DOMINANT_IN_RANGE'),
            (1.5, 0.5, 'SALT_DOMINANT_IN_RANGE'), (1.0, 1.5, 'OIL_DOMINANT_IN_RANGE'),
            (1.5, 1.0, 'OIL_DOMINANT_IN_RANGE')):
        add('export', ms, mo, np.nan, np.nan, 'NOT_REFINED', grid, 0)
    return pd.DataFrame(rows)


def _isolated_parity():
    def block(grid_root):
        return {
            'oil_best_hours': 2, 'oil_best_LCOE': 800.0,
            'salt_best_hours_set': [2],
            'salt_best': {'tau_C': 90.0, 'best_hours': 2, 'best_LCOE': 700.0},
            'grid_roots_C': [grid_root],
        }
    return {
        'baseline': {'net': block(196.540282), 'export': block(234.152141)},
        'H_grid': list(range(13)),
        'compare_to_coarse': {'coarse_threshold_refined_C': 198.4284465601171,
                              'coarse_H_grid': [0, 3, 6, 9, 12],
                              'coarse_root_method': 'linear_interpolation_on_temperature_nodes'},
    }


def test_rejected_residual_is_masked_and_counts_stay_separate():
    """(net, 0.5, 0.5) with a 1 CNY/MWh residual must not be drawn as about 194.6°C."""
    table = _isolated_cost_table()
    fig = parity_map(table)
    ax = _main_axes(fig)[0]
    ms = sorted(table.mult_s.unique())
    mo = sorted(table.mult_o.unique())
    text = _text_at(ax, ms.index(0.5), mo.index(0.5))
    assert text == 'R'
    assert '194.6' not in text
    salt = _text_at(ax, ms.index(0.5), mo.index(1.0))
    oil = _text_at(ax, ms.index(1.0), mo.index(0.5))
    pending = _text_at(ax, ms.index(1.5), mo.index(1.5))
    error = _text_at(ax, ms.index(0.5), mo.index(1.5))
    assert salt == 'S'
    assert oil == 'O'
    assert pending == 'P'
    assert error == 'E'
    scan = summary(_isolated_parity(), table)
    assert scan['n_root_found'] == 3
    assert scan['n_rejected'] == 1
    assert scan['n_in_scan_no_root'] == 12
    assert scan['n_pending_recompute'] == 1
    assert scan['n_input_error'] == 1
    assert scan['n_multiple_roots'] == 0
    assert scan['net_one_hour_root_C'] == pytest.approx(196.540282)
    assert (scan['n_root_found'] + scan['n_rejected'] + scan['n_in_scan_no_root']
            + scan['n_pending_recompute'] + scan['n_input_error']
            + scan['n_multiple_roots']) == scan['n_rows']


@pytest.mark.skipif(load_products(OUT)[0] is None, reason='cost-scan products not built')
def test_summary_headline_root_is_the_refined_value():
    parity, table = load_products(OUT)
    scan = summary(parity, table)
    for metric in ('net', 'export'):
        row = table[(table.metric == metric) & (table.mult_s == 1.0) & (table.mult_o == 1.0)].iloc[0]
        assert scan[f'{metric}_one_hour_root_C'] == pytest.approx(float(row.refined_root_C), abs=1e-9)
