"""R03 / N01: acceptance uses both tolerances, and the formal collect-dispatch-
evaluate-merge path must not leave an exact node zero unrefined."""
import inspect

import numpy as np
import pytest

from scripts.run_paper_a_cost_sensitivity_1h import (HOURS,
                                                      PartialComputation,
                                                      ROOT_TOL_C,
                                                      ROOT_TOL_CNY,
                                                      _grid_roots,
                                                      _live_task,
                                                      _refined_status_for,
                                                      _residual_within_tol,
                                                      _status,
                                                      collect_formal_brackets,
                                                      formal_dispatch,
                                                      run)


def test_grid_roots_detects_final_node_zero():
    """The old loop stopped at len(g)-2, so a zero on the last node was dropped."""
    assert _grid_roots([90.0, 91.0], [-1.0, 0.0]) == [91.0]


def test_grid_roots_detects_interior_node_zero():
    assert _grid_roots([90.0, 91.0, 92.0], [-1.0, 0.0, -1.0]) == [91.0]


def test_grid_roots_interior_crossing_is_unchanged():
    """Only the final node is newly inspected; interior interpolation is identical."""
    x = [90.0, 91.0, 92.0, 93.0]
    g = [-2.0, -0.5, 1.0, 3.0]
    expected = 91.0 + (92.0 - 91.0) * (0.5 / 1.5)
    assert _grid_roots(x, g) == pytest.approx([expected])


def test_grid_roots_ignores_nonzero_last_node():
    """A last node that is not exactly zero adds no root; only the crossing does."""
    assert _grid_roots([90.0, 91.0], [-1.0, 0.5]) == pytest.approx([90.0 + 1.0 * (1.0 / 1.5)])


def test_residual_tolerance_is_enforced():
    assert _residual_within_tol(0.009) is True
    assert _residual_within_tol(0.011) is False
    assert _residual_within_tol(None) is False
    assert _residual_within_tol(float('nan')) is False


def test_refined_status_uses_both_tolerances():
    assert _refined_status_for(None) == 'NOT_REFINED'
    assert _refined_status_for([]) == 'NO_ROOT'
    assert _refined_status_for([{'root_gap_CNY_MWh': 0.0}]) == 'ROOT_FOUND'
    assert _refined_status_for([{'root_gap_CNY_MWh': 0.02}]) == 'RESIDUAL_REJECTED'
    assert _refined_status_for([{'root_gap_CNY_MWh': 0.0, 'boundary': True}]) == 'BOUNDARY_ZERO'
    assert _refined_status_for([{'root_gap_CNY_MWh': 0.0},
                                {'root_gap_CNY_MWh': 0.0}]) == 'MULTIPLE_ROOTS'


def test_jump_without_crossing_is_not_accepted_as_root():
    """A gap that never reaches zero yields a residual, not ROOT_FOUND."""
    assert _refined_status_for([{'root_gap_CNY_MWh': -1.0}]) == 'RESIDUAL_REJECTED'


def test_status_flags_near_parity_and_dominance():
    assert _status(np.array([0.005, 0.003]), 0) == 'TOUCHING_OR_NEAR_PARITY'
    assert _status(np.array([0.5, 0.3]), 0) == 'OIL_DOMINANT_IN_RANGE'
    assert _status(np.array([-0.5, -0.3]), 0) == 'SALT_DOMINANT_IN_RANGE'
    assert _status(np.array([-0.5, 0.5]), 0) == 'UNRESOLVED_BRACKET'
    assert _status(np.array([-1.0, 1.0]), 1) == 'GRID_ROOT'
    assert _status(np.array([-1.0, 1.0, -1.0]), 2) == 'MULTIPLE_GRID_ROOTS'


def _gap_from_nodes(x, g):
    xs = [float(v) for v in x]
    gs = [float(v) for v in g]

    def gap(tau):
        tau = float(tau)
        if tau <= xs[0]:
            return gs[0]
        if tau >= xs[-1]:
            return gs[-1]
        for i in range(len(xs) - 1):
            if xs[i] <= tau <= xs[i + 1]:
                span = xs[i + 1] - xs[i]
                if span == 0.0:
                    return gs[i]
                weight = (tau - xs[i]) / span
                return gs[i] * (1.0 - weight) + gs[i + 1] * weight
        return gs[-1]

    return gap


def test_tolerances_and_hour_grid_are_unchanged():
    assert ROOT_TOL_C == 0.01
    assert ROOT_TOL_CNY == 0.01
    assert HOURS == list(range(13))


def test_production_run_uses_the_formal_path():
    """``run`` and the live worker call the same helpers the fixture path calls."""
    assert 'collect_formal_brackets' in inspect.getsource(run)
    assert 'merge_candidates' in inspect.getsource(run)
    assert 'evaluate_bracket' in inspect.getsource(_live_task)


def test_endpoint_node_zero_is_evaluated_on_the_formal_path():
    """τ=[90,91], ΔL=[−1,0] used to be GRID_ROOT with n_brackets=0 and NOT_REFINED."""
    x = [90.0, 91.0]
    g = [-1.0, 0.0]
    out = formal_dispatch(x, g, _gap_from_nodes(x, g))
    assert out['n_brackets'] == 1
    assert out['refined_status'] != 'NOT_REFINED'
    assert out['refined_status'] == 'BOUNDARY_ZERO'
    assert out['refined_root_C'] == pytest.approx(91.0)
    cand = out['refined_candidates'][0]
    assert cand['acceptance'] == 'BOUNDARY_ZERO'
    assert cand['root_C'] == pytest.approx(91.0)
    assert cand['root_gap_CNY_MWh'] == pytest.approx(0.0)
    assert np.isfinite(cand['root_C'])
    assert cand['reason']


def test_start_node_zero_is_evaluated_on_the_formal_path():
    x = [90.0, 91.0]
    g = [0.0, 1.0]
    out = formal_dispatch(x, g, _gap_from_nodes(x, g))
    assert out['n_brackets'] == 1
    assert out['refined_status'] == 'BOUNDARY_ZERO'
    assert out['refined_root_C'] == pytest.approx(90.0)
    assert out['refined_candidates'][0]['root_gap_CNY_MWh'] == pytest.approx(0.0)


def test_interior_node_zero_and_adjacent_brackets_dispatch_once():
    x = [90.0, 91.0, 92.0]
    g = [-1.0, 0.0, 1.0]
    assert collect_formal_brackets(x, g) == [(91.0, 91.0)]
    out = formal_dispatch(x, g, _gap_from_nodes(x, g))
    assert out['n_brackets'] == 1
    assert len(out['refined_candidates']) == 1
    assert out['refined_status'] == 'BOUNDARY_ZERO'
    assert out['refined_root_C'] == pytest.approx(91.0)


def test_later_accepted_candidate_survives_an_earlier_failure():
    x = [90.0, 91.0, 93.0]
    g = [-1.0, 1.0, 0.0]

    def gap(tau):
        if tau <= 91.0:
            return -5.0 if tau < 90.5 else 5.0
        return 0.0

    out = formal_dispatch(x, g, gap)
    assert out['n_brackets'] == 2
    failed, accepted = out['refined_candidates']
    assert failed['acceptance'] == 'RESIDUAL_REJECTED'
    assert abs(failed['root_gap_CNY_MWh']) > ROOT_TOL_CNY
    assert np.isfinite(failed['root_gap_CNY_MWh'])
    assert accepted['acceptance'] == 'BOUNDARY_ZERO'
    assert accepted['root_C'] == pytest.approx(93.0)
    assert accepted['root_gap_CNY_MWh'] == pytest.approx(0.0)
    assert out['refined_status'] == 'BOUNDARY_ZERO'
    assert out['refined_root_C'] == pytest.approx(93.0)
    assert out['refined_root_C'] != pytest.approx(failed['root_C'])


def test_non_finite_gap_is_classified_on_the_formal_path():
    x = [90.0, 91.0]
    g = [-1.0, 1.0]
    out = formal_dispatch(x, g, lambda tau: float('nan'))
    cand = out['refined_candidates'][0]
    assert out['n_brackets'] == 1
    assert cand['acceptance'] == 'NON_FINITE'
    assert cand['root_C'] is None
    assert out['refined_status'] == 'NON_FINITE'
    assert out['refined_root_C'] is None


def test_jump_beyond_cost_tolerance_is_rejected_on_the_formal_path():
    x = [90.0, 92.0]
    g = [-1.0, 1.0]

    def gap(tau):
        return -5.0 if tau < 91.0 else 5.0

    out = formal_dispatch(x, g, gap)
    cand = out['refined_candidates'][0]
    assert cand['acceptance'] == 'RESIDUAL_REJECTED'
    assert abs(cand['root_gap_CNY_MWh']) > ROOT_TOL_CNY
    assert 'ROOT_TOL_CNY' in cand['reason']
    assert out['refined_status'] == 'RESIDUAL_REJECTED'
    assert out['refined_root_C'] is None


def test_partial_computation_is_classified_on_the_formal_path():
    x = [90.0, 91.0]
    g = [-1.0, 1.0]

    def gap(tau):
        raise PartialComputation('uncomputed')

    out = formal_dispatch(x, g, gap)
    cand = out['refined_candidates'][0]
    assert cand['acceptance'] == 'PARTIAL'
    assert cand['root_C'] is None
    assert cand['root_gap_CNY_MWh'] is None
    assert out['refined_status'] == 'PARTIAL'
    assert out['refined_root_C'] is None


def test_smooth_sign_change_is_still_accepted():
    x = [90.0, 92.0]
    g = [-1.0, 1.0]
    out = formal_dispatch(x, g, _gap_from_nodes(x, g))
    assert out['refined_status'] == 'ROOT_FOUND'
    assert out['refined_root_C'] == pytest.approx(91.0, abs=ROOT_TOL_C)
    assert abs(out['refined_gap_CNY_MWh']) <= ROOT_TOL_CNY
