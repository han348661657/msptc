"""Negative tests for Paper A builder fingerprint gates."""
import pytest
from scripts.build_paper_a_revision import (ROOT, assert_build_inputs,
                                            assert_no_bare_percent,
                                            assert_segment_selection)


def test_unescaped_percent_in_generated_latex_is_rejected():
    """A bare % comments out the rest of a caption and unbalances its braces."""
    with pytest.raises(SystemExit, match='unescaped %'):
        assert_no_bare_percent('fragment.tex', 'the band within 0.1% of the best')
    assert_no_bare_percent('fragment.tex', 'the band within 0.1\\% of the best')


def _base(tmp_path):
    """A status/validation pair that passes every gate except the one under test."""
    import hashlib
    validate = tmp_path / 'validate.py'
    validate.write_text('print(1)\n', encoding='utf-8')
    sha = hashlib.sha256(validate.read_bytes()).hexdigest()
    status = {'status': 'COMPLETED', 'stage': 'all', 'fingerprint': 'abc'}
    validation = {'model_fingerprint': 'abc', 'validate_sha256': sha}
    return validate, status, validation


def test_missing_validation_fingerprint_is_rejected(tmp_path):
    validate = tmp_path / 'validate.py'
    validate.write_text('print(1)\n', encoding='utf-8')
    with pytest.raises(SystemExit, match='model_fingerprint'):
        assert_build_inputs({'status': 'COMPLETED', 'stage': 'all', 'fingerprint': 'abc'},
                            {'model_fingerprint': None, 'validate_sha256': '0'}, validate)


def test_old_validation_fingerprint_is_rejected(tmp_path):
    validate = tmp_path / 'validate.py'
    validate.write_text('print(1)\n', encoding='utf-8')
    with pytest.raises(SystemExit, match='model_fingerprint'):
        assert_build_inputs({'status': 'COMPLETED', 'stage': 'all', 'fingerprint': 'abc'},
                            {'model_fingerprint': 'old', 'validate_sha256': '0'}, validate)


def test_changed_validate_script_hash_is_rejected(tmp_path):
    validate = tmp_path / 'validate.py'
    validate.write_text('print(1)\n', encoding='utf-8')
    with pytest.raises(SystemExit, match='validate_sha256'):
        assert_build_inputs({'status': 'COMPLETED', 'stage': 'all', 'fingerprint': 'abc'},
                            {'model_fingerprint': 'abc', 'validate_sha256': 'deadbeef'}, validate)


def test_withdrawn_recycle_lcoe_in_body_is_rejected(tmp_path):
    validate = tmp_path / 'validate.py'
    validate.write_text('print(1)\n', encoding='utf-8')
    import hashlib
    sha = hashlib.sha256(validate.read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match='840.6'):
        assert_build_inputs({'status': 'COMPLETED', 'stage': 'all', 'fingerprint': 'abc'},
                            {'model_fingerprint': 'abc', 'validate_sha256': sha},
                            validate, body_text='best oil LCOE falls from 846.0 to 840.6 CNY/MWh')


def test_matching_fingerprints_are_accepted(tmp_path):
    import hashlib
    validate = tmp_path / 'validate.py'
    validate.write_text('print(1)\n', encoding='utf-8')
    sha = hashlib.sha256(validate.read_bytes()).hexdigest()
    assert_build_inputs({'status': 'COMPLETED', 'stage': 'all', 'fingerprint': 'abc'},
                        {'model_fingerprint': 'abc', 'validate_sha256': sha},
                        validate, body_text='midpoint predictor--corrector on 16 segments; dumped-return boundary at 290 C',
                        dependency_manifest={'model_fingerprint': 'abc',
                                             'economics': {'identity_sha256': 'econ'}})


def test_stale_segment_selection_fingerprint_is_rejected():
    with pytest.raises(SystemExit, match='segment-convergence'):
        assert_segment_selection({'fingerprint': 'old'}, 'current')


def test_parent_segment_hash_mismatch_is_rejected(tmp_path):
    parent = tmp_path / 'selection-parent.json'
    parent.write_text('{"fingerprint": "abc"}', encoding='utf-8')
    with pytest.raises(SystemExit, match='parent segment-selection hash'):
        assert_segment_selection(
            {'fingerprint': 'now', 'parent_baseline_fingerprint': 'abc',
             'parent_selection_sha256': 'deadbeef'},
            'now', parent)


def test_matching_parent_segment_hash_is_accepted(tmp_path):
    import hashlib
    parent = tmp_path / 'selection-parent.json'
    parent.write_text('{"fingerprint": "abc"}', encoding='utf-8')
    sha = hashlib.sha256(parent.read_bytes()).hexdigest()
    assert_segment_selection(
        {'fingerprint': 'now', 'parent_baseline_fingerprint': 'abc',
         'parent_selection_sha256': sha},
        'now', parent)


def test_four_segment_methods_sentence_is_rejected(tmp_path):
    import hashlib
    validate = tmp_path / 'validate.py'
    validate.write_text('print(1)\n', encoding='utf-8')
    sha = hashlib.sha256(validate.read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match='four axial segments'):
        assert_build_inputs({'status': 'COMPLETED', 'stage': 'all', 'fingerprint': 'abc'},
                            {'model_fingerprint': 'abc', 'validate_sha256': sha},
                            validate, body_text='evaluated with a midpoint predictor--corrector on four segments.')


def test_cost_scan_body_without_provenance_is_rejected(tmp_path):
    validate, status, validation = _base(tmp_path)
    with pytest.raises(SystemExit, match='no cost provenance'):
        assert_build_inputs(status, validation, validate,
                            body_text='the unit cost scan is reported on 16 segments')


def test_cost_provenance_fingerprint_mismatch_is_rejected(tmp_path):
    validate, status, validation = _base(tmp_path)
    prov = {'five_level': {'model_fingerprint': 'stale', 'economic_identity_sha256': 'econ'}}
    with pytest.raises(SystemExit, match='cost artefact five_level'):
        assert_build_inputs(status, validation, validate, cost_provenance=prov,
                            economic_identity_sha256='econ', body_text='16 segments')


def test_cost_provenance_economic_identity_mismatch_is_rejected(tmp_path):
    validate, status, validation = _base(tmp_path)
    prov = {'one_hour': {'model_fingerprint': 'abc', 'economic_identity_sha256': 'old-econ'}}
    with pytest.raises(SystemExit, match='economic_identity'):
        assert_build_inputs(status, validation, validate, cost_provenance=prov,
                            economic_identity_sha256='new-econ', body_text='16 segments')


def test_cost_provenance_stale_script_is_rejected(tmp_path):
    import hashlib
    validate, status, validation = _base(tmp_path)
    script = 'scripts/validate_paper_a_revision.py'
    assert hashlib.sha256((ROOT / script).read_bytes()).hexdigest() != 'deadbeef'
    prov = {'five_level': {'model_fingerprint': 'abc', 'economic_identity_sha256': 'econ',
                           'script': script, 'script_sha256': 'deadbeef'}}
    with pytest.raises(SystemExit, match='has changed since the cost run'):
        assert_build_inputs(status, validation, validate, cost_provenance=prov,
                            economic_identity_sha256='econ', body_text='16 segments')


def test_matching_cost_provenance_is_accepted(tmp_path):
    validate, status, validation = _base(tmp_path)
    prov = {'five_level': {'model_fingerprint': 'abc', 'economic_identity_sha256': 'econ'},
            'one_hour': {'model_fingerprint': 'abc', 'economic_identity_sha256': 'econ'}}
    assert_build_inputs(status, validation, validate, cost_provenance=prov,
                        economic_identity_sha256='econ',
                        body_text='the unit cost sensitivity and parity heat map use 16 segments',
                        dependency_manifest={'model_fingerprint': 'abc',
                                             'economics': {'identity_sha256': 'econ'}})


def test_partial_cost_provenance_is_rejected(tmp_path):
    """A cost scan in the body needs provenance for every cost artefact, not just one."""
    validate, status, validation = _base(tmp_path)
    prov = {'five_level': {'model_fingerprint': 'abc', 'economic_identity_sha256': 'econ'}}
    with pytest.raises(SystemExit, match='provenance is missing for'):
        assert_build_inputs(status, validation, validate, cost_provenance=prov,
                            economic_identity_sha256='econ',
                            body_text='the unit cost scan on 16 segments')


def test_dependency_manifest_fingerprint_mismatch_is_rejected(tmp_path):
    validate, status, validation = _base(tmp_path)
    with pytest.raises(SystemExit, match='dependency-manifest'):
        assert_build_inputs(status, validation, validate,
                            economic_identity_sha256='econ', body_text='16 segments',
                            dependency_manifest={'model_fingerprint': 'stale',
                                                 'economics': {'identity_sha256': 'econ'}})


def test_dependency_manifest_economic_identity_mismatch_is_rejected(tmp_path):
    validate, status, validation = _base(tmp_path)
    with pytest.raises(SystemExit, match='dependency-manifest economic identity'):
        assert_build_inputs(status, validation, validate,
                            economic_identity_sha256='new', body_text='16 segments',
                            dependency_manifest={'model_fingerprint': 'abc',
                                                 'economics': {'identity_sha256': 'old'}})


def test_matching_dependency_manifest_is_accepted(tmp_path):
    validate, status, validation = _base(tmp_path)
    assert_build_inputs(status, validation, validate,
                        economic_identity_sha256='econ', body_text='16 segments',
                        dependency_manifest={'model_fingerprint': 'abc',
                                             'economics': {'identity_sha256': 'econ'}})


# --- R02: the recorded manifest must be enforced, not merely present ---------

def test_missing_dependency_manifest_is_rejected(tmp_path):
    """A build with no recorded manifest must not pass on other inputs alone."""
    validate, status, validation = _base(tmp_path)
    with pytest.raises(SystemExit, match='dependency-manifest.json is missing'):
        assert_build_inputs(status, validation, validate,
                            economic_identity_sha256='econ', body_text='16 segments')


def _drifted_manifest(tmp_path, monkeypatch, mutate):
    """Write a real manifest, corrupt one field, and point check() at it."""
    import json
    from scripts import paper_a_dependencies as pd_mod
    manifest = pd_mod.build_manifest()
    mutate(manifest)
    tmp = tmp_path / 'dependency-manifest.json'
    tmp.write_text(json.dumps(manifest), encoding='utf-8')
    monkeypatch.setattr(pd_mod, 'OUT', tmp_path)
    return pd_mod


def test_cost_table_hash_drift_is_rejected(tmp_path, monkeypatch):
    """Zeroing the recorded cost-table hash must fail, not silently pass."""
    pd_mod = _drifted_manifest(
        tmp_path, monkeypatch,
        lambda m: m['cost_artefacts']['one_hour'].__setitem__('table_sha256', '0' * 64))
    with pytest.raises(SystemExit, match='one_hour table changed'):
        pd_mod.check()


def test_parity_json_hash_drift_is_rejected(tmp_path, monkeypatch):
    """The consumed parity JSON is now a registered physical input."""
    key = 'results/paper_a_revision/cost-sensitivity-1h/optima-and-parity-1h.json'
    pd_mod = _drifted_manifest(
        tmp_path, monkeypatch,
        lambda m: m['physical_data'].__setitem__(key, '0' * 64))
    with pytest.raises(SystemExit, match='physical_data changed'):
        pd_mod.check()


def test_figure_script_hash_drift_is_rejected(tmp_path, monkeypatch):
    """The plotting script is now part of the chain and cannot drift unnoticed."""
    pd_mod = _drifted_manifest(
        tmp_path, monkeypatch,
        lambda m: m['scripts'].__setitem__('scripts/paper_a_cost_figures.py', '0' * 64))
    with pytest.raises(SystemExit, match='paper_a_cost_figures.py'):
        pd_mod.check()


def test_cost_scan_scope_text_keeps_the_failure_classes_separate():
    """A finite scan with no root is not worded as a proof that no root exists."""
    from scripts.build_paper_a_revision import cost_scan_scope_text
    text = cost_scan_scope_text({
        'n_rows': 8, 'n_root_found': 2, 'n_in_scan_no_root': 3, 'n_rejected': 1,
        'n_pending_recompute': 1, 'n_input_error': 1, 'n_multiple_roots': 0,
        'grid_status_counts': {'SALT_DOMINANT_IN_RANGE': 2, 'OIL_DOMINANT_IN_RANGE': 1},
    })
    assert '2 of the 8' in text
    assert '3 were not found inside that finite scan' in text
    assert '1 were rejected' in text
    assert '1 still await recomputation' in text
    assert '1 failed because the input could not be evaluated' in text
    assert 'not a proof that no root exists' in text
    assert 'do not' not in text


def test_build_reader_diagnoses_a_missing_baseline_root():
    """The builder's summary reader must not turn a missing root into a grid value."""
    import numpy as np
    import pandas as pd
    from scripts.build_paper_a_revision import cost_scan_summary
    table = pd.DataFrame([
        {'metric': 'net', 'mult_s': 1.0, 'mult_o': 1.0, 'refined_root_C': np.nan,
         'refined_gap_CNY_MWh': np.nan, 'refined_status': 'NOT_REFINED',
         'grid_status': 'SALT_DOMINANT_IN_RANGE', 'n_brackets': 0,
         'salt_best_hours': 2, 'oil_best_hours': 2, 'salt_best_minimum_C': 90.0},
        {'metric': 'export', 'mult_s': 1.0, 'mult_o': 1.0, 'refined_root_C': np.nan,
         'refined_gap_CNY_MWh': np.nan, 'refined_status': 'NOT_REFINED',
         'grid_status': 'OIL_DOMINANT_IN_RANGE', 'n_brackets': 0,
         'salt_best_hours': 3, 'oil_best_hours': 3, 'salt_best_minimum_C': 90.0},
    ])
    block = {'oil_best_hours': 2, 'oil_best_LCOE': 800.0, 'salt_best_hours_set': [2],
             'salt_best': {'tau_C': 90.0, 'best_hours': 2, 'best_LCOE': 700.0},
             'grid_roots_C': [196.54]}
    parity = {'baseline': {'net': block, 'export': dict(block)}, 'H_grid': list(range(13)),
              'compare_to_coarse': {}}
    with pytest.raises(SystemExit, match='refusing grid fallback') as caught:
        cost_scan_summary(parity, table)
    assert '196.54' in str(caught.value)
    assert 'not accepted' in str(caught.value)
