"""Explicit dependency manifest and hash gates for the Paper A experiment chain.

The model fingerprint (scripts/run_paper_a_revision.py:fingerprint) binds the model
code, config/default.json and the weather. It says nothing about the *post-processing*
chain: which economic settings, which scripts and which upstream physical data
produced each downstream artefact. This module closes that gap so a figure or a
cost number cannot silently consume a stale product.

It never modifies the model, so adding it does not change the model fingerprint.

Usage:
    python -m scripts.paper_a_dependencies           # write the manifest
    python -m scripts.paper_a_dependencies --check   # fail on drift
"""
from pathlib import Path
import argparse
import hashlib
import json
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/paper_a_revision'
WEATHER = ROOT / 'data/CHN_QH_GEERMU_TMY3.csv'
CONFIG = ROOT / 'config/default.json'

# Post-processing chain, in the order a result flows towards the manuscript.
CHAIN_SCRIPTS = [
    'scripts/run_paper_a_revision.py',
    'scripts/run_system_annual.py',
    'scripts/paper_a_grids.py',
    'scripts/paper_a_dependencies.py',
    'scripts/refine_paper_a_threshold.py',
    'scripts/run_paper_a_segment_convergence.py',
    'scripts/run_paper_a_storage_hour_refine.py',
    'scripts/run_paper_a_wp3_library.py',
    'scripts/run_paper_a_cost_sensitivity.py',
    'scripts/run_paper_a_cost_sensitivity_1h.py',
    'scripts/report_paper_a_wp3.py',
    'scripts/paper_a_cost_figures.py',
    'scripts/validate_paper_a_revision.py',
    'scripts/build_paper_a_revision.py',
    'msptc/paper_a_revision.py',
]

PHYSICAL_DATA = [
    'results/paper_a_revision/all-summary.csv',
    'results/paper_a_revision/effective-config.json',
    'results/paper_a_revision/run-status.json',
    'results/paper_a_revision/validation.json',
    'results/paper_a_revision/threshold-refined.json',
    'results/paper_a_revision/segment-convergence/selection.json',
    'results/paper_a_revision/segment-convergence/selection-parent-a5315b94.json',
    'results/paper_a_revision/wp3/wp3-physical-library.csv',
    'results/paper_a_revision/wp3/wp3-library-summary.json',
    # Consumed by the build (headline parity root + Figure 7/8) but previously
    # outside every gate.
    'results/paper_a_revision/cost-sensitivity-1h/optima-and-parity-1h.json',
]

COST_ARTEFACTS = {
    'five_level': {'dir': 'results/paper_a_revision/cost-sensitivity',
                   'table': 'cost-sensitivity-49.csv',
                   'provenance': 'cost-provenance.json'},
    'one_hour': {'dir': 'results/paper_a_revision/cost-sensitivity-1h',
                 'table': 'cost-sensitivity-1h-49.csv',
                 'provenance': 'cost-provenance.json'},
}


def sha256_file(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def model_fingerprint():
    from scripts.run_paper_a_revision import fingerprint
    return fingerprint(str(WEATHER))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def economic_identity(cfg):
    """Stable identity of the economic settings the cost model reads.

    Hashes the parsed values, not the file bytes, so a reformatted config file is
    not reported as a changed cost basis while a changed number is.
    """
    subset = {'economics': cfg.get('economics', {}), 'market': cfg.get('market', {})}
    return {'sha256': hashlib.sha256(_canonical(subset).encode()).hexdigest(),
            'values': subset}


def segment_identity():
    """Historical segment screen plus its frozen parent baseline, by fixed hash."""
    sel = OUT / 'segment-convergence/selection.json'
    out = {'selection': None, 'selection_sha256': None,
           'parent_selection_file': None, 'parent_selection_sha256': None,
           'parent_baseline_fingerprint': None}
    if not sel.exists():
        return out
    data = json.loads(sel.read_text(encoding='utf-8'))
    out['selection'] = str(sel.relative_to(ROOT))
    out['selection_sha256'] = sha256_file(sel)
    parent = data.get('parent_selection_file')
    if parent:
        parent_path = sel.parent / parent
        out['parent_selection_file'] = str(parent_path.relative_to(ROOT)) if parent_path.exists() else parent
        out['parent_selection_sha256'] = sha256_file(parent_path)
        out['parent_baseline_fingerprint'] = data.get('parent_baseline_fingerprint')
    return out


def cost_artefacts():
    out = {}
    for name, spec in COST_ARTEFACTS.items():
        base = ROOT / spec['dir']
        prov = base / spec['provenance']
        record = {'table': str((base / spec['table']).relative_to(ROOT)),
                  'table_sha256': sha256_file(base / spec['table']),
                  'provenance': str(prov.relative_to(ROOT)),
                  'provenance_sha256': sha256_file(prov),
                  'model_fingerprint': None, 'economic_identity_sha256': None,
                  'producing_script': None, 'script_sha256': None, 'inputs': {}}
        if prov.exists():
            data = json.loads(prov.read_text(encoding='utf-8'))
            record['model_fingerprint'] = data.get('model_fingerprint')
            record['economic_identity_sha256'] = data.get('economic_identity_sha256')
            # Copy the provenance's own script and upstream input hashes into the
            # manifest so check() can compare them, not merely their existence.
            record['producing_script'] = data.get('script')
            record['script_sha256'] = data.get('script_sha256')
            record['inputs'] = data.get('inputs') or {}
        out[name] = record
    return out


def build_manifest():
    from msptc.io import load_config
    cfg = load_config(str(CONFIG))
    econ = economic_identity(cfg)
    return {
        'created_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'model_fingerprint': model_fingerprint(),
        'weather_file': str(WEATHER.relative_to(ROOT)),
        'weather_sha256': sha256_file(WEATHER),
        'economics': {
            'config_file': str(CONFIG.relative_to(ROOT)),
            'config_sha256': sha256_file(CONFIG),
            'identity_sha256': econ['sha256'],
            'values': econ['values'],
        },
        'scripts': {p: sha256_file(ROOT / p) for p in CHAIN_SCRIPTS},
        'physical_data': {p: sha256_file(ROOT / p) for p in PHYSICAL_DATA},
        'segment_comparison': segment_identity(),
        'cost_artefacts': cost_artefacts(),
        'note': ('Hashes only. A downstream artefact must be rebuilt when its listed upstream '
                 'input changes; presence of a file is not evidence that it belongs to the '
                 'current fingerprint.'),
    }


def write_manifest(path=None):
    path = Path(path) if path else OUT / 'dependency-manifest.json'
    payload = build_manifest()
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    return payload, path


def record_cost_provenance(out_dir, script_path, extra=None, inputs=None):
    """Write cost-provenance.json binding a cost product to its inputs."""
    from msptc.io import load_config
    cfg = load_config(str(CONFIG))
    econ = economic_identity(cfg)
    if inputs is None:
        inputs = ['results/paper_a_revision/run-status.json',
                  'results/paper_a_revision/all-summary.csv']
    resolved = {}
    for rel in inputs:
        value = sha256_file(ROOT / rel)
        if value is not None:
            resolved[rel] = value
    payload = {
        'created_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'model_fingerprint': model_fingerprint(),
        'economic_identity_sha256': econ['sha256'],
        'economics_values': econ['values'],
        'script': str(Path(script_path).resolve().relative_to(ROOT)),
        'script_sha256': sha256_file(script_path),
        'inputs': resolved,
        'extra': extra or {},
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'cost-provenance.json').write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    return payload


def assert_cost_provenance(prov, annual_fingerprint, econ_identity_sha, where='cost artefact'):
    """Reject a cost product whose model or economic identity has drifted."""
    if not prov:
        raise SystemExit(f'{where}: missing provenance')
    if prov.get('model_fingerprint') != annual_fingerprint:
        raise SystemExit(f'{where}: model_fingerprint does not match the annual matrix')
    if prov.get('economic_identity_sha256') != econ_identity_sha:
        raise SystemExit(f'{where}: economic_identity does not match config/default.json')
    script = prov.get('script')
    recorded = prov.get('script_sha256')
    if script and recorded:
        current = sha256_file(ROOT / script)
        if current is not None and current != recorded:
            raise SystemExit(f'{where}: producing script {script} has changed since the cost run')
    # The recorded upstream inputs must still be byte-identical, or the product was
    # built from data that has since moved.
    for rel, digest in (prov.get('inputs') or {}).items():
        current = sha256_file(ROOT / rel)
        if current is None:
            raise SystemExit(f'{where}: recorded upstream input {rel} is missing')
        if current != digest:
            raise SystemExit(f'{where}: upstream input {rel} has changed since the cost run')


def check():
    """Fail if a recorded downstream artefact no longer matches its inputs."""
    manifest_path = OUT / 'dependency-manifest.json'
    if not manifest_path.exists():
        raise SystemExit('dependency-manifest.json is missing; run this module without --check')
    recorded = json.loads(manifest_path.read_text(encoding='utf-8'))
    current = build_manifest()
    problems = []
    if recorded.get('model_fingerprint') != current['model_fingerprint']:
        problems.append('model_fingerprint drifted')
    if recorded['economics']['identity_sha256'] != current['economics']['identity_sha256']:
        problems.append('economic identity drifted')
    for section in ['scripts', 'physical_data']:
        for name, digest in recorded[section].items():
            if current[section].get(name) != digest:
                problems.append(f'{section} changed: {name}')
    for name, rec in current['cost_artefacts'].items():
        recorded_rec = (recorded.get('cost_artefacts') or {}).get(name)
        if recorded_rec is None:
            problems.append(f'cost artefact {name} is not registered in the manifest')
            continue
        if rec['provenance_sha256'] is None:
            problems.append(f'cost artefact {name} has no provenance')
            continue
        # Compare the artefact's own bytes and the provenance it carries, not just
        # the model/economic identity.
        if rec['table_sha256'] != recorded_rec.get('table_sha256'):
            problems.append(f'cost artefact {name} table changed: {rec["table"]}')
        if rec['provenance_sha256'] != recorded_rec.get('provenance_sha256'):
            problems.append(f'cost artefact {name} provenance changed: {rec["provenance"]}')
        if rec['script_sha256'] != recorded_rec.get('script_sha256'):
            problems.append(
                f'cost artefact {name} producing script changed: {rec.get("producing_script")}')
        inputs_now = rec.get('inputs') or {}
        inputs_rec = recorded_rec.get('inputs') or {}
        for rel, digest in inputs_now.items():
            if inputs_rec.get(rel) != digest:
                problems.append(f'cost artefact {name} input changed: {rel}')
        for rel in inputs_rec:
            if rel not in inputs_now:
                problems.append(f'cost artefact {name} input no longer recorded: {rel}')
        prov_path = ROOT / rec['provenance']
        prov = json.loads(prov_path.read_text(encoding='utf-8')) if prov_path.exists() else None
        try:
            assert_cost_provenance(prov, current['model_fingerprint'],
                                   current['economics']['identity_sha256'], name)
        except SystemExit as exc:
            problems.append(str(exc))
    if problems:
        raise SystemExit('dependency drift:\n  ' + '\n  '.join(problems))
    print(json.dumps({'status': 'OK',
                      'model_fingerprint': current['model_fingerprint'],
                      'economic_identity_sha256': current['economics']['identity_sha256'],
                      'scripts': len(current['scripts']),
                      'physical_data': len(current['physical_data']),
                      'cost_artefacts': list(current['cost_artefacts'])}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true', help='verify the recorded manifest against current inputs')
    a = p.parse_args()
    if a.check:
        check()
        return
    payload, path = write_manifest()
    print(json.dumps({'written': str(path.relative_to(ROOT)),
                      'model_fingerprint': payload['model_fingerprint'],
                      'economic_identity_sha256': payload['economics']['identity_sha256'],
                      'scripts': len(payload['scripts']),
                      'physical_data': len(payload['physical_data']),
                      'cost_artefacts': list(payload['cost_artefacts'])}, indent=2))


if __name__ == '__main__':
    main()
