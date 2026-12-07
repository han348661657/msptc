"""A-layer 7x7 TES unit-cost sensitivity: thermal cache once, reprice many times.

Uses the dump-return annual matrix. Does not invent a procurement cost basis.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from msptc.economics import crf
from msptc.io import load_config
from scripts.paper_a_grids import COARSE_STORAGE_HOURS
from scripts.run_paper_a_revision import write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/paper_a_revision'
DEST = OUT / 'cost-sensitivity'
MULT = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


def reconstruct(row, econ, area=3462.0):
    c_tes = econ['storage_cost_per_kWhth'] + (econ['oil_salt_hx_cost_per_kWhth'] if row.fluid == 'therminol_vp1' else 0.0)
    field = econ['field_cost_per_m2'] * area
    pb = econ['powerblock_cost_per_MW'] * row.rated_electric_MW
    tes = c_tes * row.storage_kWhth
    return field, pb, tes, c_tes


def lcoe_net(annual_cost, net_MWh):
    return annual_cost / net_MWh if net_MWh > 0 else float('inf')


def lcoe_export(annual_cost, purchase, export_MWh):
    return (annual_cost + purchase) / export_MWh if export_MWh > 0 else float('inf')


def envelope(salt, oil, a, c_s, c_o, econ, metric='net'):
    def price(row, c):
        field, pb, tes_old, c_old = reconstruct(row, econ)
        capex = field + pb + c * row.storage_kWhth
        annual_cost = a * capex
        if metric == 'net':
            return lcoe_net(annual_cost, row.net_MWh), annual_cost, capex
        return lcoe_export(annual_cost, row.purchase_CNY, row.export_MWh), annual_cost, capex

    oil_priced = []
    for _, row in oil.iterrows():
        L, annual_cost, capex = price(row, c_o)
        oil_priced.append({**row.to_dict(), 'LCOE': L, 'annual_cost_CNY': annual_cost, 'CAPEX_CNY': capex})
    oil_df = pd.DataFrame(oil_priced)
    oil_best = oil_df.loc[oil_df.LCOE.idxmin()]
    oil_near = oil_df[oil_df.LCOE <= 1.001 * oil_best.LCOE]
    salt_rows = []
    for tau, g in salt.groupby('minimum'):
        priced = []
        for _, row in g.iterrows():
            L, annual_cost, capex = price(row, c_s)
            priced.append({**row.to_dict(), 'LCOE': L, 'annual_cost_CNY': annual_cost, 'CAPEX_CNY': capex})
        pg = pd.DataFrame(priced)
        best = pg.loc[pg.LCOE.idxmin()]
        near = pg[pg.LCOE <= 1.001 * best.LCOE]
        salt_rows.append({
            'minimum': tau, 'best_hours': best.hours, 'best_LCOE': best.LCOE,
            'gap': best.LCOE - oil_best.LCOE, 'near_hours': sorted(near.hours.tolist()),
        })
    frontier = pd.DataFrame(salt_rows).sort_values('minimum')
    roots = []
    gaps = frontier.gap.values
    x = frontier.minimum.values
    for i in range(len(gaps) - 1):
        if gaps[i] * gaps[i + 1] < 0:
            root = float(x[i] + (x[i + 1] - x[i]) * (-gaps[i]) / (gaps[i + 1] - gaps[i]))
            roots.append({'bracket_C': [float(x[i]), float(x[i + 1])], 'interpolated_C': root})
    near_tie = bool((frontier.gap.abs() < 0.1).any())
    if len(roots) == 1:
        status = 'INTERPOLATED_ROOT'
    elif len(roots) > 1:
        status = 'MULTIPLE_INTERPOLATED_ROOTS'
    elif (frontier.gap < 0).all():
        status = 'SALT_DOMINANT_IN_RANGE'
    elif (frontier.gap > 0).all():
        status = 'OIL_DOMINANT_IN_RANGE'
    else:
        status = 'UNRESOLVED_BRACKET'
    if not np.isfinite(oil_best.LCOE):
        status = 'NONPOSITIVE_NET'
    return {
        'status': status, 'roots': roots, 'near_tie': near_tie,
        'oil_best_hours': float(oil_best.hours), 'oil_best_LCOE': float(oil_best.LCOE),
        'oil_near_hours': sorted(oil_near.hours.tolist()),
        'salt_frontier': frontier.to_dict(orient='records'),
    }


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(ROOT / 'config/default.json'))
    econ = cfg['economics']
    a = crf(econ['discount_rate'], econ['lifetime_years']) + econ['opex_frac']
    status = json.loads((OUT / 'run-status.json').read_text(encoding='utf-8'))
    df = pd.read_csv(OUT / 'all-summary.csv').drop_duplicates('case_id')
    assert status['status'] == 'COMPLETED'
    assert df.fingerprint.nunique() == 1 and df.fingerprint.iloc[0] == status['fingerprint']
    from scripts.paper_a_dependencies import model_fingerprint
    current_fp = model_fingerprint()
    assert status['fingerprint'] == current_fp, (
        'run-status fingerprint does not match the current model/config/weather inputs')
    base = df[(df.weather == 'tmy') & (df.strategy == 'steady') & (df.elevation == 2801) &
              (df.scale == 1) & (df.guard == 12) & (df.tes_supply == False)]
    salt = base[(base.fluid == 'solar_salt') & (base.hot == 540)]
    oil = base[(base.fluid == 'therminol_vp1') & (base.hot == 390) & (base.minimum == 12)]
    c_s0 = econ['storage_cost_per_kWhth']
    c_o0 = c_s0 + econ['oil_salt_hx_cost_per_kWhth']
    recon_rows = []
    for _, row in pd.concat([salt, oil]).iterrows():
        field, pb, tes, c_tes = reconstruct(row, econ)
        recon_rows.append({
            'case_id': row.case_id, 'fluid': row.fluid, 'hours': row.hours, 'minimum': row.minimum,
            'CAPEX_recorded': row.CAPEX_CNY, 'CAPEX_rebuilt': field + pb + tes,
            'residual_CNY': (field + pb + tes) - row.CAPEX_CNY, 'c_tes': c_tes,
        })
    recon = pd.DataFrame(recon_rows)
    recon.to_csv(DEST / 'capex-reconstruction.csv', index=False)
    if recon.residual_CNY.abs().max() > 1e-4:
        raise SystemExit(f'CAPEX reconstruction residual {recon.residual_CNY.abs().max()}')

    baseline = envelope(salt, oil, a, c_s0, c_o0, econ, 'net')
    write_json(DEST / 'baseline-reproduction.json', {
        'fingerprint': status['fingerprint'], 'c_s': c_s0, 'c_o': c_o0,
        'previous_4seg_salt_6h_LCOE': 908.3672, 'previous_4seg_oil_3h_LCOE': 846.0038,
        'previous_4seg_threshold_refined_C': 196.5563, **baseline,
        'note': 'Coarse five-level H grid; linear interpolation is not the refined annual root. Previous 4-segment values are retained for comparison only.',
        'root_method': 'linear_interpolation_on_temperature_nodes',
        'H_grid': list(COARSE_STORAGE_HOURS),
        'not_annual_refined_root': True,
    })

    combos = []
    optima = []
    for ms in MULT:
        for mo in MULT:
            c_s, c_o = c_s0 * ms, c_o0 * mo
            net = envelope(salt, oil, a, c_s, c_o, econ, 'net')
            exp = envelope(salt, oil, a, c_s, c_o, econ, 'export')
            row = {'c_s': c_s, 'c_o': c_o, 'mult_s': ms, 'mult_o': mo,
                   'net_status': net['status'], 'export_status': exp['status'],
                   'net_oil_best_hours': net['oil_best_hours'], 'net_oil_best_LCOE': net['oil_best_LCOE'],
                   'net_root_C': None if not net['roots'] else net['roots'][0]['interpolated_C'],
                   'net_n_roots': len(net['roots']), 'net_near_tie': net['near_tie'],
                   'export_oil_best_hours': exp['oil_best_hours'], 'export_oil_best_LCOE': exp['oil_best_LCOE'],
                   'export_root_C': None if not exp['roots'] else exp['roots'][0]['interpolated_C'],
                   'export_n_roots': len(exp['roots'])}
            if net['salt_frontier']:
                best_tau = min(net['salt_frontier'], key=lambda r: r['best_LCOE'])
                row.update({'net_salt_best_minimum': best_tau['minimum'],
                            'net_salt_best_hours': best_tau['best_hours'],
                            'net_salt_best_LCOE': best_tau['best_LCOE']})
            combos.append(row)
            optima.append({'c_s': c_s, 'c_o': c_o, 'metric': 'net', **{k: net[k] for k in net if k != 'salt_frontier'},
                           'salt_frontier': net['salt_frontier']})
            optima.append({'c_s': c_s, 'c_o': c_o, 'metric': 'export', **{k: exp[k] for k in exp if k != 'salt_frontier'},
                           'salt_frontier': exp['salt_frontier']})
    pd.DataFrame(combos).to_csv(DEST / 'cost-sensitivity-49.csv', index=False)
    from scripts.paper_a_dependencies import record_cost_provenance
    record_cost_provenance(DEST, Path(__file__), {
        'H_grid': list(COARSE_STORAGE_HOURS),
        'root_method': 'linear_interpolation_on_temperature_nodes',
        'not_annual_refined_root': True, 'n_combos': len(combos),
        'metrics': ['net', 'export'], 'cost_multipliers': list(MULT)})
    write_json(DEST / 'optima-and-parity.json', {
        'fingerprint': status['fingerprint'],
        'cost_basis': 'inherited CNY screening scenario; not a traced procurement price',
        'recycle_charge_return': False,
        'H_grid': list(COARSE_STORAGE_HOURS),
        'root_method': 'linear_interpolation_on_temperature_nodes',
        'not_annual_refined_root': True,
        'salt_tau_C': sorted(salt.minimum.unique().tolist()),
        'combos': optima,
    })
    print(json.dumps({
        'fingerprint': status['fingerprint'], 'n_combos': len(combos),
        'baseline_status': baseline['status'],
        'baseline_oil_hours': baseline['oil_best_hours'],
        'baseline_oil_LCOE': baseline['oil_best_LCOE'],
        'baseline_root_C': None if not baseline['roots'] else baseline['roots'][0]['interpolated_C'],
        'max_capex_residual_CNY': float(recon.residual_CNY.abs().max()),
    }, indent=2), flush=True)


if __name__ == '__main__':
    run()
