"""Raw-material inventory plausibility check (no annual model run).
Uses the model's sensible-enthalpy integral for Solar Salt to convert stored-energy
capacity into salt mass, then prices it at the user-supplied 2026-10-13 domestic
raw-material baseline (salt 4.10 CNY/kg). Writes JSON next to this script."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[5]; sys.path.insert(0, str(ROOT))
from msptc.io import load_config
from msptc.paper_a_revision import enthalpy, ControlledField
from msptc.economics import crf
cfg = load_config(str(ROOT/'config/default.json'))
salt = ControlledField(cfg, 'solar_salt', 540, 2801).htf
SALT_CNY_KG = 4.10
out = {}
for name, hot, cold in [('direct_540_290', 540, 290), ('direct_500_290', 500, 290), ('indirect_375_305', 375, 305)]:
    dh = enthalpy(salt, hot) - enthalpy(salt, cold)  # J/kg
    kg_per_kWh = 3.6e6 / dh
    out[name] = {'dh_kJ_kg': dh/1e3, 'salt_kg_per_kWhth': kg_per_kWh, 'salt_CNY_per_kWhth': kg_per_kWh*SALT_CNY_KG}
e = cfg['economics']
out['inherited_cost_basis_CNY_per_kWhth'] = {'direct': e['storage_cost_per_kWhth'], 'indirect_total': e['storage_cost_per_kWhth'] + e['oil_salt_hx_cost_per_kWhth']}
out['salt_share_of_inherited'] = {'direct_540': out['direct_540_290']['salt_CNY_per_kWhth']/e['storage_cost_per_kWhth'],
                                   'indirect': out['indirect_375_305']['salt_CNY_per_kWhth']/(e['storage_cost_per_kWhth']+e['oil_salt_hx_cost_per_kWhth'])}
# Allowable ternary-salt price at parity for the 500/170 C case (5 h optimum).
s = json.load(open(Path(__file__).with_name('ternary-window-summary.json')))
import pandas as pd
df = pd.read_csv(Path(__file__).with_name('ternary-window-500C-170C.csv'))
r = df[df.hours == s['best_net']['hours']].iloc[0]
factor = crf(e['discount_rate'], e['lifetime_years']) + e['opex_frac']
dCapex = s['allowance_net'] * r.annual_cost_CNY / factor
mass = r.storage_kWhth * out['direct_500_290']['salt_kg_per_kWhth']
out['ternary_500_170'] = {'hours': int(r.hours), 'storage_kWhth': r.storage_kWhth, 'salt_mass_t': mass/1e3,
    'allowance_annual_cost_frac': s['allowance_net'], 'allowable_extra_CAPEX_CNY': dCapex,
    'allowable_salt_price_CNY_kg_if_all_extra_on_salt': SALT_CNY_KG + dCapex/mass,
    'note': 'TES inventory only; field/receiver HTF inventory is not in the inherited cost model'}
json.dump(out, open(Path(__file__).with_name('inventory-price-check.json'), 'w'), indent=2)
print(json.dumps(out, indent=2))
