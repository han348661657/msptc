"""Ternary-salt-like operating window on the frozen Paper A model (fingerprint d994a0df...).

Hot side 500 C (upper stability limit typical of ternary nitrates), assumed minimum
operating temperature 170 C, Solar Salt sensible-property proxy, inherited costs.
Storage re-optimised over 0..12 h; parity minimum temperature at 500 C solved with
brentq on the live annual model against the 2 h oil optimum. Writes only to this folder.
"""
import json, sys, time
from pathlib import Path
import pandas as pd
from scipy.optimize import brentq
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from msptc.io import load_config
from msptc.weather import load_tmy3
from msptc.paper_a_revision import ControlledField, annual
from scripts.run_paper_a_revision import field_series, fingerprint, OUT

OUTDIR = Path(__file__).resolve().parent
tmy_path = ROOT/'data/CHN_QH_GEERMU_TMY3.csv'
fp = fingerprint(tmy_path)
assert fp.startswith('d994a0df'), fp
cfg = load_config(str(ROOT/'config/default.json'))
tmy = load_tmy3(str(tmy_path)); site = {**cfg['site'], **tmy.site}
records = [(r.dt_utc, r.dni, r.t_amb_C, r.wind) for r in tmy.records]
import hashlib
def setup(hot):
    f = ControlledField(cfg, 'solar_salt', hot, 2801)
    key = ('solar_salt', hot, 2801, 'tmy', 1.0)
    ck = hashlib.sha256((fp+str(key)).encode()).hexdigest()[:16]
    cache = OUT/'field-cache'/f'{ck}.npz'
    print('cache exists', cache.exists(), flush=True)
    w = field_series(f, records, site, cache)
    rating = f.point(900, 0, 25, 3).Q_W/2.5
    return f, w, rating
OIL_NET, OIL_EXP = 843.7022887060602, 840.123807
rows = []
t0 = time.time()
f, w, rating = setup(500)
def run(hours, minimum):
    r, _ = annual(cfg, f, w, site, hours, 'steady', minimum, 12, False, False, rating)
    return r
for h in range(13):
    r = run(h, 170.0)
    rows.append({'hot_C':500,'minimum_C':170.0,'hours':h, **{k:r[k] for k in ['net_MWh','export_MWh','import_MWh','receiver_heat_MWh','tank_heat_MWh','CAPEX_CNY','annual_cost_CNY','LCOE_net_CNY_MWh','LCOE_export_CNY_MWh','storage_kWhth','rated_electric_MW','max_tes_residual_J']}})
    print(h, round(r['LCOE_net_CNY_MWh'],3), round(time.time()-t0,1), flush=True)
df = pd.DataFrame(rows); df.to_csv(OUTDIR/'ternary-window-500C-170C.csv', index=False)
best = df.loc[df.LCOE_net_CNY_MWh.idxmin()]
bestx = df.loc[df.LCOE_export_CNY_MWh.idxmin()]
def envelope(minimum, col):
    return min(run(h, minimum)[col] for h in range(13))
res = {'fingerprint': fp, 'case': 'hot 500 C, minimum 170 C, guard 12 K, steady receiver maintenance, Solar Salt property proxy, inherited costs',
       'best_net': {'hours': int(best.hours), 'LCOE': float(best.LCOE_net_CNY_MWh)},
       'best_export': {'hours': int(bestx.hours), 'LCOE': float(bestx.LCOE_export_CNY_MWh)},
       'oil_2h_net': OIL_NET, 'oil_2h_export': OIL_EXP}
res['allowance_net'] = OIL_NET/res['best_net']['LCOE'] - 1
json.dump(res, open(OUTDIR/'ternary-window-summary.json','w'), indent=2)
print(json.dumps(res, indent=2), flush=True)

# Reproduction check against stored results (all-summary.csv) and parity roots at 500 C.
chk = {'500_136.3_6h': (run(6, 136.3)['LCOE_net_CNY_MWh'], 779.162018),
       '500_238_6h': (run(6, 238.0)['LCOE_net_CNY_MWh'], 889.472713)}
res['reproduction_check'] = {k: {'computed': a, 'stored': b, 'diff': a-b} for k,(a,b) in chk.items()}
roots = {}
for col, oil in [('LCOE_net_CNY_MWh', OIL_NET), ('LCOE_export_CNY_MWh', OIL_EXP)]:
    g = lambda T: envelope(T, col) - oil
    lo, hi = 90.0, 240.0
    if g(lo)*g(hi) < 0:
        T = brentq(g, lo, hi, xtol=0.01)
        hb = min(range(13), key=lambda h: run(h, T)[col])
        roots[col] = {'root_C': T, 'residual_CNY_MWh': g(T), 'salt_hours_at_root': hb}
    else:
        roots[col] = {'root_C': None, 'g90': g(lo), 'g240': g(hi)}
res['parity_500C'] = roots
res['allowance_export'] = OIL_EXP/res['best_export']['LCOE'] - 1
json.dump(res, open(OUTDIR/'ternary-window-summary.json','w'), indent=2)
print(json.dumps({k: res[k] for k in ['reproduction_check','parity_500C','allowance_export']}, indent=2))
