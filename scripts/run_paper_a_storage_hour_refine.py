"""Densify storage hours to 1 h on the dump-return path and check the 12 h bound.

Uses the P1 frozen PB rating and the selected segment count.
"""
from pathlib import Path
import json
import pandas as pd
from msptc.io import load_config
from msptc.weather import load_tmy3
from msptc.paper_a_revision import ControlledField, annual
from scripts.run_paper_a_revision import field_series, fingerprint, write_json

ROOT = Path(__file__).resolve().parents[1]
SEG = ROOT / 'results/paper_a_revision/segment-convergence'
WEATHER = ROOT / 'data/CHN_QH_GEERMU_TMY3.csv'
HOURS = list(range(13))


def run():
    selection = json.loads((SEG / 'selection.json').read_text(encoding='utf-8'))
    n = int(selection['recommended_segments'])
    fp = fingerprint(WEATHER)
    cfg = load_config(str(ROOT / 'config/default.json'))
    tmy = load_tmy3(str(WEATHER))
    site = {**cfg['site'], **tmy.site}
    records = [(r.dt_utc, r.dni, r.t_amb_C, r.wind) for r in tmy.records]
    rows = []
    for fluid, hot, minimum in [('solar_salt', 540, 238.0), ('therminol_vp1', 390, 12.0)]:
        field = ControlledField(cfg, fluid, hot, 2801, segments=n)
        cache = SEG / f'field-{fluid}-{n}seg-{fp[:12]}.npz'
        weather = field_series(field, records, site, cache)
        rating = field.point(900, 0, 25, 3).Q_W / 2.5
        for hours in HOURS:
            result, _ = annual(cfg, field, weather, site, hours, 'steady', minimum, 12, False, False, rating)
            rows.append({'fingerprint': fp, 'segments': n, 'fluid': fluid, 'hours': hours,
                         'LCOE_net_CNY_MWh': result['LCOE_net_CNY_MWh'], 'net_MWh': result['net_MWh'],
                         'receiver_heat_MWh': result['receiver_heat_MWh']})
            print(f'{fluid} H={hours} LCOE={result["LCOE_net_CNY_MWh"]:.3f}', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(SEG / 'storage-hours-1h.csv', index=False)
    summary = {}
    for fluid, g in df.groupby('fluid'):
        best = g.loc[g.LCOE_net_CNY_MWh.idxmin()]
        summary[fluid] = {
            'best_hours': float(best.hours), 'best_LCOE': float(best.LCOE_net_CNY_MWh),
            'at_12h_bound': bool(best.hours == 12),
            'near_hours': sorted(g[g.LCOE_net_CNY_MWh <= 1.001 * best.LCOE_net_CNY_MWh].hours.tolist()),
        }
    write_json(SEG / 'storage-hours-1h.json', {
        'fingerprint': fp, 'segments': n, 'H_grid': HOURS, 'optima': summary,
        'note': 'If an optimum is at 12 h, the search bound is not closed.',
    })
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    run()
