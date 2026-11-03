"""Resumable Paper A revision batches, with per-case provenance and checkpoints."""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
from msptc.io import load_config
from msptc.weather import load_tmy3
from msptc.solar import solar_position, dni_clear_sky, incidence_angle
from msptc.paper_a_revision import ControlledField, FieldPoint, annual
from scripts.run_system_annual import _clearsky_records

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/paper_a_revision'
REV = ROOT / 'docs/papers/paper-a-altitude-4E/revision-20260909'


def fingerprint(weather_path):
    inputs = [ROOT/'config/default.json', Path(weather_path), Path(__file__),
              ROOT/'scripts/run_system_annual.py']
    inputs += sorted((ROOT/'msptc').rglob('*.py'))
    return hashlib.sha256(b''.join(hashlib.sha256(p.read_bytes()).digest() for p in inputs)).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def write_effective_config(df, fp, path):
    """Record baseline rules plus the actual per-case hot, hours, recycle and rating."""
    rows = df.drop_duplicates('case_id') if hasattr(df, 'drop_duplicates') else df
    cases = []
    for _, r in rows.iterrows():
        cases.append({
            'case_id': r['case_id'], 'fluid': r['fluid'], 'hot_C': float(r['hot']),
            'hours': float(r['hours']), 'weather': r['weather'], 'strategy': r['strategy'],
            'elevation_m': float(r['elevation']), 'minimum_C': float(r['minimum']),
            'guard_K': float(r['guard']), 'tes_supply': bool(r['tes_supply']),
            'optical_scale': float(r['scale']),
            'segments': int(r['segments']) if 'segments' in r.index and pd.notna(r.get('segments')) else 16,
            'recycle_charge_return': bool(r['recycle_charge_return']) if 'recycle_charge_return' in r.index else False,
            'rated_thermal_MW': float(r['rated_thermal_MW']),
            'rated_electric_MW': float(r['rated_electric_MW']),
            'store_hot_C': float(r['store_hot_C']), 'store_cold_C': float(r['store_cold_C']),
            'delivery_C': float(r['delivery_C']), 'charge_return_C': float(r['charge_return_C']),
        })
    payload = {
        'fingerprint': fp,
        'note': 'Baseline rules plus per-case overrides actually used by annual(). config-used.json is the raw file.',
        'baseline': {
            'SM': 2.5, 'T_cold_C': 290, 'segments': 16, 'recycle_charge_return': False,
            'minimum_flow_kg_s': 0.5, 'maximum_flow_kg_s': 60.0,
            'tank_loss': '1.5 percent of capacity per day at (store_hot_C - 25 C); UA is derived, not config tank_UA_W_K',
            'oil_tes_C': {'store_hot': 375, 'store_cold': 305, 'delivery': 360, 'charge_return': 320},
            'equipment_rating': 'design-point useful heat at 900 W/m2, 0 deg incidence, 25 C, 3 m/s, divided by SM=2.5; pressure and optical counterfactuals keep the 2801 m rating',
            'cost_basis': 'inherited CNY screening scenario; not a traced procurement price',
            'powerblock_cost_multiplies': 'net electric rating',
        },
        'hot_C_by_fluid_rule': {'solar_salt': 540, 'therminol_vp1': 390},
        'hot_C_actually_present': sorted({c['hot_C'] for c in cases}),
        'overrides_of_config_used': {
            'storage.solar_multiple': 'ignored; annual SM=2.5',
            'storage.tank_UA_W_K': 'ignored; UA derived from 1.5%/day',
            'htf.T_hot_C': 'ignored; case hot includes 540, 500, 480 and 390 C',
            'htf.mdot_kg_s': 'ignored; controlled variable flow',
        },
        'cases': cases,
    }
    write_json(path, payload)


def field_series(field, records, site, cache):
    if cache.exists():
        array = np.load(cache)['points']
    else:
        array = []
        for i, (dt, dni, ambient, wind) in enumerate(records):
            sun = solar_position(dt, site)
            angle = incidence_angle(sun, site.get('axis', 'NS'))
            point = field.point(dni, angle, ambient, wind, sun.zenith_deg < 88 and angle < 75 and dni >= 50)
            array.append([point.Q_W, point.mdot, point.T_out_C, point.loss_W,
                          point.absorbed_W, point.spill_W, int(point.operating)])
            if i and i % 2000 == 0:
                print(f'field {cache.stem}: {i}/8760', flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        # Only derived field values; no proprietary weather values in the cache.
        np.savez_compressed(cache, points=np.array(array))
    return [(dt,dni,ambient,wind,FieldPoint(*row[:6],bool(row[6])))
            for (dt,dni,ambient,wind),row in zip(records,array)]


def cases(stage):
    base = []
    for fluid in ['solar_salt','therminol_vp1']:
        hot = 540 if fluid == 'solar_salt' else 390
        for hours in [0,3,6,9,12]:
            for weather, strategy in [('clear','none'),('tmy','none'),('tmy','steady')]:
                base.append(dict(fluid=fluid,hot=hot,hours=hours,weather=weather,strategy=strategy,
                                 elevation=2801,minimum=238 if fluid=='solar_salt' else 12,guard=12,tes_supply=False,scale=1.0))
        for freeze in ['none','steady']:
            base.append(dict(fluid=fluid,hot=hot,hours=6,weather='tmy',strategy=freeze,
                             elevation=0,minimum=238 if fluid=='solar_salt' else 12,guard=12,tes_supply=False,scale=1.0))
        for supply in [False,True]:
            for hours in [3,6]:
                base.append(dict(fluid=fluid,hot=hot,hours=hours,weather='tmy',strategy='transient',
                                 elevation=2801,minimum=238 if fluid=='solar_salt' else 12,guard=12,tes_supply=supply,scale=1.0))
    sensitivity = []
    for minimum in [90,110,126,136.3,160,200,220,238]:
        for hours in [0,3,6,9,12]:
            sensitivity.append(dict(fluid='solar_salt',hot=540,hours=hours,weather='tmy',strategy='steady',
                                    elevation=2801,minimum=minimum,guard=12,tes_supply=False,scale=1.0))
    for hot in [480,500]:
        for minimum in [110,136.3,238]:
            for hours in [3,6,9]:
                sensitivity.append(dict(fluid='solar_salt',hot=hot,hours=hours,weather='tmy',strategy='steady',
                                        elevation=2801,minimum=minimum,guard=12,tes_supply=False,scale=1.0))
    for scale in [.95,1.05]:
        for fluid,hot,minimum in [('solar_salt',540,238),('therminol_vp1',390,12)]:
            for hours in [3,6]:
                sensitivity.append(dict(fluid=fluid,hot=hot,hours=hours,weather='tmy',strategy='steady',
                                        elevation=2801,minimum=minimum,guard=12,tes_supply=False,scale=scale))
    return base if stage=='base' else sensitivity if stage=='sensitivity' else base+sensitivity


def run(args):
    cfg = load_config(str(ROOT/'config/default.json'))
    tmy = load_tmy3(args.tmy_file)
    site = {**cfg['site'], **tmy.site}
    assert len(tmy.records)==8760
    records = {'tmy': [(r.dt_utc,r.dni,r.t_amb_C,r.wind) for r in tmy.records]}
    records['clear'] = [(dt,dni_clear_sky(solar_position(dt,site).zenith_deg,site)
                          if solar_position(dt,site).zenith_deg < 88 else 0,amb,wind)
                         for dt,_,amb,wind in _clearsky_records(2023,10,3)]
    fp = fingerprint(args.tmy_file)
    OUT.mkdir(exist_ok=True)
    write_json(OUT/'config-used.json',cfg)
    write_json(OUT/'effective-config.json',{
        'fingerprint':fp,
        'note':'Placeholder; overwritten from completed cases at the end of the batch.',
        'SM':2.5,'T_cold_C':290,'segments':16,'recycle_charge_return':False})
    write_json(OUT/'provenance.json',{'fingerprint':fp,'weather_sha256':hashlib.sha256(Path(args.tmy_file).read_bytes()).hexdigest(),
                                    'site':site,'model':'axial-enthalpy field, pinch-feasible TES temperatures, explicit unstored charge-return dump',
                                    'cost_basis':'inherited CNY screening scenario; not independently calibrated plant costs',
                                    'storage_hours':[0,3,6,9,12],'input_weather_not_redistributed':True,
                                    'fingerprint_includes':['config/default.json','weather file','scripts/run_paper_a_revision.py',
                                                            'scripts/run_system_annual.py','msptc/*.py']})
    econ=cfg['economics']
    write_json(OUT/'cost-register.json',{
        'status':'inherited CNY screening scenario',
        'not_traced_procurement':True,
        'not_nrel_57625_conversion':True,
        'powerblock_multiplies':'net electric rating',
        'values':{k:econ[k] for k in ['field_cost_per_m2','storage_cost_per_kWhth','oil_salt_hx_cost_per_kWhth',
                                      'powerblock_cost_per_MW','opex_frac','discount_rate','lifetime_years']}})
    batch = cases(args.stage)
    cache = {}
    summaries = []
    start = time.time()
    for i,case in enumerate(batch):
        key = hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()[:14]
        target = OUT/'cases'/f'{key}.json'
        if target.exists():
            old = json.loads(target.read_text(encoding='utf-8'))
            if old.get('fingerprint')==fp:
                summaries.append(old)
                print(f'RESUME {i+1}/{len(batch)} {key}',flush=True)
                continue
        write_json(OUT/'run-status.json',{'status':'RUNNING','stage':args.stage,'index':i+1,'total':len(batch),
                                         'case':case,'fingerprint':fp,'elapsed_s':time.time()-start})
        fkey = (case['fluid'],case['hot'],case['elevation'],case['weather'],case['scale'])
        if fkey not in cache:
            f=ControlledField(cfg,case['fluid'],case['hot'],case['elevation'], optical_scale=case['scale'])
            ck=hashlib.sha256((fp+str(fkey)).encode()).hexdigest()[:16]
            weather=field_series(f,records[case['weather']],site,OUT/'field-cache'/f'{ck}.npz')
            # Fixed equipment rating for pressure and optical counterfactuals.
            ref=ControlledField(cfg,case['fluid'],case['hot'],2801)
            rating=ref.point(900,0,25,3).Q_W/2.5
            cache[fkey]=(f,weather,rating)
        f,weather,rating=cache[fkey]
        result,detail=annual(cfg,f,weather,site,case['hours'],case['strategy'],case['minimum'],case['guard'],
                             case['tes_supply'],True,rating)
        output={'fingerprint':fp,'case_id':key,**case,**result}
        write_json(target,output)
        derived=pd.DataFrame(detail)
        monthly=derived.groupby('month')[[c for c in derived if c.endswith('_J') or c.endswith('_CNY')]].sum()
        monthly.to_csv(OUT/'cases'/f'{key}-monthly.csv')
        if case['hours']==6 and case['strategy']=='steady' and case['elevation']==2801 and case['minimum'] in [238,12] and case['scale']==1:
            # Derived states/energy only, no raw meteorological columns.
            derived.to_csv(OUT/'cases'/f'{key}-derived-hourly.csv',index=False)
        summaries.append(output)
        pd.DataFrame(summaries).to_csv(OUT/f'{args.stage}-summary.csv',index=False)
        print(f'DONE {i+1}/{len(batch)} {case} LCOE={result["LCOE_net_CNY_MWh"]:.2f}',flush=True)
    pd.DataFrame(summaries).to_csv(OUT/f'{args.stage}-summary.csv',index=False)
    write_effective_config(pd.DataFrame(summaries), fp, OUT/'effective-config.json')
    write_json(OUT/'run-status.json',{'status':'COMPLETED','stage':args.stage,'count':len(summaries),
                                     'fingerprint':fp,'elapsed_s':time.time()-start})
    print(f'COMPLETED {args.stage}: {len(summaries)} cases',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['base','sensitivity','all'],default='base')
    p.add_argument('--tmy-file',default=str(ROOT/'data/CHN_QH_GEERMU_TMY3.csv'))
    a=p.parse_args()
    try:
        run(a)
    except Exception as exc:
        write_json(OUT/'last-error.json',{'error':repr(exc),'stage':a.stage})
        raise
