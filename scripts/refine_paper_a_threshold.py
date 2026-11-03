"""Refine the revised discrete-storage frontier; checkpoint each root evaluation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from msptc.io import load_config
from msptc.weather import load_tmy3
from msptc.paper_a_revision import ControlledField,annual
from scripts.paper_a_grids import COARSE_STORAGE_HOURS, RANKING_STORAGE_HOURS
from scripts.run_paper_a_revision import field_series,write_json,fingerprint

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/paper_a_revision'


def run():
    provenance=json.loads((OUT/'provenance.json').read_text())
    cfg=load_config(str(ROOT/'config/default.json'))
    weather_path=ROOT/'data/CHN_QH_GEERMU_TMY3.csv'
    assert fingerprint(weather_path)==provenance['fingerprint']
    tmy=load_tmy3(str(weather_path));site={**cfg['site'],**tmy.site}
    records=[(r.dt_utc,r.dni,r.t_amb_C,r.wind) for r in tmy.records]
    field=ControlledField(cfg,'solar_salt',540,2801)
    # field_series persists only derived outputs; weather remains in the licensed source.
    weather=field_series(field,records,site,OUT/'field-cache'/f'refine-{provenance["fingerprint"][:12]}.npz')
    rating=field.point(900,0,25,3).Q_W/2.5
    status=json.loads((OUT/'run-status.json').read_text())
    df=pd.read_csv(OUT/'all-summary.csv')
    assert status['status']=='COMPLETED' and df.fingerprint.nunique()==1
    assert df.fingerprint.iloc[0]==status['fingerprint']==provenance['fingerprint']
    oil_rows=df[(df.fluid=='therminol_vp1')&(df.weather=='tmy')&(df.strategy=='steady')&
                (df.elevation==2801)&(df.hot==390)&(df.scale==1)&(df.minimum==12)&
                (df.guard==12)&(df.tes_supply==False)]
    oil=float(oil_rows.LCOE_net_CNY_MWh.min())
    salt=df[(df.fluid=='solar_salt')&(df.weather=='tmy')&(df.strategy=='steady')&
            (df.elevation==2801)&(df.hot==540)&(df.scale==1)&(df.guard==12)&(df.tes_supply==False)]
    frontier=salt.loc[salt.groupby('minimum').LCOE_net_CNY_MWh.idxmin()].sort_values('minimum')
    gaps=frontier.LCOE_net_CNY_MWh.values-oil
    lo=hi=None
    for i in range(len(gaps)-1):
        if gaps[i]*gaps[i+1]<0:
            lo,hi=float(frontier.minimum.values[i]),float(frontier.minimum.values[i+1])
            break
    if lo is None:
        write_json(OUT/'threshold-refined.json',{'fingerprint':provenance['fingerprint'],
                   'threshold_C':None,'oil_best_LCOE':oil,
                   'frontier_minima_C':frontier.minimum.tolist(),
                   'frontier_gap_CNY_MWh':gaps.tolist(),
                   'no_sign_change':True,'not_material_validation':True})
        raise RuntimeError('No LCOE sign change on the discrete temperature frontier')
    log=[]
    def gap(T):
        records=[]
        for hours in COARSE_STORAGE_HOURS:
            r,_=annual(cfg,field,weather,site,hours,'steady',T,12,False,False,rating)
            records.append(r)
        cost,hours=min((r['LCOE_net_CNY_MWh'],r['hours']) for r in records)
        row={'minimum_C':float(T),'best_hours':hours,'best_LCOE':cost,'gap_CNY_MWh':cost-oil}
        for r in records:
            row[f"LCOE_{r['hours']:g}h"]=r['LCOE_net_CNY_MWh']
            row[f"net_{r['hours']:g}h"]=r['net_MWh']
        log.append(row)
        pd.DataFrame(log).to_csv(OUT/'threshold-root-evaluations.csv',index=False)
        print(f'root T={T:.5f}; gap={cost-oil:.6f}; hours={hours}',flush=True)
        return cost-oil
    T=brentq(gap,lo,hi,xtol=.01)
    write_json(OUT/'threshold-refined.json',{'fingerprint':provenance['fingerprint'],
               'threshold_C':T,'guard_K':12,'maintenance_threshold_C':T+12,
               'root_temperature_tolerance_C':.01,'last_gap_CNY_MWh':log[-1]['gap_CNY_MWh'],
               'oil_best_LCOE':oil,'bracket_C':[lo,hi],
               'all_storage_hours_evaluated':list(COARSE_STORAGE_HOURS),'evaluations':len(log),
               'ranking_storage_hours_planned':list(RANKING_STORAGE_HOURS),
               'grid_note':'five-level H grid; 1 h ranking grid is planned after segment-root closure',
               'not_material_validation':True})
    print('REFINED',T,flush=True)


if __name__=='__main__':run()
