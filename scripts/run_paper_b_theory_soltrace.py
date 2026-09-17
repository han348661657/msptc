"""Six prescribed Gaussian cases, paired seeds, fixed acceptance and escalation."""
from pathlib import Path
import argparse,json,math
from dataclasses import asdict
import numpy as np
import pandas as pd
from msptc.optics.theory_response import BETA,ray_sigma,mirror_sigma,intercept,inverse_limit
from msptc.optics.soltrace import SolTraceAdapter
from scripts.run_soltrace_validation import _runtime_metadata
T95=2.7764451051977987
SEEDS=list(range(26091,26096))
def statistics(rows):
    df=pd.DataFrame(rows); summary=[]; pairs=[]
    for case,group in df.groupby('case_id',sort=False):
        mean=float(group.gamma_soltrace.mean()); half=float(T95*group.gamma_soltrace.std(ddof=1)/math.sqrt(5))
        summary.append({'case_id':case,'pair':group.pair.iloc[0],'elevation_m':int(group.elevation_m.iloc[0]),'n':len(group),'mean':mean,'ci_halfwidth':half,'ci_low':mean-half,'ci_high':mean+half,'analytical':float(group.analytical.iloc[0]),'residual':mean-float(group.analytical.iloc[0])})
    for pair,group in df.groupby('pair',sort=False):
        lo=group[group.elevation_m==0].set_index('seed').sort_index()
        hi=group[group.elevation_m==2801].set_index('seed').sort_index()
        assert list(lo.index)==list(hi.index)==SEEDS
        delta=hi.gamma_soltrace-lo.gamma_soltrace
        mean=float(delta.mean());half=float(T95*delta.std(ddof=1)/math.sqrt(5))
        exact=float(hi.analytical.iloc[0]-lo.analytical.iloc[0])
        pairs.append({'pair':pair,'mean_gain':mean,'ci_halfwidth':half,'ci_low':mean-half,'ci_high':mean+half,'analytical_gain':exact,'residual':mean-exact,'seed_differences':json.dumps(delta.to_dict())})
    return pd.DataFrame(summary),pd.DataFrame(pairs)
def main():
    p=argparse.ArgumentParser();p.add_argument('--api',required=True);p.add_argument('--outdir',default='results/paper_b_theory/soltrace');args=p.parse_args()
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
    if (out/'runs-initial.csv').exists():raise RuntimeError('Existing raw runs: refusing overwrite')
    metadata=_runtime_metadata(args.api)
    assert metadata['pysoltrace_sha256']=='406694c7716ffa084f1e4c66a7d5ed6978ed34768b30f77b5b869511ab43b025'
    assert metadata['coretrace_sha256']=='735a98536db3a83cd9e9b6731a3e8a8420cc8060a95dde1834666fe2b1f49096'
    (out/'runtime-metadata.json').write_text(json.dumps(metadata,indent=2))
    error={'sigma_sun_mrad':2.8,'sigma_slope_grav_mrad':2.5,'sigma_track_mrad':1.,'sigma_spec_mrad':1.}
    cases=[]
    for label,s0,r in [('A',.0018623960657382836,-1),('B',inverse_limit(.95)['local_slope_rad'],0),('C',1.5*float(ray_sigma(.0025,0)),0)]:
        for z,beta in [(0,1.),(2801,BETA)]:
            s=beta*s0
            cases.append({'case_id':f'{label}_{z}','pair':label,'elevation_m':z,'wind_sea_rad':s0,'wind_local_rad':s,'correlation':r,'total_mirror_slope_mrad':float(mirror_sigma(.0025,s,r)*1000),'analytical':float(intercept(ray_sigma(.0025,s,r))),'aperture_m':8.6,'receiver_diameter_mm':80,'rim_deg':80})
    (out/'case-inputs.json').write_text(json.dumps(cases,indent=2))
    def run(selected,hits,name):
        rows=[]
        for case in selected:
            adapter=SolTraceAdapter({'aperture_m':8.6,'focal_m':8.6/(4*math.tan(math.radians(40))),'sca_length_m':150},{'d_abs_out_m':.08},args.api)
            model=adapter.build_intercept_model(error,rim_angle_deg=80,total_mirror_slope_mrad=case['total_mirror_slope_mrad'],spill_plane_width_m=25.8)
            model.num_ray_hits=hits;model.max_rays_traced=100*hits
            adapter.write_input(str(out/'inputs'/f"{case['case_id']}-{hits}.stinput"))
            for seed in SEEDS:
                result=asdict(adapter.run_intercept(seed,hits,1))
                rows.append({**case,**result})
                pd.DataFrame(rows).to_csv(out/f'runs-{name}.csv',index=False)
                print(case['case_id'],seed,result['gamma_soltrace'],result['runtime_s'],flush=True)
        return rows
    initial=run(cases,500000,'initial')
    summary,pairs=statistics(initial)
    escalate=set(summary.loc[summary.ci_halfwidth>.001,'pair'])|set(pairs.loc[pairs.ci_halfwidth>.001,'pair'])
    final=initial
    if escalate:
        repeats=run([c for c in cases if c['pair'] in escalate],2000000,'escalated')
        final=[r for r in initial if r['pair'] not in escalate]+repeats
        summary,pairs=statistics(final)
    summary.to_csv(out/'summary.csv',index=False);pairs.to_csv(out/'paired-gains.csv',index=False)
    pd.DataFrame(final).to_csv(out/'runs-selected.csv',index=False)
    residual=summary.residual.to_numpy()
    checks={'max_residual':bool(np.max(abs(residual))<=.002),'rmse':bool(np.sqrt(np.mean(residual**2))<=.001),'paired_residual':bool(pairs.residual.abs().max()<=.002),'mean_ci':bool(summary.ci_halfwidth.max()<=.001),'paired_ci':bool(pairs.ci_halfwidth.max()<=.001),'count_conservation':all(r['mirror_hits']==r['absorber_hits']+r['spill_hits'] and r['mirror_hits']==r['num_ray_hits'] for r in final),'negative_gain':bool(pairs.loc[pairs.pair=='A','mean_gain'].iloc[0]<0)}
    report={'checks':checks,'passed':all(checks.values()),'escalated_pairs':sorted(escalate),'initial_runs':30,'selected_runs':len(final),'max_residual':float(np.max(abs(residual))),'rmse':float(np.sqrt(np.mean(residual**2))),'max_paired_residual':float(pairs.residual.abs().max()),'thresholds':{'max_residual':.002,'rmse':.001,'paired_residual':.002,'ci_halfwidth':.001},'scope':'Equivalent Gaussian propagation only; no real spatial structural field validated'}
    (out/'acceptance.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
