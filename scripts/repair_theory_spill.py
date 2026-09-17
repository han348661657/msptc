"""Rerun only escalated C pair after identifying a finite spill-plane miss."""
from pathlib import Path
import json,math
from dataclasses import asdict
import pandas as pd
import numpy as np
from scripts.run_paper_b_theory_soltrace import statistics,SEEDS
from msptc.optics.soltrace import SolTraceAdapter
out=Path('results/paper_b_theory/soltrace')
assert not (out/'runs-closure-repaired.csv').exists()
cases=json.loads((out/'case-inputs.json').read_text());rows=[]
for c in cases:
    if c['pair']!='C':continue
    a=SolTraceAdapter({'aperture_m':8.6,'focal_m':2.562270224,'sca_length_m':150},{'d_abs_out_m':.08},'/home/henry/project/HeliostatFlux/third_party/SolTrace/app/deploy/api')
    m=a.build_intercept_model({'sigma_sun_mrad':2.8,'sigma_slope_grav_mrad':2.5,'sigma_track_mrad':1.,'sigma_spec_mrad':1.},rim_angle_deg=80,total_mirror_slope_mrad=c['total_mirror_slope_mrad'],spill_plane_width_m=25.8)
    m.num_ray_hits=2000000;m.max_rays_traced=200000000
    a.write_input(str(out/'inputs'/f"{c['case_id']}-2000000-wide-spill.stinput"))
    for seed in SEEDS:
        rows.append({**c,**asdict(a.run_intercept(seed,2000000,1)),'spill_plane_width_m':25.8})
        pd.DataFrame(rows).to_csv(out/'runs-closure-repaired.csv',index=False)
        print(c['case_id'],seed,flush=True)
prior=pd.read_csv(out/'runs-selected.csv')
for row in rows:
    old=prior[(prior.case_id==row['case_id'])&(prior.seed==row['seed'])].iloc[0]
    assert old.absorber_hits==row['absorber_hits'] and old.mirror_hits==row['mirror_hits']
    assert row['mirror_hits']==row['absorber_hits']+row['spill_hits']==2000000
(out/'acceptance-before-closure-repair.json').write_bytes((out/'acceptance.json').read_bytes())
final=pd.concat([prior[prior.pair!='C'],pd.DataFrame(rows)],ignore_index=True)
summary,pairs=statistics(final.to_dict('records'))
final.to_csv(out/'runs-selected.csv',index=False);summary.to_csv(out/'summary.csv',index=False);pairs.to_csv(out/'paired-gains.csv',index=False)
report=json.loads((out/'acceptance.json').read_text());report['checks']['count_conservation']=True;report['passed']=all(report['checks'].values())
report['additional_closure_repair_runs']=10
report['closure_repair']={'diagnosis':'C_0 seed 26093: one spill ray crossed z=0.1 beyond original 8.6 m-wide tally plane','repair':'25.8 m spill tally plane; reran both C states, 5 seeds each at 2 million hits','absorber_counts_identical_for_all_10_reruns':True,'thresholds_unchanged':True,'initial_failed_acceptance_retained':True}
(out/'acceptance.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
