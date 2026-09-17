"""Reproduce failed C seed and identify unaccounted terminating ray."""
import json
from pathlib import Path
from msptc.optics.soltrace import SolTraceAdapter
cases=json.loads(Path('results/paper_b_theory/soltrace/case-inputs.json').read_text())
c=next(c for c in cases if c['case_id']=='C_0')
a=SolTraceAdapter({'aperture_m':8.6,'focal_m':2.562270224,'sca_length_m':150},{'d_abs_out_m':.08},'/home/henry/project/HeliostatFlux/third_party/SolTrace/app/deploy/api')
m=a.build_intercept_model({'sigma_sun_mrad':2.8,'sigma_slope_grav_mrad':2.5,'sigma_track_mrad':1.,'sigma_spec_mrad':1.},rim_angle_deg=80,total_mirror_slope_mrad=c['total_mirror_slope_mrad'])
print(a.run_intercept(26093,2000000,1),flush=True)
df=m.raydata
print(df.columns,flush=True)
mirror=set(df.loc[df.stage==1,'number']);done=set(df.loc[((df.stage==2)|(df.stage==3))&(df.element<0),'number'])
missing=mirror-done
print('missing',missing,flush=True)
print(df[df.number.isin(missing)].to_string(),flush=True)
