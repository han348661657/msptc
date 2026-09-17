"""Independent numerical audit and frozen input evidence for the R1 review."""
from pathlib import Path
import hashlib
import json
import shutil
import re
import math
import itertools
import numpy as np
import pandas as pd
import fitz
from scipy.integrate import quad
from scipy.special import erf
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'docs/papers/paper-b-large-aperture-optics'
LIVE = PAPER / '03-当前论文源文件'
OUT = ROOT / 'output/paper_b_round2_audit'

def gamma(w=8.6, d=80, z=0, v=10, cw=1.7e-5, a=1.5, g=2.5,
          mode='quadrature', rim=80, exact=False, f=None):
    # Independent aperture-coordinate integration; no production optics calls.
    f = f or w/(4*math.tan(math.radians(rim)/2))
    rho = 101325*(1-2.25577e-5*z)**5.25588/(287.05*293.15)
    wind = cw*.5*rho*v*v*(w/5.77)**a
    slope = math.hypot(g*.001, wind) if mode == 'quadrature' else g*.001+wind
    bias = 0
    if mode == 'systematic_bias':
        slope, bias = g*.001, 2*wind
    sig = math.sqrt(.0028**2+(2*slope)**2+.001**2+.001**2)
    def local(x):
        ratio = d*.0005/(f+x*x/(4*f))
        acc = math.asin(ratio) if exact else ratio
        return .5*(erf((acc+bias)/(math.sqrt(2)*sig))+erf((acc-bias)/(math.sqrt(2)*sig)))
    return quad(local, 0, w/2, epsabs=1e-12, epsrel=1e-12)[0]*2/w

def freeze_entry_evidence():
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = OUT/'baseline'
    if not baseline.exists():
        baseline.mkdir()
        for p in LIVE.iterdir():
            if p.is_file(): shutil.copy2(p, baseline/p.name)
        work=PAPER/'04-R1审稿修改/02-当前工作'
        for name in ['PaperB-R1-审稿回复-当前.md','PaperB-R1-审稿回复中文稿-当前.md','Introduction-证据矩阵-核页.md','PaperB-R1-Introduction-修改方案-当前.md']:
            shutil.copy2(work/name,baseline/name)
        shutil.copytree(ROOT/'results/paper_b',baseline/'results')
    for name in ['manuscript-clean','manuscript-marked']:
        doc=fitz.open(baseline/f'{name}.pdf')
        (OUT/f'baseline-{name}.txt').write_text('\n'.join(f'\n=== PDF PAGE {i+1} ===\n'+p.get_text() for i,p in enumerate(doc)),encoding='utf-8')
    source=PAPER/'02-冻结投稿基线/01-初投稿准备材料/manuscript.tex'
    authority={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,LIVE/'manuscript.tex',baseline/'manuscript-clean.pdf']}
    (OUT/'input-hashes.json').write_text(json.dumps(authority,indent=2,ensure_ascii=False),encoding='utf-8')
def main(numerical_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    if not numerical_only:
        freeze_entry_evidence()
    # Check the geometric Jacobian without relying on normalized ratios, which
    # can conceal an erroneous constant prefactor in the written derivative.
    jacobian_error=0.0
    half_aperture_error=0.0
    for w,angle in itertools.product([5.77,7.5,8.6],[75,80,85]):
        rim=math.radians(angle)
        f=w/(4*math.tan(rim/2))
        half_aperture_error=max(half_aperture_error,abs(quad(lambda p:f/math.cos(p/2)**2,0,rim)[0]-w/2))
        for phi in [.2,.7,1.1]:
            h=1e-5
            fd=(2*f*math.tan((phi+h)/2)-2*f*math.tan((phi-h)/2))/(2*h)
            jacobian_error=max(jacobian_error,abs(fd-f/math.cos(phi/2)**2))
    assert jacobian_error<1e-8 and half_aperture_error<1e-12
    rows=[]
    for mode,a,d in itertools.product(['quadrature','linear_correlated','systematic_bias'],[1,1.5,2],[70,80,90]):
        sea=gamma(mode=mode,a=a,d=d)
        high=gamma(z=2801,mode=mode,a=a,d=d)
        lo=gamma(w=5.77,z=2801,mode=mode,a=a,d=d)-gamma(w=5.77,mode=mode,a=a,d=d)
        widths=np.linspace(5.77,8.6,101)
        gains=np.array([gamma(w=w,z=2801,mode=mode,a=a,d=d)-gamma(w=w,mode=mode,a=a,d=d) for w in widths])
        rows.append(dict(mode=mode,a=a,D_mm=d,gamma_sea=sea,gamma_high=high,delta=high-sea,relative_percent=100*(high-sea)/sea,S=(high-sea)/lo/(8.6/5.77),increasing=bool(np.all(np.diff(gains)>0)),convex=bool(np.all(np.diff(gains,2)>0))))
    pd.DataFrame(rows).to_csv(OUT/'combination-exponent-audit.csv',index=False)
    joint=pd.read_csv(ROOT/'results/paper_b/Table_02_joint_scenario_sensitivity.csv')
    maxerr=0
    for row in joint.to_dict('records'):
        for mode in ['quadrature','linear_correlated','systematic_bias']:
            for z,label in [(0,'sea'),(2801,'golmud')]:
                independent=gamma(d=row['receiver_diameter_mm'],z=z,v=row['wind_speed_ms'],cw=row['c_w_rad_pa'],a=row['aperture_exponent'],g=row['sigma_slope_grav_mrad'],mode=mode)
                maxerr=max(maxerr,abs(independent-row[f'gamma_{label}_{mode}']))
    runs=pd.read_csv(ROOT/'results/paper_b/soltrace/Table_03_soltrace_runs.csv')
    summary=pd.read_csv(ROOT/'results/paper_b/soltrace/Table_03_soltrace_validation.csv')
    for i,row in summary.iterrows():
        values=runs.loc[runs.case_id==row.case_id,'gamma_soltrace']
        mean=values.mean(); sem=values.std(ddof=1)/math.sqrt(len(values))
        summary.loc[i,'ci95_low']=mean-t.ppf(.975,4)*sem
        summary.loc[i,'ci95_high']=mean+t.ppf(.975,4)*sem
    summary.to_csv(OUT/'soltrace-summary-t95.csv',index=False)
    findings={'jacobian_finite_difference_max_abs_error':jacobian_error,'integrated_jacobian_half_aperture_max_abs_error':half_aperture_error,'joint_rows':len(joint),'unique_factor_rows':len(joint.iloc[:,:5].drop_duplicates()),'independent_vs_400_interval_max':maxerr,'t95_df4':float(t.ppf(.975,4)),
      'rho':[101325*(1-2.25577e-5*z)**5.25588/(287.05*293.15) for z in [0,2801]],
      'central_wind_gains':{str(v):gamma(v=v,z=2801)-gamma(v=v) for v in [5,10,15]},
      'soltrace_run_count':len(runs),'seed_count_by_case':runs.groupby('case_id').seed.nunique().to_dict(),
      'soltrace_residual_max':float(summary.residual_soltrace_minus_analytical.abs().max()),
      'soltrace_rmse':float(np.sqrt(np.mean(summary.residual_soltrace_minus_analytical**2))),
      'all_residuals_positive':bool((summary.residual_soltrace_minus_analytical>0).all()),
      'combination_ranges':{m:{'delta_min':float(joint[f'delta_gamma_{m}'].min()),'delta_max':float(joint[f'delta_gamma_{m}'].max()),'relative_min':float(joint[f'relative_delta_percent_{m}'].min()),'relative_max':float(joint[f'relative_delta_percent_{m}'].max())} for m in ['quadrature','linear_correlated','systematic_bias']},
      'small_angle_max_static_difference':max(abs(gamma(w=w,d=d,v=0,exact=True)-gamma(w=w,d=d,v=0)) for w,d in itertools.product([5.77,7.5,8.6],[70,80,90]))}
    (OUT/'numerical-audit.json').write_text(json.dumps(findings,indent=2),encoding='utf-8')
    print(json.dumps(findings,indent=2))

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--numerical-only', action='store_true',
                        help='Audit supplied numerical records without private editorial baselines.')
    main(parser.parse_args().numerical_only)
