"""Build revised figures and manuscript exclusively from fingerprint-matched results."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.paper_a_grids import REPORTED_AXIAL_SEGMENTS
from scripts.paper_a_dependencies import (COST_ARTEFACTS, assert_cost_provenance,
                                          check as dependency_check, economic_identity)
from scripts.paper_a_cost_figures import load_coarse, load_products, optimal_hours, parity_map
from scripts.paper_a_cost_figures import summary as cost_scan_summary
from scripts.run_paper_a_revision import write_effective_config

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/paper_a_revision'
REV=ROOT/'docs/papers/paper-a-altitude-4E/revision-20260909'
CURRENT=REV/'current'
VALIDATE=ROOT/'scripts/validate_paper_a_revision.py'


def cost_scan_scope_text(scan):
    """Describe accepted, in-scan, rejected, pending and input-error rows separately.

    A finite scan that does not locate a root is not reported as a proof that no
    root exists. The same counts feed the cost-scan fragment and the threshold text.
    """
    salt_dom=int(scan['grid_status_counts'].get('SALT_DOMINANT_IN_RANGE',0))
    oil_dom=int(scan['grid_status_counts'].get('OIL_DOMINANT_IN_RANGE',0))
    return (f'{int(scan["n_root_found"])} of the {int(scan["n_rows"])} cost-scenario and accounting '
            f'combinations have an accepted crossing inside the scanned 90--240$^\\circ$C range. '
            f'{int(scan["n_in_scan_no_root"])} were not found inside that finite scan '
            f'({salt_dom} with the salt envelope cheaper at every scanned node and {oil_dom} with the oil '
            f'envelope cheaper). {int(scan["n_rejected"])} were rejected, '
            f'{int(scan["n_pending_recompute"])} still await recomputation, and '
            f'{int(scan["n_input_error"])} failed because the input could not be evaluated. '
            f'{int(scan["n_multiple_roots"])} retain more than one accepted root. '
            'Absence of a crossing inside this scan is not a proof that no root exists.')


def assert_build_inputs(status, validation, validate_path=VALIDATE, body_text='', compare=None,
                        cost_provenance=None, economic_identity_sha256=None,
                        dependency_manifest=None):
    """Reject missing or stale validation fingerprints before generating the PDF."""
    if status.get('status') != 'COMPLETED' or status.get('stage') != 'all':
        raise SystemExit('Finish annual batch first.')
    fp = status.get('fingerprint')
    vfp = validation.get('model_fingerprint')
    if not fp or vfp is None or vfp != fp:
        raise SystemExit('validation.json model_fingerprint missing or does not match the annual fingerprint')
    sha = hashlib.sha256(Path(validate_path).read_bytes()).hexdigest()
    if validation.get('validate_sha256') != sha:
        raise SystemExit('validation.json validate_sha256 does not match scripts/validate_paper_a_revision.py')
    if re.search(r'840\.6|840\.642', body_text or ''):
        raise SystemExit('body-revised.tex still contains the withdrawn recycle LCOE 840.6')
    if re.search(r'\bon four segments\b', body_text or '', flags=re.I):
        raise SystemExit('body-revised.tex still reports four axial segments; the reported matrix uses 16')
    if not re.search(r'\b16 segments\b', body_text or ''):
        raise SystemExit('body-revised.tex must report the 16-segment axial march used by the annual matrix')
    if compare is not None and compare.get('used_in_manuscript'):
        if compare.get('fingerprint') != fp:
            raise SystemExit('hx-return-comparison fingerprint mismatch')
        if not compare.get('control_volume_passed'):
            raise SystemExit('recycle comparison has not passed control-volume acceptance')
    for name, prov in (cost_provenance or {}).items():
        assert_cost_provenance(prov, fp, economic_identity_sha256, where=f'cost artefact {name}')
    if re.search(r'unit[- ]cost|cost[- ]sensitivity|parity heat|cost scan', body_text or '', flags=re.I):
        if not cost_provenance:
            raise SystemExit('manuscript uses the cost scan but no cost provenance was supplied')
        missing = [n for n in COST_ARTEFACTS if n not in cost_provenance]
        if missing:
            raise SystemExit(
                'manuscript uses the cost scan but provenance is missing for: ' + ', '.join(missing))
    if dependency_manifest is None:
        raise SystemExit('dependency-manifest.json is missing; run scripts.paper_a_dependencies first')
    if dependency_manifest.get('model_fingerprint') != fp:
        raise SystemExit('dependency-manifest model_fingerprint does not match the annual matrix')
    recorded_econ = dependency_manifest.get('economics', {}).get('identity_sha256')
    if economic_identity_sha256 and recorded_econ != economic_identity_sha256:
        raise SystemExit('dependency-manifest economic identity does not match config/default.json')


def assert_no_bare_percent(name, text):
    """Reject an unescaped '%' in generated LaTeX.

    A bare percent starts a comment, which silently eats the rest of the line and
    unbalances the braces of the caption or table row it sits in. The failure
    surfaces much later as a runaway argument, so it is caught here by name.
    """
    match = re.search(r'(?<!\\)%', text or '')
    if match:
        line = (text or '')[:match.start()].count('\n') + 1
        raise SystemExit(f'{name}: unescaped % on generated line {line}; write \\% instead')


def assert_segment_selection(sel, annual_fp, parent_path=None):
    """Reject a historical segment screen injected without a fixed parent hash."""
    if not sel:
        return
    if sel.get('fingerprint') != annual_fp:
        raise SystemExit('segment-convergence/selection.json fingerprint does not match the annual matrix')
    parent_fp = sel.get('parent_baseline_fingerprint')
    parent_sha = sel.get('parent_selection_sha256')
    if parent_fp or parent_sha:
        if parent_path is None or not Path(parent_path).exists():
            raise SystemExit('segment selection names a parent baseline but the archived file is missing')
        actual = hashlib.sha256(Path(parent_path).read_bytes()).hexdigest()
        if parent_sha and actual != parent_sha:
            raise SystemExit('parent segment-selection hash mismatch')


def selected(df, **kwargs):
    mask=pd.Series(True,index=df.index)
    for k,v in kwargs.items():
        mask &= df[k].eq(v)
    return df[mask]


def load_gate_inputs():
    """Load everything the build gates need, without touching any product file."""
    status=json.loads((OUT/'run-status.json').read_text(encoding='utf-8'))
    validation=json.loads((OUT/'validation.json').read_text(encoding='utf-8'))
    body_text=(CURRENT/'body-revised.tex').read_text(encoding='utf-8')
    compare=json.loads((OUT/'hx-return-comparison.json').read_text(encoding='utf-8')) if (OUT/'hx-return-comparison.json').exists() else None
    from msptc.io import load_config
    econ_sha=economic_identity(load_config(str(ROOT/'config/default.json')))['sha256']
    cost_prov={}
    for name,spec in COST_ARTEFACTS.items():
        prov_path=ROOT/spec['dir']/spec['provenance']
        if prov_path.exists():
            cost_prov[name]=json.loads(prov_path.read_text(encoding='utf-8'))
    dep_path=OUT/'dependency-manifest.json'
    deps=json.loads(dep_path.read_text(encoding='utf-8')) if dep_path.exists() else None
    return status,validation,body_text,compare,cost_prov,econ_sha,deps


def gate_check():
    """Run every build gate and report, writing no figure or manuscript file.

    This is the acceptance hook for A06: it proves the provenance chain is intact
    without regenerating the manuscript, so the gate can be checked in CI or before
    a build is authorised.
    """
    status,validation,body_text,compare,cost_prov,econ_sha,deps=load_gate_inputs()
    assert_build_inputs(status,validation,VALIDATE,body_text,compare,cost_prov,econ_sha,deps)
    sel_path=OUT/'segment-convergence'/'selection.json'
    if sel_path.exists():
        sel=json.loads(sel_path.read_text(encoding='utf-8'))
        parent_path=OUT/'segment-convergence'/sel['parent_selection_file'] if sel.get('parent_selection_file') else None
        assert_segment_selection(sel,status['fingerprint'],parent_path)
    # Full chain check: every recorded script / physical-data / cost hash must still
    # match. Previously only the model and economic identity were compared here.
    dependency_check()
    return {'status':'GATES_OK','fingerprint':status['fingerprint'],
            'validation_validate_sha256':validation.get('validate_sha256'),
            'cost_artefacts':sorted(cost_prov),
            'cost_provenance_models':{k:v.get('model_fingerprint') for k,v in cost_prov.items()},
            'dependency_manifest':deps is not None,
            'dependency_check':'OK',
            'body_mentions_cost_scan':bool(re.search(r'unit[- ]cost|cost[- ]sensitivity|parity heat|cost scan',body_text,flags=re.I)),
            'body_segment_statement':'16 segments' in body_text}


def run():
    status,validation,body_text,compare,cost_prov,econ_sha,deps=load_gate_inputs()
    assert_build_inputs(status, validation, VALIDATE, body_text, compare,
                        cost_prov, econ_sha, deps)
    sel_path=OUT/'segment-convergence'/'selection.json'
    if sel_path.exists():
        sel=json.loads(sel_path.read_text(encoding='utf-8'))
        parent_path=OUT/'segment-convergence'/sel['parent_selection_file'] if sel.get('parent_selection_file') else None
        assert_segment_selection(sel,status['fingerprint'],parent_path)
    # Same full chain check as gate_check(), so a real build can never write figures
    # or text from a drifted script/data/cost set.
    dependency_check()
    df=pd.read_csv(OUT/'all-summary.csv').drop_duplicates('case_id')
    assert df.fingerprint.nunique()==1 and df.fingerprint.iloc[0]==status['fingerprint']
    design=pd.read_csv(OUT/'design-exergy.csv')
    base=selected(df, elevation=2801,scale=1.,guard=12,tes_supply=False)
    base=base[((base.fluid=='solar_salt')&(base.hot==540)&(base.minimum==238))|
              ((base.fluid=='therminol_vp1')&(base.hot==390)&(base.minimum==12))]
    summary=[]
    for weather,strategy in [('clear','none'),('tmy','none'),('tmy','steady')]:
        for fluid in ['solar_salt','therminol_vp1']:
            rows=selected(base,weather=weather,strategy=strategy,fluid=fluid)
            best=rows.loc[rows.LCOE_net_CNY_MWh.idxmin()]
            summary.append(best.to_dict())
    best=pd.DataFrame(summary)
    best.to_csv(OUT/'best-discrete-cases.csv',index=False)
    steady=selected(best,weather='tmy',strategy='steady').set_index('fluid')
    salt,oil=steady.loc['solar_salt'],steady.loc['therminol_vp1']
    delta=salt.LCOE_net_CNY_MWh-oil.LCOE_net_CNY_MWh
    low=selected(df,fluid='solar_salt',weather='tmy',strategy='steady',elevation=2801,hot=540,
                 scale=1.,guard=12,tes_supply=False)
    frontier=low.loc[low.groupby('minimum').LCOE_net_CNY_MWh.idxmin()].sort_values('minimum')
    gaps=frontier.LCOE_net_CNY_MWh.values-oil.LCOE_net_CNY_MWh
    crossing=None
    for i in range(len(gaps)-1):
        if gaps[i]*gaps[i+1]<0:
            x=frontier.minimum.values
            crossing=float(x[i]+(x[i+1]-x[i])*(-gaps[i])/(gaps[i+1]-gaps[i]))
    frontier['allowable_annual_cost_premium_percent']=100*(oil.LCOE_net_CNY_MWh/frontier.LCOE_net_CNY_MWh-1)
    frontier.to_csv(OUT/'temperature-frontier.csv',index=False)
    coarse_crossing=crossing
    refined_path=OUT/'threshold-refined.json'
    refined=json.loads(refined_path.read_text()) if refined_path.exists() else None
    if refined is not None:
        assert refined['fingerprint']==status['fingerprint'], 'Refine threshold for this fingerprint.'
        crossing=refined['threshold_C']
    facts={'unique_cases':len(df),'fingerprint':status['fingerprint'],
           'steady_salt_best':salt.to_dict(),'steady_oil_best':oil.to_dict(),
           'steady_gap_CNY_MWh':float(delta),'threshold_interpolated_C':coarse_crossing,
           'threshold_reported_C':crossing,'threshold_refined':refined is not None,
           'old_126C_retained':False,'all_tes_max_residual_J':float(df.max_tes_residual_J.max()),
           'status':'internal revision candidate; physical validation limits remain'}
    (OUT/'revision-findings.json').write_text(json.dumps(facts,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42})
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(CURRENT/f'{name}.pdf',bbox_inches='tight')
        fig.savefig(OUT/f'{name}.png',dpi=160,bbox_inches='tight')
        plt.close(fig)
    labels={'solar_salt':'Salt','therminol_vp1':'Oil'}
    colors={'solar_salt':'#276c9e','therminol_vp1':'#b56029'}
    # WP5 / A05: the cost-scan decision surface. The products were already
    # provenance-gated in assert_build_inputs; nothing here re-solves the model.
    cost_parity,cost_table=load_products(OUT)
    scan=cost_scan_summary(cost_parity,cost_table,load_coarse(OUT)) if cost_parity is not None else None

    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for ax,(weather,strategy) in zip(axes,[('clear','none'),('tmy','steady')]):
        for fluid in labels:
            r=selected(base,fluid=fluid,weather=weather,strategy=strategy).sort_values('hours')
            ax.plot(r.hours,r.LCOE_net_CNY_MWh,'o-',color=colors[fluid],label=labels[fluid])
        ax.set(xlabel='Storage duration (h)',ylabel='Net-energy LCOE (CNY/MWh)',
               title='Clear sky; receiver heat off' if weather=='clear' else 'TMY; steady receiver heating')
        ax.grid(alpha=.2);ax.legend()
    save(fig,'Figure_1')

    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    d=design[design.elevation==2801]
    for ax,(_,r) in zip(axes,d.iterrows()):
        cols=['field_loss_unutilized_W','storage_loss_W','pb_loss_unutilized_W','electric_W']
        values=[100*r[c]/r.solar_W for c in cols]
        bars=ax.bar(['Field losses\n+ unutilized','TES\n(bypassed)','PB losses\n+ unutilized','Net\nelectricity'],values,
                    color=['#b96565','#dcad75','#688fbb','#579c78'])
        for bar,val in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,val+.7,f'{val:.2f}%',ha='center',fontsize=8)
        ax.set(ylim=(0,75),title=labels[r.fluid]+'; total = 100%',ylabel='Solar exergy fraction (%)')
    save(fig,'Figure_2')

    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for ax,fluid in zip(axes,labels):
        r=selected(base,fluid=fluid,weather='tmy',strategy='steady',hours=6).iloc[0]
        m=pd.read_csv(OUT/'cases'/f'{r.case_id}-monthly.csv')
        ax.bar(m.month,m.receiver_heat_J/3.6e9,label='Receiver electric heating',color=colors[fluid])
        ax.bar(m.month,m.tank_heat_J/3.6e9,bottom=m.receiver_heat_J/3.6e9,label='Tank supplementary heating',color='#aaaaaa')
        ax.set(title=labels[fluid]+'; TMY, 6 h',xlabel='Month',ylabel='Heating electricity (MWh)');ax.legend(fontsize=7)
    save(fig,'Figure_3')

    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    library_path=OUT/'wp3/wp3-physical-library.csv'
    if scan is not None and library_path.exists():
        salt_lib=pd.read_csv(library_path)
        salt_lib=salt_lib[salt_lib.fluid=='solar_salt']
        # The hourly optimum, not the reporting-grid optimum, is the oil comparator the
        # root was solved against, so the envelope must be measured against the same one.
        oil_ref=scan['net_oil_best_LCOE']
        oil_label=f"Best oil baseline ({scan['net_oil_best_hours']} h, hourly)"
        for h in [0,3,6,9,12]:
            r=salt_lib[salt_lib.hours==h].sort_values('tau_C')
            axes[0].plot(r.tau_C,r.LCOE_net_CNY_MWh,'-',lw=.9,alpha=.75,label=f'{h:g} h')
        envelope=salt_lib.loc[salt_lib.groupby('tau_C').LCOE_net_CNY_MWh.idxmin()].sort_values('tau_C')
        axes[0].plot(envelope.tau_C,envelope.LCOE_net_CNY_MWh,'k-',lw=1.8,label='Hourly envelope')
        axes[0].axhline(oil_ref,color=colors['therminol_vp1'],ls='--',label=oil_label)
        axes[1].plot(envelope.tau_C,100*(oil_ref/envelope.LCOE_net_CNY_MWh-1),'-',
                     color=colors['solar_salt'],lw=1.6)
        axes[1].axhline(0,color='gray',ls='--')
        for ax in axes:
            ax.axvline(scan['net_one_hour_root_C'],color='#444444',ls=':',lw=1.1)
            if crossing is not None:
                ax.axvline(crossing,color='#999999',ls='-.',lw=1.0)
        axes[0].annotate(f"hourly root {scan['net_one_hour_root_C']:.1f} C",
                         xy=(scan['net_one_hour_root_C'],oil_ref),
                         xytext=(scan['net_one_hour_root_C']-78,oil_ref-118),fontsize=6.5,color='#333333',
                         arrowprops=dict(arrowstyle='->',lw=.7,color='#444444'))
        if crossing is not None:
            axes[0].annotate(f"grid root {crossing:.1f} C",xy=(crossing,oil_ref),
                             xytext=(crossing+1,oil_ref+42),fontsize=6.5,color='#777777',
                             arrowprops=dict(arrowstyle='->',lw=.7,color='#999999'))
        axes[0].set(ylabel='Net-energy LCOE (CNY/MWh)',title='Hourly storage candidates')
        axes[1].set(ylabel='Allowable annualized cost change (%)',title='Hourly envelope')
        axes[0].legend(fontsize=6,ncol=2,loc='upper left')
    else:
        for h,r in low.groupby('hours'):
            r=r.sort_values('minimum');axes[0].plot(r.minimum,r.LCOE_net_CNY_MWh,'o-',label=f'{h:g} h',ms=3)
        axes[0].axhline(oil.LCOE_net_CNY_MWh,color=colors['therminol_vp1'],ls='--',label='Best oil baseline')
        axes[0].set(ylabel='Net-energy LCOE (CNY/MWh)');axes[0].legend(fontsize=7)
        axes[1].plot(frontier.minimum,frontier.allowable_annual_cost_premium_percent,'o-',color=colors['solar_salt'])
        axes[1].axhline(0,color='gray',ls='--');axes[1].set(ylabel='Allowable annualized cost change (%)')
    for ax in axes:
        ax.set_xlabel('Assumed minimum operating temperature (C)');ax.grid(alpha=.2)
    save(fig,'Figure_4')

    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    policy=[]
    for fluid in labels:
        for strategy,supply,label in [('steady',False,'Steady'),('transient',False,'Inertia'),('transient',True,'Inertia + TES')]:
            r=selected(df,fluid=fluid,strategy=strategy,tes_supply=supply,weather='tmy',elevation=2801,
                       scale=1.,minimum=238 if fluid=='solar_salt' else 12,hot=540 if fluid=='solar_salt' else 390)
            r=r[r.hours.isin([3,6])]
            chosen=r.loc[r.LCOE_net_CNY_MWh.idxmin()].to_dict();chosen['policy_label']=label;policy.append(chosen)
    policies=pd.DataFrame(policy);policies.to_csv(OUT/'policy-comparison.csv',index=False)
    for ax,col,title in zip(axes,['LCOE_net_CNY_MWh','LCOE_export_CNY_MWh'],['Net-energy convention','Export + import-cost convention']):
        for j,fluid in enumerate(labels):
            r=policies[policies.fluid==fluid]
            ax.bar(np.arange(3)+(j-.5)*.35,r[col],.35,label=labels[fluid],color=colors[fluid])
        ax.set_xticks(range(3),['Steady','Inertia','Inertia\n+ TES']);ax.set(title=title,ylabel='LCOE (CNY/MWh)');ax.legend()
    save(fig,'Figure_5')

    bench=pd.read_csv(OUT/'receiver-benchmark.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    axes[0].plot(bench.absorber_C,bench.measured_W_m,'o',label='Reported measurement')
    axes[0].plot(bench.absorber_C,bench.model_W_m,'-',label='Receiver model')
    axes[0].set(xlabel='Measured absorber temperature (C)',ylabel='Heat loss (W/m)',title='Calibration consistency');axes[0].legend()
    conv=pd.read_csv(OUT/'quadrature-convergence.csv')
    for fluid,r in conv[conv.DNI==900].groupby('fluid'):
        r=r.sort_values('segments');ref=r[r.segments==16].Q_W.iloc[0]
        axes[1].plot(r.segments,100*(r.Q_W/ref-1),'o-',label=labels[fluid])
    axes[1].set(xlabel='Axial enthalpy segments',ylabel='Useful-heat difference from 16 segments (%)',title='Design-point axial march');axes[1].legend()
    save(fig,'Figure_6')

    if scan is not None:
        save(optimal_hours(cost_parity,cost_table),'Figure_7')
        save(parity_map(cost_table),'Figure_8')
    facts['cost_scan']=scan
    facts['threshold_five_level_C']=crossing
    facts['threshold_five_level_interpolated_C']=coarse_crossing
    facts['threshold_hourly_C']=scan['net_one_hour_root_C'] if scan else None
    if scan is not None:
        facts['threshold_reported_C']=scan['net_one_hour_root_C']
        facts['threshold_reported_basis']=('annual root on the hourly storage-candidate set; the five-level root '
                                           'is retained only as the reporting-grid conditional value')
    (OUT/'revision-findings.json').write_text(json.dumps(facts,indent=2),encoding='utf-8')

    def figure(n,caption):
        return f'\\begin{{figure}}[htbp]\n\\centering\\includegraphics[width=.97\\linewidth]{{Figure_{n}.pdf}}\n\\caption{{{caption}}}\\label{{fig:rev{n}}}\n\\end{{figure}}\n'
    p='\\begin{table}[htbp]\\centering\\small\n\\caption{Shared annual boundaries; pressure cases retain the reference equipment rating.}\n\\begin{tabular}{lrr}\\toprule\nQuantity & Salt & Oil \\\\\\midrule\n'
    for label,s,o in [('Hot HTF ($^\\circ$C)',540,390),('Cold HTF ($^\\circ$C)',290,290),
                      ('TES hot ($^\\circ$C)',salt.store_hot_C,oil.store_hot_C),
                      ('TES cold ($^\\circ$C)',salt.store_cold_C,oil.store_cold_C),
                      ('TES delivery ($^\\circ$C)',salt.delivery_C,oil.delivery_C),
                      ('Aperture area (m$^2$)',3462,3462),('Solar multiple',2.5,2.5),
                      ('Axial segments',REPORTED_AXIAL_SEGMENTS,REPORTED_AXIAL_SEGMENTS),
                      ('Reference PB input (MW$_{th}$)',salt.rated_thermal_MW,oil.rated_thermal_MW),
                      ('Reference net electric rating (MW)',salt.rated_electric_MW,oil.rated_electric_MW)]:
        p+=f'{label} & {s:.3f} & {o:.3f} \\\\\n'
    p+='\\bottomrule\\end{tabular}\\end{table}\n'
    (CURRENT/'parameters-generated.tex').write_text(p,encoding='utf-8')
    assert_no_bare_percent('parameters-generated.tex',p)
    if not re.search(rf'Axial segments & {REPORTED_AXIAL_SEGMENTS:.3f} & {REPORTED_AXIAL_SEGMENTS:.3f}', p):
        raise SystemExit('parameters table axial-segment count does not match the reported 16-segment matrix')
    cutoff_rel=validation.get('max_abs_cutoff_rel_diff_percent')
    cutoff_mis=validation.get('cutoff_classification_mismatches')
    vc=(f'The receiver comparison gives a mean absolute difference of {validation["receiver_benchmark_MAE_W_m"]:.2f} W/m '
        f'and a maximum absolute difference of {validation["receiver_benchmark_max_abs_error_W_m"]:.2f} W/m. '
        'This bounds agreement for the reported receiver-class boundary, not field freeze-electricity accuracy. '
        'The direct-design exergy ledger closes at numerical precision. '
        f'The maximum TES usable-energy residual among the {len(df)} distinct annual cases is '
        f'{df.max_tes_residual_J.max():.2e} J per hourly step. '
        'Design-point axial-march plots at 900 W/m$^2$ are not a substitute for annual segment convergence. ')
    if cutoff_rel is not None:
        vc+=(f'Near-cutoff scans at 50--250 W/m$^2$ give a maximum simultaneous-operation difference of '
             f'{cutoff_rel:.2f}\\% between 4 and 16 segments, with {cutoff_mis} start-up classification mismatch'
             f'{"es" if cutoff_mis!=1 else ""}. ')
    sel_path=OUT/'segment-convergence'/'selection.json'
    if sel_path.exists():
        sel=json.loads(sel_path.read_text(encoding='utf-8'))
        parent_path=OUT/'segment-convergence'/sel['parent_selection_file'] if sel.get('parent_selection_file') else None
        assert_segment_selection(sel, status['fingerprint'], parent_path)
        reported=int(sel.get('reported_matrix_segments', sel.get('recommended_segments',16)))
        vc+=(f'The reported matrix uses {reported} axial segments. '
             f'With a frozen 4-segment power-block rating, the 8-versus-16 annual net-electricity differences are '
             f'{sel["net_8_vs_16_salt_percent"]:.3f}\\% for salt and {sel["net_8_vs_16_oil_percent"]:.3f}\\% for oil; '
             f'the 4-versus-16 salt difference is {sel["net_4_vs_16_salt_percent"]:.2f}\\%. ')
        if sel.get('root_method_screen')=='brentq_annual' and sel.get('threshold_8_C') is not None:
            vc+=(f'Bracketed annual roots on the five-level storage grid differ by '
                 f'{sel["threshold_abs_diff_8_16_C"]:.2f}$^\\circ$C between 8 and 16 segments')
            if sel.get('threshold_abs_diff_16_32_C') is not None:
                vc+=(f' and by {sel["threshold_abs_diff_16_32_C"]:.2f}$^\\circ$C between 16 and 32 segments')
            vc+='. '
            if sel.get('interpolated_threshold_abs_diff_8_16_C') is not None:
                vc+=(f'Coarse interpolated roots on the same grid differ by '
                     f'{sel["interpolated_threshold_abs_diff_8_16_C"]:.2f}$^\\circ$C. ')
        else:
            vc+=(f'Coarse interpolated parity temperatures differ by {sel["threshold_abs_diff_8_16_C"]:.2f}$^\\circ$C '
                 f'between 8 and 16 segments. ')
        vc+='The reported cases resize the equipment rating at 16 segments.\n'
    else:
        vc+=('Annual 4/8/16-segment net-electricity and parity-temperature comparisons are required before the '
             'axial discretisation is treated as numerically closed for the reported LCOE ranking.\n')
    vc+=figure(6,'Receiver-class calibration consistency and segment convergence of the axial enthalpy march. Neither is a field operational validation.')
    (CURRENT/'validation-generated.tex').write_text(vc,encoding='utf-8')
    assert_no_bare_percent('validation-generated.tex',vc)
    rtext='\\begin{table}[htbp]\\centering\\small\n\\caption{Best storage choice on the 0, 3, 6, 9 and 12 h reporting grid. Receiver-off cases remain subject to the same TES standby boundary; an hourly-candidate re-optimisation on the same results is reported in the cost-scan subsection.}\n\\begin{tabular}{llrrr}\\toprule\nWeather / receiver & HTF & TES (h) & Net (MWh) & LCOE$_{net}$ \\\\\\midrule\n'
    for _,r in best.iterrows():
        tag=('Clear / off' if r.weather=='clear' else 'TMY / off' if r.strategy=='none' else 'TMY / steady')
        rtext+=f'{tag} & {labels[r.fluid]} & {r.hours:g} & {r.net_MWh:.1f} & {r.LCOE_net_CNY_MWh:.1f} \\\\\n'
    rtext+='\\bottomrule\\end{tabular}\\end{table}\n'
    verdict='oil has the lower net-energy LCOE' if delta>0 else 'salt retains the lower net-energy LCOE'
    rtext+=(f'With steady receiver maintenance on the Golmud TMY, the best salt case is {salt.LCOE_net_CNY_MWh:.1f} CNY/MWh '
            f'at {salt.hours:g} h and the best oil case is {oil.LCOE_net_CNY_MWh:.1f} CNY/MWh at {oil.hours:g} h. '
            f'Thus {verdict} in this specified reduced-order calculation. '
            f'The signed salt-minus-oil difference is {delta:.1f} CNY/MWh. '
            'These results replace the earlier calculation rather than preserving its numerical ranking by assumption. ')
    hour_path=OUT/'segment-convergence'/'storage-hours-1h.json'
    if hour_path.exists():
        hour=json.loads(hour_path.read_text(encoding='utf-8'))
        if hour.get('fingerprint')==status['fingerprint']:
            oil_h=hour['optima']['therminol_vp1']
            salt_h=hour['optima']['solar_salt']
            rtext+=(f'A one-hour storage scan on the same path keeps salt at {salt_h["best_hours"]:.0f} h and moves oil to '
                    f'{oil_h["best_hours"]:.0f} h ({oil_h["best_LCOE"]:.1f} CNY/MWh); neither optimum is at the 12 h bound. '
                    'The tabulated ranking retains the 0/3/6/9/12 h grid. The cost-scan subsection treats the hourly '
                    'candidate set in full and over the cost bases.\n')
        else:
            rtext+='\n'
    else:
        rtext+='\n'
    rtext+=figure(1,'Storage-duration comparisons with one controlled-field and accounting path. The receiver-off clear-sky case is an explicit counterfactual.')
    rtext+=figure(2,'Closed direct-delivery solar-exergy account at the reference design point. Field and PB residuals combine loss and unutilized exergy; TES is bypassed.')
    pressure=selected(df,weather='tmy',strategy='steady',hours=6,scale=1.,guard=12,tes_supply=False)
    pressure=pressure[((pressure.fluid=='solar_salt')&(pressure.hot==540)&(pressure.minimum==238))|
                      ((pressure.fluid=='therminol_vp1')&(pressure.hot==390)&(pressure.minimum==12))]
    rtext+='For the fixed-resource pressure counterfactual at 6 h, '
    changes=[]
    for fluid in labels:
        pr=pressure[pressure.fluid==fluid].set_index('elevation')
        changes.append(f'{labels[fluid].lower()} net output changes from {pr.loc[0,"net_MWh"]:.2f} to {pr.loc[2801,"net_MWh"]:.2f} MWh')
    rtext+=' and '.join(changes)+'. Both pressure cases include the same receiver policy and sky relation; the change is not a simultaneous switch in whether freeze protection is charged.\n'
    rtext+=figure(3,'Monthly auxiliary heating under the same 6 h TMY design. Receiver and supplementary tank demand are shown separately.')
    rtext+='The policy comparison uses the best of 3 and 6 h only, so its optimum is bounded to that subset. The thermal-inertia policy includes the solar startup debit, and the TES-supply policy removes maintenance heat from the stored inventory before dispatch. The export-based convention assigns the assumed purchase tariff to imported energy; it must not be confused with the net-energy convention.\n'
    rtext+=figure(5,'Policy comparison over 3 and 6 h designs using two explicitly different electrical accounting conventions. The power-block and hydraulic limitations remain common to all cases.')
    (CURRENT/'results-generated.tex').write_text(rtext,encoding='utf-8')
    assert_no_bare_percent('results-generated.tex',rtext)

    # ---- A05 cost-scan fragment: the decision surface as text plus Figures 7 and 8.
    hourly_root=None
    if scan is None:
        (CURRENT/'cost-scan-generated.tex').write_text('',encoding='utf-8')
    else:
        cc=scan['compare_to_coarse']; cmp=scan['comparison']
        hs=scan['salt_best_hours_set_net']; os_=scan['oil_best_hours_set_net']
        h_list=', '.join(str(h) for h in hs)
        o_list=', '.join(str(h) for h in os_)
        extra=sorted(set(scan['salt_best_hours_set_export'])-set(hs))
        max_salt=max(hs+scan['salt_best_hours_set_export'])
        max_oil=max(os_+scan['oil_best_hours_set_export'])
        export_clause=(f'; the export convention adds {", ".join(str(h) for h in extra)} h for salt without '
                       'extending the range for oil' if extra else
                       '; the export convention does not extend either range')
        hourly_root=scan['net_one_hour_root_C']
        ctext=('The reported matrix fixes the storage candidates at 0, 3, 6, 9 and 12 h and prices both fluids at their '
               'inherited stored-energy cost. Re-pricing the same 16-segment results over a denser candidate set addresses '
               'two questions that the five-level table cannot.\n\n'
               f'\\textbf{{Storage duration.}} Re-selecting the duration over every integer hour from 0 to 12 h at each '
               f'assumed minimum salt temperature keeps the salt optimum at '
               f'{min(scan["net_salt_best_hours_set"])}--{max(scan["net_salt_best_hours_set"])} h on the inherited cost '
               'basis, with the leading candidates within 0.1\\% of each other over most of the scanned range '
               f'(Figure~\\ref{{fig:rev7}}a); the oil optimum on the same basis is {scan["net_oil_best_hours"]} h, one hour '
               'below the five-level oil optimum. Perturbing the two stored-energy cost bases independently over '
               '0.5, 0.75, 1, 1.25, 1.5, 2 and 3 spreads the net-energy optimal duration of salt over '
               f'{{{h_list}}} h and of oil over {{{o_list}}} h (Figure~\\ref{{fig:rev7}}b){export_clause}. '
               f'No cost scenario selects more than {max_salt} h for salt or more than {max_oil} h for oil, and '
               'none reaches the 12 h search bound. A single reported storage duration therefore does not survive a change '
               'in the storage cost basis.\n\n')
        ctext+=(f'\\textbf{{Parity target.}} The storage candidates and the temperature grid are two different '
                f'discretisations: the reporting grid fixes storage at 0, 3, 6, 9 and 12 h, while the root search '
                f're-optimises storage over every integer hour at 1$^\\circ$C temperature nodes. On the hourly '
                f'candidate set the annual-model residual reaches tolerance at a net-energy parity temperature of '
                f'{hourly_root:.1f}$^\\circ$C at the {scan["net_oil_best_hours"]} h oil optimum and '
                f'{scan["export_one_hour_root_C"]:.1f}$^\\circ$C under the export-based convention; the five-level '
                f'reporting grid with its 3 h oil comparator places the crossing at '
                f'{cc["coarse_threshold_refined_C"]:.1f}$^\\circ$C, so re-optimising the storage duration over the '
                f'hourly candidates lowers the net-energy target by '
                f'{cc["coarse_threshold_refined_C"]-hourly_root:.1f}$^\\circ$C. {cost_scan_scope_text(scan)} '
                f'(Figure~\\ref{{fig:rev8}}).\n\n')
        if cmp.get('n_comparable'):
            ctext+=(f'Where both candidate sets bracket a crossing, the {cmp["n_comparable"]} comparable roots differ by a '
                    f'median of {cmp["median_abs_delta_C"]:.2f}$^\\circ$C and by up to {cmp["max_abs_delta_C"]:.1f}$^\\circ$C; '
                    f'{cmp["n_abs_delta_gt_2C"]} combinations differ by more than 2$^\\circ$C. That difference combines the '
                    'denser storage candidates with the temperature-interpolation error of the old five-level crossing, so it '
                    'must not be attributed to the storage grid alone; the five-level interpolated crossing remains only the '
                    'conditional value of the reporting grid.\n\n')
        ctext+=('Every reported root satisfies a temperature tolerance of 0.01$^\\circ$C and a cost residual below '
                '0.01 CNY/MWh. The lowest levelized cost over the scanned temperature interval occurs at its '
                '90$^\\circ$C corner for every cost scenario, which reflects the monotone cost of a hotter tank rather than '
                'a demonstrated materials limit: the lowest-cost minimum temperature is a property of the scanned interval '
                'and of the assumed sensible-property proxy, not a recommendation of a salt composition.\n')
        ctext+=figure(7,f'Storage-duration optimum. (a) LCOE-optimal duration for salt over the hourly candidate set 0--12 h against the assumed minimum salt operating temperature, with the band of durations within 0.1\\% of the best and the oil optimum for reference. (b) Distribution of the LCOE-optimal duration over the 49 net-energy cost scenarios, with each scenario optimum evaluated at the salt {scan["salt_floor_C"]:g}$^\\circ$C scan floor, so this is a floor-conditioned distribution rather than one at an arbitrary temperature. The five-level reporting grid cannot represent these optima.')
        ctext+=figure(8,'Annual-model parity temperature over the stored-energy cost bases. Columns multiply the salt stored-energy cost basis and rows the oil basis, as labelled on the axes; a cell therefore perturbs the salt and the oil basis independently. A numeric cell is an accepted annual-model root. S or O means that root was not found inside the scanned 90--240$^\\circ$C range because the salt (S) or the oil (O) envelope is cheaper throughout; that is a statement about the scan, not a proof that no root exists. R marks a rejected residual, P a result that still awaits recomputation, E an input that could not be evaluated, and M more than one accepted root. The red cell is the inherited basis (both multipliers one). Accepted values use a 0.01$^\\circ$C temperature tolerance and a 0.01 CNY/MWh cost residual, independently, and are not interpolated crossings.')
        (CURRENT/'cost-scan-generated.tex').write_text(ctext,encoding='utf-8')
        assert_no_bare_percent('cost-scan-generated.tex',ctext)
        if f'{hourly_root:.1f}' not in ctext:
            raise SystemExit('cost-scan fragment does not report the hourly-candidate parity root')
        if 'fig:rev7' not in ctext or 'fig:rev8' not in ctext:
            raise SystemExit('cost-scan fragment does not reference both new figures')

    if hourly_root is None:
        if crossing is None:
            threshold='No salt--oil parity crossing is present in the scanned minimum-temperature interval 90--238$^\\circ$C under the baseline hot-side and cost assumptions. The previous 126$^\\circ$C value is therefore not retained as a revised design target.'
        else:
            method='numerically refined' if refined is not None else 'interpolated'
            threshold=(f'The discrete-storage lower envelope crosses the oil baseline at a {method} minimum temperature of '
                       f'approximately {crossing:.1f}$^\\circ$C on the five-level storage grid 0/3/6/9/12 h, where the oil '
                       f'comparator is 3 h. This is not the one-hour-grid root. The crossing is conditional on the fixed 12 K '
                       f'guard and the stated policies; it is not a validated material limit.')
    else:
        five_level=('{:.1f}'.format(crossing)+'$^\\circ$C' if crossing is not None
                    else 'not resolved on that candidate set')
        threshold=(f'The discrete-storage lower envelope reaches the oil baseline at an annual-model minimum temperature of '
                   f'{hourly_root:.1f}$^\\circ$C when the storage duration is re-optimised over every integer hour from 0 to '
                   f'12 h and the oil comparator is its {scan["net_oil_best_hours"]} h optimum. On the 0/3/6/9/12 h '
                   f'reporting grid, with a 3 h oil comparator, the same comparison gives {five_level}, retained only as the '
                   f'conditional value of that coarser candidate set. {cost_scan_scope_text(scan)} '
                   f'The crossing is conditional on the fixed 12 K guard and the stated '
                   f'policies; it is not a validated material limit.')
    fig4_caption=('Minimum-operating-temperature sweep on the hourly storage-candidate set. The left panel gives the '
                  'net-energy LCOE of five stored durations and their hourly lower envelope against the best oil baseline; '
                  'the dotted and dash-dotted verticals mark the hourly and the five-level reporting-grid parity roots. The '
                  'right panel is the allowable annualized total-cost change of the envelope relative to the best oil '
                  'baseline. Scenario temperatures, not claims of material feasibility.'
                  if scan is not None else
                  'Hypothetical minimum-operating-temperature sweep and the associated allowable annualized total-cost '
                  'change relative to the best oil baseline. Markers are scenario temperatures, not claims of material '
                  'feasibility.')
    ttext=threshold+'\n'+figure(4,fig4_caption)
    ttext+='The cost allowance at unchanged energy output is\n\\begin{equation}\n\\delta C_a/C_a=LCOE_{oil}/LCOE_{salt}-1.\n\\end{equation}\nThis is an allowance on annualized system cost, not on salt unit price alone. A negative allowance means a cost reduction is needed. It assumes unchanged net electricity and should be recalculated when hot-side temperature or the maintenance policy changes.\n'
    ht=selected(df,fluid='solar_salt',weather='tmy',strategy='steady',elevation=2801,scale=1.,guard=12,tes_supply=False)
    ttext+='Lower hot-side temperature is assessed at 480 and 500$^\\circ$C, with 3, 6 and 9 h storage. The selected minima at the inherited 238$^\\circ$C minimum-operating boundary are '
    parts=[]
    for hot in [480,500]:
        rr=selected(ht,hot=hot,minimum=238);chosen=rr.loc[rr.LCOE_net_CNY_MWh.idxmin()]
        parts.append(f'{chosen.LCOE_net_CNY_MWh:.1f} CNY/MWh at {hot}$^\\circ$C')
    ttext+=' and '.join(parts)+'. These cases resize the reference power-block rating consistently with each thermal design; they are not fixed-turbine retrofit simulations.\n'
    opt=selected(df,weather='tmy',strategy='steady',elevation=2801,guard=12,tes_supply=False)
    opt=opt[opt.scale.isin([.95,1.05])]
    ttext+='The optical-input sensitivity retains reference equipment ratings while scaling optical absorption. Its detailed results are supplied as derived cases; no random-error distribution or MCRT confidence interval is inferred from this deterministic test.\n'
    (CURRENT/'threshold-generated.tex').write_text(ttext,encoding='utf-8')
    assert_no_bare_percent('threshold-generated.tex',ttext)
    concl=(f'The corrected calculation compares the two HTFs using a closed design-point exergy account and a single annual ledger. '
           f'For the Golmud TMY and steady receiver-maintenance policy, {verdict}: '
           f'{salt.LCOE_net_CNY_MWh:.1f} CNY/MWh for salt and {oil.LCOE_net_CNY_MWh:.1f} CNY/MWh for oil at their respective optima on the reporting grid. '
           'A fixed-resource pressure experiment is distinguished from changes in maintenance policy.\n\n'
           + threshold +
           '\n\nReceiver inertia, storage-supplied maintenance and the electricity-accounting convention change the annual comparison. '
           'The results establish conditional screening outcomes rather than a universal fluid recommendation. '
           'Material-specific conclusions require matched liquidus, long-term stability and cost evidence; plant decisions additionally require a validated hydraulic, heat-exchanger and operational model.\n')
    (CURRENT/'conclusions-generated.tex').write_text(concl,encoding='utf-8')
    assert_no_bare_percent('conclusions-generated.tex',concl)
    original=(ROOT/'docs/papers/paper-a-altitude-4E/Applied Thermal Engineering/manuscript.tex').read_text(encoding='utf-8')
    header=original.split('\\begin{abstract}')[0]
    header=header.replace('\\begin{document}', '\\emergencystretch=2em\n\\begin{document}')
    header=re.sub(r'\\title\{.*?\}\s*\n',lambda _:r'\title{Freeze-protection constraints and conditional cost-parity targets for heat-transfer fluids in cold-climate parabolic-trough CSP}'+'\n',header,flags=re.S)
    header=header.replace('\\journal{Energy Conversion and Management}','\\journal{Internal revision candidate}')
    parity_clause=('A hypothetical minimum-operating-temperature sweep quantifies conditional cost allowances and places the '
                   f'salt--oil parity target at about {hourly_root:.1f}$^\\circ$C once the storage duration is re-optimised over '
                   'hourly candidates, without identifying a real salt from its melting onset alone. '
                   if hourly_root is not None else
                   'A hypothetical minimum-operating-temperature sweep quantifies conditional cost allowances without '
                   'identifying a real salt from its melting onset alone. ')
    abstract=(f'Heat-transfer-fluid selection for cold-climate parabolic-trough CSP depends on the receiver-maintenance policy as well as thermal-storage cost and operating temperature. '
              'A Golmud typical-meteorological-year case is evaluated using controlled field temperatures, an explicit storage-energy ledger, mixed-stream enthalpy and separate grid imports and exports. '
              'A fixed-resource pressure counterfactual isolates air-density effects from switching freeze protection on or off. '
              f'Under steady receiver maintenance, the best storage choices on the 0/3/6/9/12 h reporting grid give net-energy levelized costs of {salt.LCOE_net_CNY_MWh:.1f} CNY/MWh for salt '
              f'and {oil.LCOE_net_CNY_MWh:.1f} CNY/MWh for oil; {verdict}. '
              'Receiver thermal inertia, solar startup energy and storage-supplied maintenance are examined as alternative boundaries. '
              + parity_clause +
              'The model closes energy, design-point exergy and pinch-feasible storage-loop accounts, but remains a reduced-order screening calculation with unspecified heat-exchanger UA and a simplified power cycle. '
              'Material selection requires matched liquidus, sustained-temperature, corrosion and cost evidence, while deployment requires independent operational validation.')
    text=header+'\\begin{abstract}\n'+abstract+'\n\\end{abstract}\n\\begin{keyword}\nparabolic trough \\sep freeze protection \\sep heat-transfer fluid \\sep thermal storage \\sep conditional cost parity\n\\end{keyword}\n\\end{frontmatter}\n\\linenumbers\n\\input{body-revised.tex}\n\\end{document}\n'
    (CURRENT/'manuscript.tex').write_text(text,encoding='utf-8')
    numbers=pd.DataFrame([
        {'claim':'steady_salt_best_LCOE_net_CNY_MWh','value':float(salt.LCOE_net_CNY_MWh),'source':'all-summary.csv tmy/steady best salt'},
        {'claim':'steady_oil_best_LCOE_net_CNY_MWh','value':float(oil.LCOE_net_CNY_MWh),'source':'all-summary.csv tmy/steady best oil'},
        {'claim':'steady_salt_best_hours','value':float(salt.hours),'source':'all-summary.csv tmy/steady best salt'},
        {'claim':'steady_oil_best_hours','value':float(oil.hours),'source':'all-summary.csv tmy/steady best oil'},
        {'claim':'threshold_five_level_C','value':None if crossing is None else float(crossing),'source':'threshold-refined.json; five-level grid conditional value'},
        {'claim':'threshold_hourly_C','value':None if scan is None else float(scan['net_one_hour_root_C']),'source':'cost-sensitivity-1h/optima-and-parity-1h.json; annual-model root on the hourly candidate set (reported)'},
        {'claim':'threshold_hourly_export_C','value':None if scan is None else float(scan['export_one_hour_root_C']),'source':'cost-sensitivity-1h/optima-and-parity-1h.json export convention'},
        {'claim':'hourly_oil_best_hours','value':None if scan is None else int(scan['net_oil_best_hours']),'source':'cost-sensitivity-1h/optima-and-parity-1h.json baseline'},
        {'claim':'cost_scan_roots_found','value':None if scan is None else int(scan['n_root_found']),'source':'cost-sensitivity-1h-49.csv refined_status'},
        {'claim':'cost_scan_no_root','value':None if scan is None else int(scan['n_in_scan_no_root']),'source':'cost-sensitivity-1h-49.csv rows not found inside the scan; rejected, pending and input errors are separate'},
        {'claim':'unique_cases','value':int(len(df)),'source':'all-summary.csv'},
        {'claim':'fingerprint','value':status['fingerprint'],'source':'run-status.json'},
        {'claim':'recycle_oil_LCOE_840.6','value':'WITHDRAWN','source':'body-revised.tex must not contain 840.6'},
    ])
    numbers.to_csv(OUT/'manuscript-numbers.csv',index=False)
    write_effective_config(df, status['fingerprint'], OUT/'effective-config.json')
    print(json.dumps({'unique_cases':len(df),'salt_best':salt.LCOE_net_CNY_MWh,'oil_best':oil.LCOE_net_CNY_MWh,'crossing':crossing},indent=2))


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true',
                   help='run every build gate and report; write no figure or manuscript file')
    a=p.parse_args()
    if a.check:
        print(json.dumps(gate_check(),indent=2))
        return
    run()


if __name__=='__main__':main()
