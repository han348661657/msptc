"""Numerical acceptance and bounded receiver benchmark for revised Paper A."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from msptc.io import load_config
from msptc.htf import SolarSalt,TherminolVP1
from msptc.powerblock import PowerBlock
from msptc.receiver import hce_steady,make_ptr70_geom
from msptc.paper_a_revision import (ControlledField,ReceiverStandby,direct_exergy,
    enthalpy,storage_boundaries,charge_heat,discharge_masses,storable_enthalpy_fraction,annual)
from scripts.run_paper_a_revision import fingerprint

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/paper_a_revision'


def run():
    OUT.mkdir(exist_ok=True)
    cfg=load_config(str(ROOT/'config/default.json'))
    design=[]; convergence=[]; cooling=[]
    for fluid,hot in [('solar_salt',540),('therminol_vp1',390)]:
        for elevation in [0,2801]:
            f=ControlledField(cfg,fluid,hot,elevation)
            point=f.point(900,0,25,3)
            power=PowerBlock(cfg).electric_power(hot,point.Q_W).P_elec_W
            x=direct_exergy(900*3462,point.Q_W,f.htf,290,hot,power,25)
            design.append({'fluid':fluid,'elevation':elevation,'mdot':point.mdot,'hot_C':hot,
                           'useful_W':point.Q_W,'loss_W':point.loss_W,'absorbed_W':point.absorbed_W,
                           'efficiency':power/(900*3462),**x})
        for dni in [150,300,900]:
            for segments in [1,2,4,8,16]:
                f=ControlledField(cfg,fluid,hot,2801,segments=segments)
                p=f.point(dni,0,25,3)
                convergence.append({'fluid':fluid,'DNI':dni,'segments':segments,'Q_W':p.Q_W,'mdot':p.mdot})
        for hours in [1,4,8,12]:
            for substep in [600,300,60]:
                f=ControlledField(cfg,fluid,hot,2801)
                transient=ReceiverStandby(f,f.htf.freeze_point_C,strategy='transient',substep_s=substep)
                before=transient.energy(transient.temperature)
                _,heat,start,loss=transient.step(-10,3,hours*3600,0)
                after=transient.energy(transient.temperature)
                cooling.append({'fluid':fluid,'hours':hours,'substep_s':substep,'temperature_C':transient.temperature,
                                'heat_kWh':heat/3.6e6,'loss_kWh':loss/3.6e6,'residual_J':after-before-heat+loss})
    pd.DataFrame(design).to_csv(OUT/'design-exergy.csv',index=False)
    pd.DataFrame(convergence).to_csv(OUT/'quadrature-convergence.csv',index=False)
    pd.DataFrame(cooling).to_csv(OUT/'standby-convergence.csv',index=False)
    axial=[]
    for fluid,hot in [('solar_salt',540),('therminol_vp1',390)]:
        for dni in [150,300,900]:
            f=ControlledField(cfg,fluid,hot,2801)
            p=f.point(dni,0,25,3)
            dh=p.mdot*enthalpy(f.htf,p.T_out_C,f.cold) if p.mdot else 0.0
            axial.append({'fluid':fluid,'DNI':dni,'operating':p.operating,'T_out_C':p.T_out_C,
                          'Q_W':p.Q_W,'mdot_dh_W':dh,'enthalpy_residual_W':p.Q_W-dh,
                          'energy_residual_W':p.Q_W+p.loss_W+p.spill_W-p.absorbed_W})
    pd.DataFrame(axial).to_csv(OUT/'axial-transport.csv',index=False)
    oil=TherminolVP1()
    closed=storage_boundaries(390,290,cfg['storage']['dT_approach_C'],True)
    legacy_discharge_cold=275-290
    frac=storable_enthalpy_fraction(oil,390,290,closed)
    q_tes,unstored=charge_heat(oil,1e9,390,290,closed)
    m_oil_delivered,m_salt_delivered=discharge_masses(oil,1e9,closed)
    m_oil_excess,m_salt_excess=discharge_masses(oil,q_tes,closed)
    hx={'store_hot_C':closed.store_hot_C,'store_cold_C':closed.store_cold_C,
        'delivery_C':closed.delivery_C,'charge_return_C':closed.charge_return_C,
        'charge_hot_pinch_K':closed.charge_hot_pinch_K,'charge_cold_pinch_K':closed.charge_cold_pinch_K,
        'discharge_hot_pinch_K':closed.discharge_hot_pinch_K,'discharge_cold_pinch_K':closed.discharge_cold_pinch_K,
        'legacy_375_275_360_discharge_cold_pinch_K':legacy_discharge_cold,
        'min_closed_pinch_K':min(closed.pinches()),
        'storable_enthalpy_fraction':frac,'hx_unstored_fraction':unstored/1e9,
        'discharge_oil_kg_per_GJ_delivered':m_oil_delivered,
        'discharge_salt_kg_per_GJ_delivered':m_salt_delivered,
        'discharge_oil_kg_per_GJ_field_excess':m_oil_excess,
        'discharge_salt_kg_per_GJ_field_excess':m_salt_excess}
    (OUT/'hx-network.json').write_text(json.dumps(hx,indent=2),encoding='utf-8')
    # NREL/TP-550-45633 Table 3, receiver #1. Temperatures are measured absorber values.
    # The geometry/emittance were calibrated to this receiver class: this is consistency,
    # not independent out-of-sample validation. Omitted support losses matter, especially at low T.
    measured=[(100,23,15),(153,23,23),(213,23,43),(246,23,59),(317,24,113),
              (346,24,141),(390,24,204),(418,24,257),(453,24,333),(458,24,348),(506,24,495)]
    proxy=SolarSalt();proxy.T_min_C=0;proxy.T_max_C=700
    benchmark=[]
    for absorber,ambient,observed in measured:
        def solve(T):
            return hce_steady(T,.5,0,ambient,.1,make_ptr70_geom(),proxy,sky_offset_K=0)
        T=brentq(lambda t:solve(t).T_abs_C-absorber,absorber,absorber+100)
        r=solve(T)
        benchmark.append({'absorber_C':absorber,'ambient_C':ambient,'measured_W_m':observed,
                          'model_W_m':r.q_loss_per_m,'error_W_m':r.q_loss_per_m-observed,
                          'error_percent':100*(r.q_loss_per_m/observed-1),'solver_residual_W_m':r.residual_W_per_m})
    pd.DataFrame(benchmark).to_csv(OUT/'receiver-benchmark.csv',index=False)
    cutoff=[]
    for fluid,hot in [('solar_salt',540),('therminol_vp1',390)]:
        for dni in range(50,251,10):
            flags={}
            for segments in (4,8,16):
                f=ControlledField(cfg,fluid,hot,2801,segments=segments)
                p=f.point(dni,0,25,3)
                flags[segments]={'operating':p.operating,'Q_W':p.Q_W}
            cutoff.append({'fluid':fluid,'DNI':dni,
                           'operating_4':flags[4]['operating'],'operating_8':flags[8]['operating'],
                           'operating_16':flags[16]['operating'],
                           'Q4_W':flags[4]['Q_W'],'Q16_W':flags[16]['Q_W'],
                           'classification_mismatch':flags[4]['operating']!=flags[16]['operating'],
                           'rel_diff_4_vs_16':None if not (flags[4]['operating'] and flags[16]['operating'] and flags[16]['Q_W']!=0)
                           else 100*(flags[4]['Q_W']/flags[16]['Q_W']-1)})
    pd.DataFrame(cutoff).to_csv(OUT/'cutoff-convergence.csv',index=False)
    inventory=None
    wrap=None
    wraps=[]
    summary_path=OUT/'all-summary.csv'
    if summary_path.exists():
        df=pd.read_csv(summary_path)
        inventory={'max_abs_tes_inventory_gap_MWhth':float(df.tes_inventory_gap_MWhth.abs().max())
                   if 'tes_inventory_gap_MWhth' in df else float(df.inventory_gap_MWhth.abs().max()),
                   'max_abs_receiver_inventory_gap_MWhth':float(df.receiver_inventory_gap_MWhth.abs().max())
                   if 'receiver_inventory_gap_MWhth' in df else None,
                   'max_abs_system_inventory_gap_MWhth':float(df.system_inventory_gap_MWhth.abs().max())
                   if 'system_inventory_gap_MWhth' in df else None,
                   'max_tes_residual_J':float(df.max_tes_residual_J.max()) if 'max_tes_residual_J' in df else None}
        weather_path=ROOT/'data/CHN_QH_GEERMU_TMY3.csv'
        if weather_path.exists() and (OUT/'provenance.json').exists():
            from msptc.weather import load_tmy3
            from scripts.run_paper_a_revision import field_series
            prov=json.loads((OUT/'provenance.json').read_text(encoding='utf-8'))
            current_fp=fingerprint(str(weather_path))
            if prov.get('fingerprint') != current_fp:
                raise SystemExit('provenance fingerprint does not match current model/weather inputs')
            tmy=load_tmy3(str(weather_path));site={**cfg['site'],**tmy.site}
            records=[(r.dt_utc,r.dni,r.t_amb_C,r.wind) for r in tmy.records]
            for fluid,hot,minimum in [('solar_salt',540,238),('therminol_vp1',390,12)]:
                field=ControlledField(cfg,fluid,hot,2801)
                weather=field_series(field,records,site,OUT/'field-cache'/f'validate-wrap-{fluid}-{current_fp[:12]}.npz')
                rating=field.point(900,0,25,3).Q_W/2.5
                # A07: the wrap must also hold when TES is allowed to carry freeze
                # protection (tes_supply=True), because that path draws the tank down
                # overnight and changes the year-end inventory the continuation restores.
                for tes_supply in (False,True):
                    for hours in (3,6):
                        y1,_=annual(cfg,field,weather,site,hours,'transient',minimum,12,tes_supply,False,rating)
                        y2,_=annual(cfg,field,weather,site,hours,'transient',minimum,12,tes_supply,False,rating,
                                    initial_E_J=y1['end_inventory_MWhth']*3.6e9,
                                    initial_receiver_C=y1['end_receiver_C'])
                        wraps.append({'fluid':fluid,'hours':hours,'tes_supply':tes_supply,
                                      'year1_end_receiver_C':y1['end_receiver_C'],
                                      'year2_start_receiver_C':y2['start_receiver_C'],
                                      'year1_receiver_gap_MWhth':y1['receiver_inventory_gap_MWhth'],
                                      'year2_receiver_gap_MWhth':y2['receiver_inventory_gap_MWhth'],
                                      'year1_tes_gap_MWhth':y1['tes_inventory_gap_MWhth'],
                                      'year2_tes_gap_MWhth':y2['tes_inventory_gap_MWhth'],
                                      'year1_LCOE':y1['LCOE_net_CNY_MWh'],'year2_LCOE':y2['LCOE_net_CNY_MWh'],
                                      'LCOE_change':y2['LCOE_net_CNY_MWh']-y1['LCOE_net_CNY_MWh']})
            baseline=[w for w in wraps if w['fluid']=='solar_salt' and w['hours']==3 and not w['tes_supply']]
            wrap=baseline[0] if baseline else (wraps[0] if wraps else None)
            wrap={'cases':wraps,'n_cases':len(wraps),
                  'tes_supply_covered':sorted({bool(w['tes_supply']) for w in wraps}),
                  'not_full_system_periodic_closure':True,
                  **({} if wrap is None else {k:wrap[k] for k in wrap if k not in ['fluid','hours','tes_supply']})}
    operating_rel=[c['rel_diff_4_vs_16'] for c in cutoff if c['rel_diff_4_vs_16'] is not None]
    mismatches=sum(1 for c in cutoff if c['classification_mismatch'])
    model_fp=fingerprint(str(ROOT/'data/CHN_QH_GEERMU_TMY3.csv')) if (ROOT/'data/CHN_QH_GEERMU_TMY3.csv').exists() else None
    summary={'model_fingerprint':model_fp,
             'validate_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'max_exergy_residual_W':max(abs(d['residual_W']) for d in design),
             'receiver_benchmark_MAE_W_m':float(np.mean([abs(b['error_W_m']) for b in benchmark])),
             'receiver_benchmark_max_abs_error_W_m':max(abs(b['error_W_m']) for b in benchmark),
             'receiver_benchmark_is_independent':False,
             'max_cooling_residual_J':max(abs(c['residual_J']) for c in cooling),
             'max_axial_enthalpy_residual_W':max(abs(a['enthalpy_residual_W']) for a in axial if a['operating']),
             'max_axial_energy_residual_W':max(abs(a['energy_residual_W']) for a in axial if a['operating']),
             'max_abs_cutoff_rel_diff_percent':max(abs(x) for x in operating_rel) if operating_rel else None,
             'cutoff_classification_mismatches':mismatches,
             'shutoff_energy_identity_not_required':True,
             'hx_network':hx,'inventory_from_annual':inventory,'receiver_wrap_year':wrap,
             'limitations':['emittance calibration shared with receiver benchmark',
                            'axial marching is a segmented enthalpy ODE, not a plant-measured temperature profile',
                            'default field inlet is not recoupled; unstored enthalpy is explicit; recycle is excluded from the reported matrix until annual control-volume-accepted results exist',
                            'TES year-end inventory is not the receiver inventory',
                            'year-wrap continuation restores receiver and TES inventory across a repeated TMY year for tes_supply in {False,True}; it is a two-year repeat at fixed rating, not a converged multi-year system-periodic fixed point, and it does not re-optimise dispatch',
                            'no field freeze-electricity measurements; HX UA and pressure drop are not designed']}
    (OUT/'validation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':run()
