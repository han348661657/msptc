"""Independent PySAM.TroughPhysical validation against msptc on Golmud TMY.

Two-step execution (because PySAM lives in /Users/henry/venvs/pysam without scipy,
while msptc runs in /Users/henry/miniconda3/bin/python3):
  1) /Users/henry/venvs/pysam/bin/python scripts/run_paper_a_r1_p3_pysam.py --run-pysam
  2) /Users/henry/miniconda3/bin/python3 -m scripts.run_paper_a_r1_p3_pysam --compare

Outputs in results/paper_a_energies_r1/p3_validation_lit/:
  - golmud_sam.csv
  - pysam_raw.json
  - pysam_validation.json
  - pysam_comparison_table.csv
"""
import argparse
import csv
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
TMY_SRC = ROOT / 'data/CHN_QH_GEERMU_TMY3.csv'
OUT_DIR = ROOT / 'results/paper_a_energies_r1/p3_validation_lit'
SAM_WEATHER = OUT_DIR / 'golmud_sam.csv'
RAW_JSON = OUT_DIR / 'pysam_raw.json'
VAL_JSON = OUT_DIR / 'pysam_validation.json'
CMP_CSV = OUT_DIR / 'pysam_comparison_table.csv'


def convert_tmy3_to_sam_csv(src: Path = TMY_SRC, dst: Path = SAM_WEATHER) -> dict:
    """Convert Golmud TMY3 (Hour 1..24 LST end-of-interval) to SAM CSV (Hour 0..23, Min 30)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.reader(f))
    labels, values, header = rows[0], rows[1], rows[2]
    idx = {c: header.index(c) for c in header}

    out_rows = [
        ['Source', 'Location ID', 'City', 'State', 'Country', 'Latitude', 'Longitude', 'Time Zone', 'Elevation'],
        [
            values[labels.index('Source')],
            values[labels.index('Location ID')] or 'GeErMu',
            values[labels.index('City')],
            values[labels.index('State')],
            values[labels.index('Country')],
            values[labels.index('Latitude')],
            values[labels.index('Longitude')],
            values[labels.index('Time Zone')],
            values[labels.index('Elevation')],
        ],
        ['Year', 'Month', 'Day', 'Hour', 'Minute', 'GHI', 'DNI', 'DHI', 'Tdry', 'Twet', 'RH', 'Pres', 'Wspd', 'Wdir', 'Albedo'],
    ]
    dni_sum_wh = 0.0
    n_rows = 0
    for r in rows[3:]:
        if not any(c.strip() for c in r):
            continue
        h = int(float(r[idx['Hour']]))
        if h == 0:
            h = 24
        alb = float(r[idx['Albedo']])
        if alb <= 0.0:
            alb = 0.20
        dni = float(r[idx['DNI']])
        dni_sum_wh += max(0.0, dni)
        n_rows += 1
        out_rows.append([
            r[idx['Year']], r[idx['Month']], r[idx['Day']], str(h - 1), '30',
            r[idx['GHI']], r[idx['DNI']], r[idx['DHI']], r[idx['Tdry']], r[idx['Twet']],
            r[idx['RH']], r[idx['Pres']], r[idx['Wspd']], r[idx['Wdir']], f'{alb:.2f}',
        ])
    with dst.open('w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(out_rows)
    return {
        'n_rows': n_rows,
        'annual_dni_kWh_m2': dni_sum_wh / 1000.0,
        'lat_deg': float(out_rows[1][5]),
        'lon_deg': float(out_rows[1][6]),
        'tz_hours': float(out_rows[1][7]),
        'elev_m': float(out_rows[1][8]),
    }


def _seq_sum(val) -> float:
    if isinstance(val, (tuple, list)):
        return float(sum(val))
    return float(val)


def run_pysam_cases() -> dict:
    """Run matched PySAM.TroughPhysical cases on Golmud SAM CSV."""
    import PySAM.TroughPhysical as tp

    meta = convert_tmy3_to_sam_csv()

    def run_one(name: str, fluid_id: int, t_out: float, t_fp: float, tshours: float,
                eta_ref: float, hot_htr: float, row_dist: float,
                ideal_hce: bool) -> dict:
        t0 = time.perf_counter()
        m = tp.default('PhysicalTroughSingleOwner')
        m.Weather.file_name = 'results/paper_a_energies_r1/p3_validation_lit/golmud_sam.csv'
        m.SolarField.Fluid = fluid_id
        m.TES.store_fluid = 18  # Solar Salt (60% NaNO3 / 40% KNO3)
        m.SolarField.T_loop_in_des = 290.0
        m.SolarField.T_loop_out = t_out
        m.SolarField.T_fp = t_fp
        m.SolarField.I_bn_des = 900.0
        m.Controller.use_solar_mult_or_aperture_area = 0
        m.Controller.specified_solar_multiple = 2.5
        m.Powerblock.P_ref = 50.0
        m.Powerblock.eta_ref = eta_ref
        m.Powerblock.CT = 2  # air-cooled condenser
        m.TES.tshours = tshours
        m.TES.cold_tank_Thtr = 250.0
        m.TES.hot_tank_Thtr = hot_htr
        if fluid_id == 18:
            m.Controller.T_tank_hot_inlet_min = 400.0
            m.TES.tes_pb_T_charge_min = 381.0
        else:
            m.Controller.T_tank_hot_inlet_min = 360.0
            m.TES.tes_pb_T_charge_min = 350.0

        # Match EuroTrough + Schott PTR70 geometry and optical factors from config/default.json
        m.SolarField.W_aperture = (5.77,) * 4
        m.SolarField.L_SCA = (150.0,) * 4
        m.SolarField.ColperSCA = (12.0,) * 4
        m.SolarField.L_aperture = (12.5,) * 4
        m.SolarField.A_aperture = (865.5,) * 4
        m.SolarField.Ave_Focal_Length = (1.71,) * 4
        m.SolarField.Distance_SCA = (0.0,) * 4
        m.Controller.trough_loop_control = (4.0, 1.0, 1.0, 4.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0)
        m.SolarField.Rho_mirror_clean = (0.935,) * 4
        m.SolarField.GeomEffects = (0.92,) * 4
        m.SolarField.TrackingError = (1.0,) * 4
        m.SolarField.Error = (1.0,) * 4
        m.SolarField.Dirt_mirror = (0.95,) * 4
        m.SolarField.Dirt_HCE = ((1.0,) * 4,) * 4
        m.SolarField.Tau_envelope = ((0.96,) * 4,) * 4
        m.SolarField.alpha_abs = ((0.955,) * 4,) * 4
        m.SolarField.D_2 = ((0.066,) * 4,) * 4
        m.SolarField.D_3 = ((0.070,) * 4,) * 4
        m.SolarField.D_4 = ((0.114,) * 4,) * 4
        m.SolarField.D_5 = ((0.120,) * 4,) * 4
        m.SolarField.EPSILON_4 = ((0.89,) * 4,) * 4
        deg2rad = 180.0 / math.pi
        iam = (1.0, -5.25097e-4 * deg2rad, -2.859621e-5 * deg2rad**2)
        m.SolarField.IAM_matrix = (iam, iam, iam, iam)
        m.SolarField.Row_Distance = row_dist
        if ideal_hce:
            m.SolarField.HCE_FieldFrac = ((1.0, 0.0, 0.0, 0.0),) * 4
            m.SolarField.Shadowing = ((1.0,) * 4,) * 4

        m.execute(0)
        dt = time.perf_counter() - t0
        o = m.Outputs
        A = float(o.total_aperture)
        n_loops = int(o.nLoops)
        L_rec = n_loops * 600.0
        gen = [float(x) for x in o.gen]
        pos_gen_kWh = sum(x for x in gen if x > 0.0)
        neg_gen_kWh = sum(-x for x in gen if x < 0.0)
        neg_hours = sum(1 for x in gen if x < 0.0)
        pos_hours = sum(1 for x in gen if x > 0.0)

        return {
            'case': name,
            'elapsed_s': round(dt, 3),
            'fluid_id': fluid_id,
            'fluid_name': 'solar_salt' if fluid_id == 18 else 'therminol_vp1',
            'T_in_des_C': 290.0,
            'T_out_des_C': t_out,
            'T_fp_C': t_fp,
            'tshours': tshours,
            'hot_tank_Thtr_C': hot_htr,
            'Row_Distance_m': row_dist,
            'ideal_hce': ideal_hce,
            'P_ref_MWe': 50.0,
            'eta_ref': eta_ref,
            'nLoops': n_loops,
            'SM_actual': float(o.solar_mult),
            'total_aperture_m2': A,
            'total_receiver_m': L_rec,
            'annual_energy_kWhe': float(o.annual_energy),
            'sum_gen_kWhe': float(sum(gen)),
            'annual_W_cycle_gross_kWhe': float(o.annual_W_cycle_gross),
            'specific_net_kWhe_m2': float(o.annual_energy) / A,
            'specific_gross_kWhe_m2': float(o.annual_W_cycle_gross) / A,
            'specific_sf_out_kWhth_m2': _seq_sum(o.q_dot_htf_sf_out) * 1e3 / A,
            'specific_q_pb_kWhth_m2': _seq_sum(o.q_pb) * 1e3 / A,
            'specific_rec_abs_kWhth_m2': _seq_sum(o.q_dot_rec_abs) * 1e3 / A,
            'specific_rec_loss_kWhth_m2': _seq_sum(o.q_dot_rec_thermal_loss) * 1e3 / A,
            'specific_pipe_loss_kWhth_m2': _seq_sum(o.q_dot_piping_loss) * 1e3 / A,
            'defocused_hours': sum(1 for x in o.defocus if float(x) < 0.999),
            'mean_focus_fraction': _seq_sum(o.defocus) / len(o.defocus),
            'annual_field_fp_kWht': float(o.annual_field_freeze_protection),
            'annual_tes_fp_kWht': float(o.annual_tes_freeze_protection),
            'specific_field_fp_kWh_m2': float(o.annual_field_freeze_protection) / A,
            'specific_field_fp_kWh_m': float(o.annual_field_freeze_protection) / L_rec,
            'specific_tes_fp_kWh_m2': float(o.annual_tes_freeze_protection) / A,
            'q_tes_heater_MWe_h': _seq_sum(o.q_tes_heater),
            'gen_pos_hours': pos_hours,
            'gen_neg_hours': neg_hours,
            'gen_pos_kWhe': pos_gen_kWh,
            'gen_neg_kWhe': neg_gen_kWh,
            'min_gen_kWe': min(gen),
            'max_gen_kWe': max(gen),
            'specific_pos_gen_kWhe_m2': pos_gen_kWh / A,
            'specific_neg_gen_kWhe_m2': neg_gen_kWh / A,
        }

    cases = [
        run_one('pysam_salt_6h_isolated', 18, 540.0, 250.0, 6.0, 0.4401, 290.0, 100.0, True),
        run_one('pysam_salt_6h_plant',    18, 540.0, 250.0, 6.0, 0.4401, 290.0,  15.0, False),
        run_one('pysam_oil_3h_isolated',  21, 390.0,  24.0, 3.0, 0.3693, 290.0, 100.0, True),
        run_one('pysam_oil_3h_sam_htr',   21, 390.0,  24.0, 3.0, 0.3693, 365.0, 100.0, True),
        run_one('pysam_oil_3h_plant',     21, 390.0,  24.0, 3.0, 0.3693, 290.0,  15.0, False),
    ]
    payload = {'weather_meta': meta, 'cases': cases}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_JSON.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'Wrote {RAW_JSON} ({len(cases)} PySAM cases)')
    return payload


def run_comparison() -> dict:
    """Compare PySAM outputs against msptc (inherited & D1-corrected) on Golmud TMY."""
    from msptc.io import load_config
    from msptc.paper_a_revision import ControlledField, annual
    from msptc.powerblock import PowerBlock
    from msptc.weather import load_tmy3
    from scripts.run_paper_a_revision import field_series, fingerprint

    if not RAW_JSON.exists():
        raise FileNotFoundError(f'Run --run-pysam first to generate {RAW_JSON}')
    raw = json.loads(RAW_JSON.read_text(encoding='utf-8'))

    cfg = load_config(str(ROOT / 'config/default.json'))
    pb = PowerBlock(cfg)
    tmy = load_tmy3(str(TMY_SRC))
    site = {**cfg['site'], **tmy.site}
    records = [(r.dt_utc, r.dni, r.t_amb_C, r.wind) for r in tmy.records]
    fp = fingerprint(TMY_SRC)
    cache_dir = ROOT / 'results/paper_a_revision/segment-convergence'

    salt_field = ControlledField(cfg, 'solar_salt', 540.0, 2801.0, segments=16)
    salt_weather = field_series(salt_field, records, site, cache_dir / f'field-solar_salt-16seg-{fp[:12]}.npz')
    oil_field = ControlledField(cfg, 'therminol_vp1', 390.0, 2801.0, segments=16)
    oil_weather = field_series(oil_field, records, site, cache_dir / f'field-therminol_vp1-16seg-{fp[:12]}.npz')

    A_loop = 3462.0
    L_loop = 600.0
    med_header = {'length_m': 60.0, 'U_W_mK': 0.4, 'inventory_m3': 3.0}

    msptc_specs = [
        ('msptc_salt_6h_inherited_steady',  salt_field, salt_weather, dict(hours=6, strategy='steady',    minimum_C=238.0, recycle_charge_return=False, header=None)),
        ('msptc_salt_6h_inherited_inertia', salt_field, salt_weather, dict(hours=6, strategy='transient', minimum_C=238.0, recycle_charge_return=False, header=None)),
        ('msptc_salt_6h_d1_steady',         salt_field, salt_weather, dict(hours=6, strategy='steady',    minimum_C=238.0, recycle_charge_return=False, header=med_header)),
        ('msptc_salt_6h_d1_inertia',        salt_field, salt_weather, dict(hours=6, strategy='transient', minimum_C=238.0, recycle_charge_return=False, header=med_header)),
        ('msptc_oil_3h_inherited_steady',   oil_field,  oil_weather,  dict(hours=3, strategy='steady',    minimum_C=12.0,  recycle_charge_return=False, header=None)),
        ('msptc_oil_3h_d1_steady',          oil_field,  oil_weather,  dict(hours=3, strategy='steady',    minimum_C=12.0,  recycle_charge_return=True,  header=med_header)),
    ]

    msptc_cases = []
    for name, fld, wth, kw in msptc_specs:
        r, rows = annual(cfg, fld, wth, site, detailed=True, **kw)
        hdr_len = float((kw['header'] or {}).get('length_m', 0.0))
        # Note: msptc generated_MWh is already after 10% PB parasitic (P_elec_W = eta_net * Q)
        # Convert back to gross by / 0.90 for direct comparison with PySAM annual_W_cycle_gross
        gross_mwh = r['generated_MWh'] / (1.0 - cfg['powerblock']['parasitic_frac'])
        q_pb_mwh = sum(
            row['generated_J'] / pb.cycle_efficiency(row['T_PB_C'])[1]
            for row in rows if row['generated_J'] > 0.0
        ) / 3.6e9
        sf_out_mwh = (
            (q_pb_mwh - r['discharge_MWh'])
            + r['charge_MWh']
            + r['dumped_MWh']
            + r['hx_unstored_MWh']
            + r['startup_MWh']
        )
        msptc_cases.append({
            'case': name,
            'model': 'msptc',
            'fluid': 'solar_salt' if fld is salt_field else 'therminol_vp1',
            'tshours': kw['hours'],
            'strategy': kw['strategy'],
            'recycle_charge_return': kw['recycle_charge_return'],
            'header_length_m': hdr_len,
            'SM_actual': r['SM'],
            'total_aperture_m2': A_loop,
            'total_receiver_m': L_loop,
            'specific_net_kWhe_m2': r['net_MWh'] * 1e3 / A_loop,
            'specific_gross_kWhe_m2': gross_mwh * 1e3 / A_loop,
            'specific_sf_out_kWhth_m2': sf_out_mwh * 1e3 / A_loop,
            'specific_field_fp_kWh_m2': r['receiver_heat_MWh'] * 1e3 / A_loop,
            'specific_field_fp_kWh_m': r['receiver_heat_MWh'] * 1e3 / L_loop,
            'specific_tes_fp_kWh_m2': r['tank_heat_MWh'] * 1e3 / A_loop,
            'export_kWhe_m2': r['export_MWh'] * 1e3 / A_loop,
            'import_kWhe_m2': r['import_MWh'] * 1e3 / A_loop,
            'net_MWh': r['net_MWh'],
            'receiver_heat_MWh': r['receiver_heat_MWh'],
            'tank_heat_MWh': r['tank_heat_MWh'],
            'startup_MWh_th': r['startup_MWh'],
            'dumped_MWh_th': r['dumped_MWh'],
            'hx_unstored_MWh_th': r['hx_unstored_MWh'],
        })

    # Build unified comparison table
    table_rows = []
    for c in msptc_cases:
        table_rows.append({
            'model': 'msptc',
            'case': c['case'],
            'fluid': c['fluid'],
            'tshours': c['tshours'],
            'SM': round(c['SM_actual'], 3),
            'aperture_m2': c['total_aperture_m2'],
            'sf_out_kWhth_m2': round(c['specific_sf_out_kWhth_m2'], 2),
            'gross_kWhe_m2': round(c['specific_gross_kWhe_m2'], 2),
            'net_kWhe_m2': round(c['specific_net_kWhe_m2'], 2),
            'field_fp_kWh_m2': round(c['specific_field_fp_kWh_m2'], 2),
            'field_fp_kWh_m': round(c['specific_field_fp_kWh_m'], 2),
            'tes_fp_kWh_m2': round(c['specific_tes_fp_kWh_m2'], 2),
            'neg_gen_hours': '',
        })
    for c in raw['cases']:
        table_rows.append({
            'model': 'PySAM.TroughPhysical',
            'case': c['case'],
            'fluid': c['fluid_name'],
            'tshours': c['tshours'],
            'SM': round(c['SM_actual'], 3),
            'aperture_m2': c['total_aperture_m2'],
            'sf_out_kWhth_m2': round(c['specific_sf_out_kWhth_m2'], 2),
            'gross_kWhe_m2': round(c['specific_gross_kWhe_m2'], 2),
            'net_kWhe_m2': round(c['specific_net_kWhe_m2'], 2),
            'field_fp_kWh_m2': round(c['specific_field_fp_kWh_m2'], 2),
            'field_fp_kWh_m': round(c['specific_field_fp_kWh_m'], 2),
            'tes_fp_kWh_m2': round(c['specific_tes_fp_kWh_m2'], 2),
            'neg_gen_hours': c['gen_neg_hours'],
        })

    with CMP_CSV.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    out = {
        'weather_meta': raw['weather_meta'],
        'pysam_cases': raw['cases'],
        'msptc_cases': msptc_cases,
    }
    VAL_JSON.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'Wrote {CMP_CSV} and {VAL_JSON}')
    for row in table_rows:
        print(f"  {row['model']:20s} | {row['case']:32s} | sf={row['sf_out_kWhth_m2']:6.1f} | gross={row['gross_kWhe_m2']:6.1f} | net={row['net_kWhe_m2']:6.1f} | fp={row['field_fp_kWh_m2']:5.2f} ({row['field_fp_kWh_m']:6.1f}/m) | tes_fp={row['tes_fp_kWh_m2']:5.2f}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-pysam', action='store_true', help='Run PySAM.TroughPhysical cases (use pysam venv)')
    p.add_argument('--compare', action='store_true', help='Run msptc comparison & write outputs (use miniconda3)')
    args = p.parse_args()
    if args.run_pysam:
        run_pysam_cases()
    if args.compare:
        run_comparison()
    if not args.run_pysam and not args.compare:
        p.error('Specify --run-pysam or --compare')


if __name__ == '__main__':
    main()
