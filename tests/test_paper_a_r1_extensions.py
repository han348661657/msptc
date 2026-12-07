"""Tests for Paper A Energies R1 model extensions (P2)."""
from copy import deepcopy
from datetime import datetime, timezone
import pytest
from scipy.integrate import quad

from msptc.htf import HitecXL, make_htf
from msptc.io import load_config
from msptc.paper_a_cost_basis import (
    RECONSTRUCTED_COST_BASIS,
    direct_tes_unit_cost,
    f_htf_share,
    hx_unit_cost_cP,
    indirect_tes_unit_cost,
    powerblock_capex_gross,
    price_annual_dataframe,
)
from msptc.paper_a_revision import ControlledField, DrainConfig, FieldPoint, ReceiverStandby, annual, enthalpy


@pytest.fixture
def cfg():
    return load_config('config/default.json')


def _mini_weather(field):
    # Mix of daytime collecting hours (UTC 02, 04, 06 -> local 10, 12, 14) and nighttime hours
    p_day = field.point(900, 0, 25, 3)
    p_night = field.point(0, 90, -10, 3, False)
    return [
        (datetime(2023, 6, 21, 2, tzinfo=timezone.utc), 900, 25, 3, p_day),   # local 10 (peak)
        (datetime(2023, 6, 21, 5, tzinfo=timezone.utc), 900, 25, 3, p_day),   # local 13 (flat)
        (datetime(2023, 6, 21, 11, tzinfo=timezone.utc), 0, -10, 3, p_night), # local 19 (peak)
        (datetime(2023, 6, 21, 16, tzinfo=timezone.utc), 0, -10, 3, p_night), # local 00 (valley)
    ]


def test_default_arguments_exact_equivalence(cfg):
    f1 = ControlledField(cfg, 'solar_salt', 540, 2801)
    f2 = ControlledField(cfg, 'solar_salt', 540, 2801, cold_C=None, eps_scale=1.0)
    w = _mini_weather(f1)
    r1, _ = annual(cfg, f1, w, cfg['site'], hours=6, strategy='steady')
    r2, _ = annual(
        cfg, f2, w, cfg['site'], hours=6, strategy='steady',
        solar_multiple=2.5, header=None, pump=None, dispatch='nonvalley',
        tank_loss_frac=0.015, tank_ref='own',
    )
    for k in ('net_MWh', 'export_MWh', 'import_MWh', 'LCOE_net_CNY_MWh',
              'receiver_heat_MWh', 'tank_heat_MWh', 'SM'):
        assert r1[k] == r2[k]
    assert r2['pump_MWh'] == 0.0
    assert r2['recirc_tes_MWh'] == 0.0


def test_header_zero_equivalence(cfg):
    f = ControlledField(cfg, 'solar_salt', 540, 2801)
    w = _mini_weather(f)
    r0, _ = annual(cfg, f, w, cfg['site'], hours=6, strategy='transient')
    rz, _ = annual(cfg, f, w, cfg['site'], hours=6, strategy='transient',
                   header={'length_m': 0.0, 'U_W_mK': 0.0, 'inventory_m3': 0.0})
    assert r0['net_MWh'] == rz['net_MWh']
    assert r0['receiver_heat_MWh'] == rz['receiver_heat_MWh']
    assert r0['startup_MWh'] == rz['startup_MWh']


def test_header_nonzero_increases_heat_loss_and_inertia(cfg):
    f = ControlledField(cfg, 'solar_salt', 540, 2801)
    s0 = ReceiverStandby(f, 238, strategy='steady')
    sh = ReceiverStandby(f, 238, strategy='steady',
                         header={'length_m': 60.0, 'U_W_mK': 0.4, 'inventory_m3': 3.0})
    assert sh.q_loss(250.0, 0.0, 3.0) == pytest.approx(s0.q_loss(250.0, 0.0, 3.0) + 60.0 * 0.4 * 250.0)
    assert sh.energy(290.0) > s0.energy(290.0)


def test_recirc_energy_closure_and_tes_priority(cfg):
    f = ControlledField(cfg, 'solar_salt', 540, 2801)
    w = _mini_weather(f)
    r, _ = annual(cfg, f, w, cfg['site'], hours=6, strategy='recirc')
    assert r['max_tes_residual_J'] <= 1e-6
    assert r['recirc_tes_MWh'] > 0.0
    assert r['pump_MWh'] > 0.0
    assert r['startup_MWh'] == 0.0
    # Oil with recirc should raise ValueError
    fo = ControlledField(cfg, 'therminol_vp1', 390, 2801)
    with pytest.raises(ValueError):
        annual(cfg, fo, _mini_weather(fo), cfg['site'], hours=6, strategy='recirc')


def test_solar_multiple_default_and_custom(cfg):
    f = ControlledField(cfg, 'solar_salt', 540, 2801)
    w = _mini_weather(f)
    r25, _ = annual(cfg, f, w, cfg['site'], hours=6)
    r30, _ = annual(cfg, f, w, cfg['site'], hours=6, solar_multiple=3.0)
    assert r25['SM'] == 2.5
    assert r30['SM'] == 3.0
    assert r30['rated_thermal_MW'] == pytest.approx(r25['rated_thermal_MW'] * 2.5 / 3.0)


def test_peak_first_matches_nonvalley_when_all_hours_peak(cfg):
    f = ControlledField(cfg, 'solar_salt', 540, 2801)
    w = _mini_weather(f)
    all_peak_cfg = deepcopy(cfg)
    all_peak_cfg['market']['peak_hours'] = list(range(24))
    all_peak_cfg['market']['valley_hours'] = []
    r_nv, _ = annual(all_peak_cfg, f, w, all_peak_cfg['site'], hours=6, dispatch='nonvalley')
    r_pf, _ = annual(all_peak_cfg, f, w, all_peak_cfg['site'], hours=6, dispatch='peak_first')
    assert r_pf['net_MWh'] == r_nv['net_MWh']
    assert r_pf['discharge_MWh'] == r_nv['discharge_MWh']
    assert r_pf['LCOE_net_CNY_MWh'] == r_nv['LCOE_net_CNY_MWh']


def test_pump_and_cold_C_and_eps_and_tank_ref(cfg):
    f = ControlledField(cfg, 'solar_salt', 540, 2801)
    w = _mini_weather(f)
    rp, _ = annual(cfg, f, w, cfg['site'], hours=6, pump={'aux_frac': 0.07, 'eta_pump': 0.7})
    assert rp['pump_MWh'] > 0.0

    fc = ControlledField(cfg, 'solar_salt', 500, 2801, cold_C=222.0, eps_scale=1.2)
    assert fc.cold == 222.0
    assert fc.coll.geom.eps_abs(300.0) > f.coll.geom.eps_abs(300.0)

    fo = ControlledField(cfg, 'therminol_vp1', 390, 2801)
    wo = _mini_weather(fo)
    r_own, _ = annual(cfg, fo, wo, cfg['site'], hours=6, tank_ref='own')
    r_515, _ = annual(cfg, fo, wo, cfg['site'], hours=6, tank_ref='salt515')
    assert r_515['tank_loss_MWh'] < r_own['tank_loss_MWh']


def test_hitec_xl_properties_and_enthalpy():
    h = make_htf('hitec_xl')
    assert isinstance(h, HitecXL)
    assert h.freeze_point_C == 120.0
    assert h.T_max_C == 500.0
    # Kearney 2003 Table 2 checks at 300 C
    assert h.rho(300.0) == pytest.approx(1992.02, abs=0.1)
    assert h.cp(300.0) == pytest.approx(1447.03, abs=0.1)
    assert h.mu(300.0) * 1000.0 == pytest.approx(6.37, abs=0.05)
    assert h.k(300.0) == pytest.approx(0.519)
    num = quad(h._cp, 290.0, 500.0, epsabs=1e-6)[0]
    assert enthalpy(h, 500.0, 290.0) == pytest.approx(num, rel=1e-8)


def test_drain_refill_lifecycle_and_conservation(cfg):
    import pandas as pd
    f = ControlledField(cfg, 'solar_salt', 540, 2801)
    hdr = {'length_m': 60.0, 'U_W_mK': 0.4, 'inventory_m3': 3.0}
    p_day = f.point(900, 0, 15, 3)
    p_cloud = FieldPoint(0.0, 0.0, 290.0, 100.0, 100.0, 0.0, False)
    p_night = f.point(0, 90, -10, 3, False)
    # Golmud UTC+8: UTC 00..09 is daytime (08..17 local); UTC 12..22 is night (20..06 local)
    w = [
        (datetime(2023, 1, 15, 0, tzinfo=timezone.utc), 400, -5, 3, p_day),   # Day 1 morning: preheat + refill
        (datetime(2023, 1, 15, 3, tzinfo=timezone.utc), 900, 5, 3, p_day),    # Day 1 noon
        (datetime(2023, 1, 15, 5, tzinfo=timezone.utc), 20, 5, 3, p_cloud),   # Day 1 daytime cloud gap (no drain!)
        (datetime(2023, 1, 15, 7, tzinfo=timezone.utc), 850, 5, 3, p_day),    # Day 1 afternoon
        (datetime(2023, 1, 15, 13, tzinfo=timezone.utc), 0, -10, 3, p_night), # Night 1: single drain!
        (datetime(2023, 1, 15, 16, tzinfo=timezone.utc), 0, -12, 3, p_night), # Night 1: stays drained
        (datetime(2023, 1, 16, 2, tzinfo=timezone.utc), 0, -5, 3, p_night),   # Overcast day: deferred refill
        (datetime(2023, 1, 16, 13, tzinfo=timezone.utc), 0, -10, 3, p_night), # Night 2: no double drain
        (datetime(2023, 1, 17, 2, tzinfo=timezone.utc), 700, 0, 3, p_day),    # Day 3 clear: preheat + refill
    ]
    res, det = annual(cfg, f, w, cfg['site'], hours=6, strategy='drain_refill', minimum_C=238.0,
                      detailed=True, header=hdr)
    assert res['max_salt_mass_residual_kg'] < 1e-9
    assert res['max_tes_residual_J'] < 1e-5
    assert res['drain_events'] == 1
    assert res['refill_events'] == 2
    assert res['daytime_cloud_filled_hours'] == 1
    assert res['drain_blocked_events'] == 0
    assert res['air_comp_MWh'] > 0.0
    assert res['refill_pump_MWh'] > 0.0
    assert res['header_preheat_elec_MWh'] > 0.0
    assert res['solar_preheat_MWh'] > 0.0
    # Check overcast deferred refill: no double drain on Night 2
    df_det = pd.DataFrame(det)
    assert int(df_det['drain_triggered'].sum()) == 1
    assert int(df_det['daytime_cloud_filled'].sum()) == 1

    # Check cold-tank capacity shortage detection when upsizing is disabled & SOC == 0
    dc_no_up = DrainConfig(cold_tank_upsize_enabled=False)
    w_block = [
        (datetime(2023, 1, 15, 13, tzinfo=timezone.utc), 0, -10, 3, p_night), # drain blocked at t=0? starts drained
        (datetime(2023, 1, 15, 2, tzinfo=timezone.utc), 900, 5, 3, p_day),
    ]
    # Better: force start FILLED at sunset by having daytime first then 0h TES
    w_0h = [
        (datetime(2023, 1, 15, 2, tzinfo=timezone.utc), 900, 5, 3, p_day),
        (datetime(2023, 1, 15, 13, tzinfo=timezone.utc), 0, -10, 3, p_night),
    ]
    res_blk, _ = annual(cfg, f, w_0h, cfg['site'], hours=0, strategy='drain_refill', minimum_C=238.0,
                        header=hdr, drain_cfg=dc_no_up)
    assert res_blk['drain_blocked_events'] == 1
    assert res_blk['drain_events'] == 0
    assert res_blk['end_loop_state'] == 'FILLED'

    # Oil with drain_refill should raise ValueError
    fo = ControlledField(cfg, 'therminol_vp1', 390, 2801)
    with pytest.raises(ValueError):
        annual(cfg, fo, _mini_weather(fo), cfg['site'], hours=6, strategy='drain_refill')


def test_reconstructed_cost_basis_helpers():
    import pandas as pd
    assert direct_tes_unit_cost() == pytest.approx(99.997, abs=0.05)
    assert indirect_tes_unit_cost(375.0, 305.0) == pytest.approx(217.157, abs=0.05)
    assert indirect_tes_unit_cost(383.0, 297.0) == pytest.approx(182.471, abs=0.05)
    assert indirect_tes_unit_cost(386.0, 292.0) == pytest.approx(169.572, abs=0.05)
    assert hx_unit_cost_cP(15.0) == pytest.approx(220.0, abs=0.05)
    assert hx_unit_cost_cP(7.0) == pytest.approx(389.64, abs=0.05)
    assert f_htf_share(350.0) == pytest.approx(0.01, abs=1e-4)
    assert f_htf_share(50.0) == pytest.approx(0.02, abs=1e-4)
    # Gross rating PB pricing invariant to aux_frac
    p1 = powerblock_capex_gross(0.340326 * (1 - 0.10) / 0.90, aux_frac=0.10)
    p2 = powerblock_capex_gross(0.340326 * (1 - 0.07) / 0.90, aux_frac=0.07)
    assert p1 == pytest.approx(p2, rel=1e-6)
    df = pd.DataFrame([{
        'fluid': 'solar_salt', 'hours': 6, 'SM': 2.5, 'aux_frac': 0.10,
        'rated_electric_MW': 0.340326, 'rated_thermal_MW': 0.859125,
        'storage_kWhth': 5154.75, 'net_MWh': 1000.0, 'export_MWh': 1050.0,
        'purchase_CNY': 50000.0, 'strategy': 'drain_refill',
    }])
    priced = price_annual_dataframe(df)
    assert priced['P_gross_MW_loop'].iloc[0] == pytest.approx(0.37814, abs=1e-4)
    assert priced['CAPEX_eval_CNY'].iloc[0] > RECONSTRUCTED_COST_BASIS['field_cost_per_m2'] * 3462.0 * 1.085
