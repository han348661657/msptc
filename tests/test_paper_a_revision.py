"""Acceptance tests for actual Paper A boundaries, not only legacy toy values."""
from datetime import datetime, timezone
from scipy.integrate import quad
import pytest
from msptc.htf import SolarSalt, TherminolVP1
from msptc.io import load_config
from msptc.powerblock import PowerBlock
from msptc.paper_a_revision import (FixedTemperatureTES, ControlledField, ReceiverStandby,
    direct_exergy, enthalpy, mixed_temperature, annual, storage_boundaries, charge_heat,
    discharge_masses, storable_enthalpy_fraction, recycle_header_split)


@pytest.fixture
def cfg():
    return load_config('config/default.json')


@pytest.mark.parametrize('fluid,hot', [('solar_salt', 540), ('therminol_vp1', 390)])
def test_actual_design_exergy_closes(cfg, fluid, hot):
    f = ControlledField(cfg, fluid, hot, 2801)
    p = f.point(900, 0, 25, 3)
    e = PowerBlock(cfg).electric_power(hot, p.Q_W).P_elec_W
    x = direct_exergy(900 * 3462, p.Q_W, f.htf, 290, hot, e, 25)
    assert x['residual_W'] == pytest.approx(0, abs=1e-8)
    assert x['storage_loss_W'] == 0
    assert p.T_out_C == pytest.approx(hot, abs=0.05)
    assert p.Q_W == pytest.approx(p.mdot * enthalpy(f.htf, p.T_out_C, f.cold), rel=1e-4)
    assert p.Q_W + p.loss_W + p.spill_W == pytest.approx(p.absorbed_W, rel=1e-4)


def test_negative_exergy_is_rejected(cfg):
    f = ControlledField(cfg, 'solar_salt', 540, 2801)
    with pytest.raises(ValueError):
        direct_exergy(3e6, 2e6, f.htf, 290, 540, 2e6, 25)


def test_tes_zero_and_full_charge_cannot_change_temperature():
    s = FixedTemperatureTES(1000, 375, 275, 0)
    assert s.charge(0, 600) == (0, 0)
    assert s.hot_C == 375
    assert s.charge(200, 374) == (0, 200)
    assert s.charge(1000, 375) == (1000, 0)
    assert s.charge(100, 400) == (0, 100)
    assert s.hot_C == 375
    assert s.discharge(2000) == 1000
    assert s.E_J == 0


def test_tes_inventory_and_heating_ledger():
    s = FixedTemperatureTES(1000, 540, 290, 1)
    s.charge(300, 540)
    loss, heat = s.losses(20, 10)
    assert loss == 300
    assert heat > 0
    assert s.E_J == 0
    assert s.hot_mass_kg == 0
    assert s.losses(20, 10) == (0, 2700)


def test_mixing_conserves_enthalpy(cfg):
    f = ControlledField(cfg, 'therminol_vp1', 390, 2801)
    t = mixed_temperature(f.htf, 400, 390, 600, 360, 290)
    mass = 400/enthalpy(f.htf, 390) + 600/enthalpy(f.htf, 360)
    assert 360 < t < 390
    assert mass * enthalpy(f.htf, t) == pytest.approx(1000)


@pytest.mark.parametrize('dt', [3600, 4*3600, 8*3600, 12*3600])
def test_standby_energy_closes_and_startup_is_not_free(cfg, dt):
    f = ControlledField(cfg, 'solar_salt', 540, 2801)
    s = ReceiverStandby(f, 238, strategy='transient')
    before = s.energy(s.temperature)
    _, heating, _, cooling = s.step(-10, 3, dt, 0)
    after = s.energy(s.temperature)
    assert after == pytest.approx(before + heating - cooling, abs=.1)
    assert 250 <= s.temperature <= 290
    delivered, _, startup, _ = s.step(-10, 3, 3600, 1e9)
    assert startup > 0
    assert delivered + startup == 1e9


def test_annual_solar_denominator_and_grid_ledger(cfg):
    f = ControlledField(cfg, 'solar_salt', 540, 2801)
    p = f.point(900, 0, 25, 3)
    rows = [(datetime(2023,1,1,4,tzinfo=timezone.utc),900,25,3,p),
            (datetime(2023,1,1,16,tzinfo=timezone.utc),40,-10,3,f.point(0,90,-10,3,False))]
    r, detail = annual(cfg, f, rows, cfg['site'], detailed=True)
    assert r['solar_MWh'] == pytest.approx((900+40)*3462/1e6)
    assert r['generated_MWh'] - r['receiver_heat_MWh'] - r['tank_heat_MWh'] == pytest.approx(r['net_MWh'])
    assert r['export_MWh'] - r['import_MWh'] == pytest.approx(r['net_MWh'])
    assert r['max_tes_residual_J'] < 1e-3


def test_none_is_explicit_counterfactual_not_warm_weather(cfg):
    f = ControlledField(cfg, 'solar_salt', 540, 2801)
    s = ReceiverStandby(f, 238, strategy='steady')
    assert s.step(10,3,3600,0)[1] > 1e8
    off = ReceiverStandby(f, 238, strategy='none')
    assert off.step(10,3,3600,0)[1] == 0


@pytest.mark.parametrize('htf', [SolarSalt(), TherminolVP1()])
def test_analytic_enthalpy_matches_quadrature(htf):
    numeric = quad(htf._cp, 290, 360, epsabs=1e-8)[0]
    assert enthalpy(htf, 360, 290) == pytest.approx(numeric, rel=1e-8)


def test_legacy_oil_cold_minus_approach_has_negative_discharge_pinch():
    assert 275 - 290 < 0
    closed = storage_boundaries(390, 290, 15, True)
    assert closed.store_hot_C == pytest.approx(375)
    assert closed.store_cold_C == pytest.approx(305)
    assert closed.delivery_C == pytest.approx(360)
    assert closed.charge_return_C == pytest.approx(320)
    assert min(closed.pinches()) == pytest.approx(15)


def test_direct_storage_has_zero_approach():
    b = storage_boundaries(540, 290, 15, False)
    assert b.store_hot_C == 540
    assert b.store_cold_C == 290
    assert b.delivery_C == 540
    assert b.charge_return_C == 290
    assert b.pinches() == (0, 0, 0, 0)


def test_indirect_charge_enthalpy_and_discharge_masses_close():
    oil = TherminolVP1()
    salt = SolarSalt()
    b = storage_boundaries(390, 290, 15, True)
    excess = 1e9
    q_tes, unstored = charge_heat(oil, excess, 390, 290, b)
    assert q_tes + unstored == pytest.approx(excess)
    assert 0 < q_tes < excess
    tes = FixedTemperatureTES(2e9, b.store_hot_C, b.store_cold_C, 0)
    accepted, rejected = tes.charge(q_tes, b.store_hot_C)
    assert rejected == 0
    assert tes.charge(0, 600) == (0, 0)
    assert tes.hot_C == b.store_hot_C
    delivered = tes.discharge(q_tes)
    assert delivered == pytest.approx(q_tes)
    m_oil, m_salt = discharge_masses(oil, delivered, b, salt)
    assert m_oil * enthalpy(oil, b.delivery_C, 290) == pytest.approx(delivered)
    assert m_salt * enthalpy(salt, b.store_hot_C, b.store_cold_C) == pytest.approx(delivered)


def test_axial_transport_matches_enthalpy_and_converges(cfg):
    q4 = []
    for segments in (4, 8, 16):
        f = ControlledField(cfg, 'solar_salt', 540, 2801, segments=segments)
        p = f.point(900, 0, 25, 3)
        assert p.operating
        assert p.T_out_C == pytest.approx(540, abs=0.05)
        assert p.Q_W == pytest.approx(p.mdot * enthalpy(f.htf, p.T_out_C, f.cold), rel=1e-4)
        q4.append(p.Q_W)
    assert abs(q4[0] - q4[-1]) / q4[-1] < 0.02


def test_annual_inventory_and_closed_oil_temperatures(cfg):
    f = ControlledField(cfg, 'therminol_vp1', 390, 2801)
    p = f.point(900, 0, 25, 3)
    rows = [(datetime(2023,1,1,4,tzinfo=timezone.utc),900,25,3,p),
            (datetime(2023,1,1,16,tzinfo=timezone.utc),40,-10,3,f.point(0,90,-10,3,False))]
    r, detail = annual(cfg, f, rows, cfg['site'], hours=6, detailed=True)
    assert r['store_hot_C'] == pytest.approx(375)
    assert r['store_cold_C'] == pytest.approx(305)
    assert r['delivery_C'] == pytest.approx(360)
    assert r['charge_return_C'] == pytest.approx(320)
    assert r['start_inventory_MWhth'] == 0
    assert r['inventory_gap_MWhth'] == pytest.approx(r['end_inventory_MWhth'])
    assert r['hx_unstored_MWh'] >= 0
    assert r['max_tes_residual_J'] < 1e-3
    wrap, _ = annual(cfg, f, rows, cfg['site'], hours=6, initial_E_J=r['end_inventory_MWhth'] * 3.6e9)
    assert wrap['start_inventory_MWhth'] == pytest.approx(r['end_inventory_MWhth'])
    assert 'receiver_inventory_gap_MWhth' in r
    assert 'tes_inventory_gap_MWhth' in r
    assert r['system_inventory_gap_MWhth'] == pytest.approx(
        r['tes_inventory_gap_MWhth'] + r['receiver_inventory_gap_MWhth'])
    rec = ReceiverStandby(f, 12, strategy='transient')
    rec.temperature = r['end_receiver_C']
    wrap_r, _ = annual(cfg, f, rows, cfg['site'], hours=6, strategy='transient',
                       initial_receiver_C=r['end_receiver_C'])
    assert wrap_r['start_receiver_C'] == pytest.approx(r['end_receiver_C'])


def test_storable_fraction_is_not_dumped_mass_basis():
    oil = TherminolVP1()
    b = storage_boundaries(390, 290, 15, True)
    frac = storable_enthalpy_fraction(oil, 390, 290, b)
    q_tes, unstored = charge_heat(oil, 1e9, 390, 290, b)
    assert frac == pytest.approx(0.7083207300629284, rel=1e-8)
    assert q_tes == pytest.approx(1e9 * frac)
    m_from_tes, _ = discharge_masses(oil, 1e9, b)
    m_from_excess, _ = discharge_masses(oil, q_tes, b)
    assert m_from_tes > m_from_excess
    assert m_from_excess / m_from_tes == pytest.approx(frac)


def test_recycle_header_mix_does_not_dump_charge_return(cfg):
    f = ControlledField(cfg, 'therminol_vp1', 390, 2801)
    p = f.point(900, 0, 25, 3)
    rows = [(datetime(2023,1,1,4,tzinfo=timezone.utc),900,25,3,p)]
    dumped, _ = annual(cfg, f, rows, cfg['site'], hours=6, detailed=False)
    recycled, _ = annual(cfg, f, rows, cfg['site'], hours=6, recycle_charge_return=True)
    assert dumped['hx_unstored_MWh'] > 0
    assert recycled['hx_unstored_MWh'] == pytest.approx(0, abs=1e-12)
    assert recycled['recycle_charge_return'] is True
    assert recycled['max_field_energy_residual_J'] <= 100.0


def _trace_field_point(field):
    original = field.point
    calls = []

    def traced(*args, **kwargs):
        point = original(*args, **kwargs)
        calls.append({'T_in_C': kwargs.get('T_in', field.cold), 'Q_W': point.Q_W, 'mdot': point.mdot})
        return point

    field.point = traced
    return calls


def _independent_field_residual(Q_W, result, cfg, T_pb=390):
    eta = PowerBlock(cfg).cycle_efficiency(T_pb)[1]
    pb_J = result['generated_MWh'] * 3.6e9 / eta
    return Q_W * 3600 - pb_J - 3.6e9 * (
        result['charge_MWh'] + result['dumped_MWh'] + result['hx_unstored_MWh'])


def test_recycle_split_closes_when_inlet_is_the_mix():
    oil = TherminolVP1()
    bounds = storage_boundaries(390, 290, 15, True)
    Q = 2.18e6
    rated = 0.9e6
    T_in = 290.0
    for _ in range(40):
        split = recycle_header_split(oil, Q, T_in, 390, 290, bounds, rated, 1e12, 3600)
        if abs(split.T_in_C - T_in) < 1e-6:
            T_in = split.T_in_C
            break
        T_in = split.T_in_C
    else:
        raise AssertionError('mix iteration did not converge')
    split = recycle_header_split(oil, Q, T_in, 390, 290, bounds, rated, 1e12, 3600)
    assert split.T_in_C == pytest.approx(T_in, abs=1e-6)
    assert split.energy_residual_W == pytest.approx(0, abs=max(1e-6 * Q, 1.0))
    assert split.m_field == pytest.approx(split.m_pb + split.m_charge + split.m_dump, rel=1e-12)
    empty = recycle_header_split(oil, Q, 290, 390, 290, bounds, rated, 0.0, 3600)
    assert empty.m_charge == 0
    assert empty.T_in_C == pytest.approx(290, abs=0.05)
    assert empty.Q_dump_W == pytest.approx(max(Q - rated, 0), rel=1e-9)


@pytest.mark.parametrize('hours,initial_full', [(0, False), (6, False), (6, True)])
def test_recycle_control_volume_closes_on_first_hour(cfg, hours, initial_full):
    field = ControlledField(cfg, 'therminol_vp1', 390, 2801)
    at = datetime(2023, 6, 21, 4, tzinfo=timezone.utc)
    supplied = field.point(900, 0, 25, 3)
    calls = _trace_field_point(field)
    initial = 0.0
    if initial_full:
        preview, _ = annual(cfg, ControlledField(cfg, 'therminol_vp1', 390, 2801),
                            [(at, 900, 25, 3, supplied)], cfg['site'], hours=6)
        initial = preview['storage_kWhth'] * 3.6e6
    result, rows = annual(cfg, field, [(at, 900, 25, 3, supplied)], cfg['site'], hours=hours,
                          strategy='steady', detailed=True, initial_E_J=initial,
                          recycle_charge_return=True)
    q = calls[-1]['Q_W'] if calls else supplied.Q_W
    residual = _independent_field_residual(q, result, cfg)
    tol_J = max(1e-6 * q * 3600, 1.0)
    assert abs(residual) <= tol_J
    assert result['max_field_energy_residual_J'] <= tol_J
    if hours == 0 or initial_full:
        assert rows[0]['T_in_C'] == pytest.approx(290, abs=0.05)
        assert result['charge_MWh'] == pytest.approx(0, abs=1e-12)
    else:
        assert rows[0]['T_in_C'] > 290.5
        assert result['hx_unstored_MWh'] == pytest.approx(0, abs=1e-12)


def test_default_dump_path_still_closes_on_first_hour(cfg):
    field = ControlledField(cfg, 'therminol_vp1', 390, 2801)
    at = datetime(2023, 6, 21, 4, tzinfo=timezone.utc)
    supplied = field.point(900, 0, 25, 3)
    result, _ = annual(cfg, field, [(at, 900, 25, 3, supplied)], cfg['site'], hours=6,
                       strategy='steady')
    residual = _independent_field_residual(supplied.Q_W, result, cfg)
    tol_J = max(1e-6 * supplied.Q_W * 3600, 1.0)
    assert abs(residual) <= tol_J
    assert result['max_field_energy_residual_J'] <= tol_J
    assert result['hx_unstored_MWh'] > 0
