"""Paper A revision: explicit reduced-order control volumes and annual ledger.

This module replaces the legacy Paper A annual paths; Paper B is unaffected.
It is a screening model, not a detailed hydraulic/steam-cycle simulator.
"""
from dataclasses import dataclass
from copy import deepcopy
from datetime import timedelta
import math
from scipy.integrate import quad
from scipy.optimize import brentq

from msptc.atmosphere import AirProperties
from msptc.economics import capex_total, crf
from msptc.exergy import solar_exergy_W
from msptc.htf import SolarSalt, TherminolVP1
from msptc.market import tou_price, mean_price
from msptc.powerblock import PowerBlock
from msptc.receiver import SIGMA, _h_wind, hce_steady, eps_abs_PTR70
from msptc.solar import solar_position, incidence_angle
from msptc.system import build_collector


def enthalpy(htf, T, reference=290.0):
    """Specific sensible enthalpy, J/kg, from the actual cp polynomial."""
    if isinstance(htf, TherminolVP1):
        a, b, c, d = (1477.7123064186394, 3.8130037478420693,
                      -6.065114791997186e-3, 6.172294888589026e-6)

        def H(t):
            return (((d / 4 * t + c / 3) * t + b / 2) * t + a) * t
        return H(T) - H(reference)
    if isinstance(htf, SolarSalt):
        return 1443.0 * (T - reference) + 0.086 * (T * T - reference * reference)
    return quad(htf._cp, reference, T, epsabs=1e-6)[0]


def flow_exergy(htf, mdot, cold, hot, ambient):
    return mdot * quad(lambda t: htf._cp(t) * (1 - (ambient + 273.15) / (t + 273.15)),
                       cold, hot, epsabs=1e-5)[0]


def direct_exergy(Q_solar, Q_useful, htf, cold, hot, electric, ambient):
    """Direct solar-field/PB boundary; TES bypassed. Losses include exported exergy."""
    mdot = Q_useful / enthalpy(htf, hot, cold)
    delivered = flow_exergy(htf, mdot, cold, hot, ambient)
    solar = solar_exergy_W(Q_solar, ambient)
    terms = {'solar_W': solar, 'field_loss_unutilized_W': solar - delivered,
             'storage_loss_W': 0.0, 'pb_loss_unutilized_W': delivered - electric,
             'electric_W': electric, 'delivered_W': delivered}
    if min(terms['field_loss_unutilized_W'], terms['pb_loss_unutilized_W']) < -1e-6:
        raise ValueError('Exergy boundary has a negative loss; do not clip it.')
    terms['residual_W'] = solar - sum(terms[k] for k in
                                    ['field_loss_unutilized_W', 'storage_loss_W',
                                     'pb_loss_unutilized_W', 'electric_W'])
    return terms


@dataclass(frozen=True)
class StorageBoundaries:
    """Closed two-tank temperatures with counterflow pinch on both HX directions.

    Direct salt uses the field hot/cold pair. Indirect oil cannot use
    T_salt_cold = T_oil_cold - approach: that pinch is negative on discharge.
    """
    approach_K: float
    field_hot_C: float
    field_cold_C: float
    indirect: bool
    store_hot_C: float
    store_cold_C: float
    delivery_C: float
    charge_return_C: float

    @property
    def charge_hot_pinch_K(self):
        return self.field_hot_C - self.store_hot_C

    @property
    def charge_cold_pinch_K(self):
        return self.charge_return_C - self.store_cold_C

    @property
    def discharge_hot_pinch_K(self):
        return self.store_hot_C - self.delivery_C

    @property
    def discharge_cold_pinch_K(self):
        return self.store_cold_C - self.field_cold_C

    def pinches(self):
        return (self.charge_hot_pinch_K, self.charge_cold_pinch_K,
                self.discharge_hot_pinch_K, self.discharge_cold_pinch_K)


def storage_boundaries(hot, cold, approach, indirect):
    if not indirect:
        return StorageBoundaries(0.0, hot, cold, False, hot, cold, hot, cold)
    if approach < 0:
        raise ValueError('Heat-exchanger approach must be non-negative.')
    store_hot = hot - approach
    store_cold = cold + approach
    if store_hot <= store_cold + 1e-9:
        raise ValueError('TES temperature span collapsed under the pinch constraints.')
    return StorageBoundaries(float(approach), hot, cold, True, store_hot, store_cold,
                             store_hot - approach, store_cold + approach)


def storable_enthalpy_fraction(htf, hot, field_return, bounds):
    """Pinch-feasible TES share of field excess. Not a UA-based HX effectiveness."""
    dh_field = enthalpy(htf, hot, field_return)
    dh_hx = enthalpy(htf, hot, bounds.charge_return_C)
    if dh_field <= 0:
        raise ValueError('Charge enthalpy span is not realizable.')
    return dh_hx / dh_field


def charge_heat(htf, excess_J, hot, field_return, bounds):
    """Split field excess into pinch-feasible TES heat and unstored return enthalpy."""
    if excess_J <= 0:
        return 0.0, 0.0
    frac = storable_enthalpy_fraction(htf, hot, field_return, bounds)
    if frac < 0:
        raise ValueError('Charge enthalpy span is not realizable.')
    q_tes = excess_J * min(frac, 1.0)
    return q_tes, excess_J - q_tes


def discharge_masses(htf, energy_J, bounds, salt=None):
    """Mass flows implied by a discharge energy at the closed HX temperatures."""
    salt = salt or SolarSalt()
    if energy_J <= 0:
        return 0.0, 0.0
    m_salt = energy_J / enthalpy(salt, bounds.store_hot_C, bounds.store_cold_C)
    m_htf = energy_J / enthalpy(htf, bounds.delivery_C, bounds.field_cold_C)
    return m_htf, m_salt


@dataclass
class FixedTemperatureTES:
    """Fixed hot/cold usable-energy reservoir. Inventory proportional to energy.

    Temperatures are boundary conditions, never overwritten by zero charging.
    Indirect HX approach is handled by the caller. No implicit temperature mixing.
    Standby losses reduce usable inventory; cold salt inventory still exists at E=0.
    """
    capacity_J: float
    hot_C: float
    cold_C: float
    UA_W_K: float
    E_J: float = 0.0

    def charge(self, energy_J, temperature_C):
        if energy_J < 0:
            raise ValueError('Negative charge')
        if temperature_C < self.hot_C - 1e-5:
            return 0.0, energy_J
        accepted = min(energy_J, self.capacity_J - self.E_J)
        self.E_J += accepted
        return accepted, energy_J - accepted

    def discharge(self, energy_J):
        if energy_J < 0:
            raise ValueError('Negative discharge')
        delivered = min(energy_J, self.E_J)
        self.E_J -= delivered
        return delivered

    def losses(self, ambient_C, dt, extra_requested_J=0.0, ua_scale=1.0):
        """Lumped tank UA split between hot/cold inventory; unserved loss is heating.

        This closes the reduced energy reservoir, not a detailed two-tank network.
        """
        if self.capacity_J == 0:
            return 0.0, max(0.0, float(extra_requested_J))
        soc = self.E_J / self.capacity_J
        temp = self.cold_C + soc * (self.hot_C - self.cold_C)
        requested = max(0.0, self.UA_W_K * float(ua_scale) * (temp - ambient_C) * dt) + max(0.0, float(extra_requested_J))
        from_inventory = self.discharge(requested)
        return from_inventory, requested - from_inventory

    @property
    def hot_mass_kg(self):
        return self.E_J / enthalpy(SolarSalt(), self.hot_C, self.cold_C)


def mixed_temperature(htf, heat_1, temp_1, heat_2, temp_2, cold):
    """Mix two positive heat-delivery streams returning to the same cold boundary."""
    streams = [(q, t) for q, t in [(heat_1, temp_1), (heat_2, temp_2)] if q > 0]
    if not streams:
        return cold
    masses = [q / enthalpy(htf, t, cold) for q, t in streams]
    target_h = sum(q for q, _ in streams) / sum(masses)
    return brentq(lambda t: enthalpy(htf, t, cold) - target_h,
                  cold, max(t for _, t in streams) + 1e-6)


def mix_header_temperature(htf, mass_cold, T_cold, mass_hot, T_hot):
    """Enthalpy-weighted mix of two header-return streams."""
    if mass_cold + mass_hot <= 0:
        return T_cold
    href = min(T_cold, T_hot, 12.0) - 1.0
    target = (mass_cold * enthalpy(htf, T_cold, href) + mass_hot * enthalpy(htf, T_hot, href)) / (mass_cold + mass_hot)
    lo, hi = min(T_cold, T_hot) - 1.0, max(T_cold, T_hot) + 1.0
    return brentq(lambda t: enthalpy(htf, t, href) - target, lo, hi)


@dataclass(frozen=True)
class RecycleSplit:
    """Mass-consistent PB / charge / dump split for header-mix recycle."""
    T_in_C: float
    m_field: float
    m_pb: float
    m_charge: float
    m_dump: float
    Q_pb_W: float
    Q_charge_W: float
    Q_dump_W: float
    Q_field_W: float
    energy_residual_W: float
    mix_residual_C: float


def recycle_header_split(htf, Q_field_W, T_in, hot, cold, bounds, rated_W, tes_remaining_J, dt):
    """Split field heat with one mass set: m_f = m_PB + m_ch + m_dump.

    PB uses h(hot)-h(cold). Charge uses h(hot)-h(T_ret). Unused mass is an
    explicit dump/defocus stream and does not mix into the inlet. 0 h or a
    full tank therefore cannot raise T_in. Energy residual is zero only when
    T_in equals the mix of the actual PB and charge return streams.
    """
    if Q_field_W <= 0:
        return RecycleSplit(cold, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dh_field = enthalpy(htf, hot, T_in)
    dh_pb = enthalpy(htf, hot, cold)
    dh_ch = enthalpy(htf, hot, bounds.charge_return_C)
    if dh_field <= 0 or dh_pb <= 0:
        raise ValueError('recycle enthalpy span is not realizable')
    m_f = Q_field_W / dh_field
    m_pb = min(m_f, rated_W / dh_pb if rated_W > 0 else 0.0)
    m_ch_avail = max(m_f - m_pb, 0.0)
    if tes_remaining_J <= 0 or dh_ch <= 0:
        m_ch = 0.0
    else:
        m_ch = min(m_ch_avail, tes_remaining_J / (dh_ch * dt))
    m_dump = m_ch_avail - m_ch
    Q_pb = m_pb * dh_pb
    Q_ch = m_ch * dh_ch
    Q_dump = m_dump * dh_field
    T_next = mix_header_temperature(htf, m_pb, cold, m_ch, bounds.charge_return_C)
    residual = Q_field_W - Q_pb - Q_ch - Q_dump
    return RecycleSplit(T_next, m_f, m_pb, m_ch, m_dump, Q_pb, Q_ch, Q_dump, Q_field_W,
                        residual, T_next - T_in)


@dataclass
class FieldPoint:
    Q_W: float
    mdot: float
    T_out_C: float
    loss_W: float
    absorbed_W: float
    spill_W: float
    operating: bool


def darcy_colebrook_dp(mdot, rho, mu, D=0.066, L=600.0, eps=4.5e-5):
    """Pipe frictional pressure drop (Pa) using laminar Poiseuille or Colebrook-White."""
    if mdot <= 0.0 or L <= 0.0:
        return 0.0
    area = math.pi * D * D / 4.0
    v = mdot / (rho * area)
    re = rho * v * D / mu
    if re < 2300.0:
        f = 64.0 / max(re, 1e-6)
    else:
        inv_sf = -1.8 * math.log10((eps / (3.7 * D)) ** 1.11 + 6.9 / re)
        for _ in range(5):
            inv_sf = -2.0 * math.log10(eps / (3.7 * D) + 2.51 * inv_sf / re)
        f = 1.0 / (inv_sf * inv_sf)
    return f * (L / D) * 0.5 * rho * v * v


class ControlledField:
    def __init__(self, cfg, fluid, hot, elevation, segments=16, optical_scale=1.0,
                 cold_C=None, eps_scale=1.0):
        self.cfg = deepcopy(cfg)
        self.cfg['optics']['intercept_model'] = 'fixed'
        self.cfg['optics']['reflectance'] *= optical_scale
        self.coll = build_collector(self.cfg, fluid, air=AirProperties(elevation), sky_model='swinbank')
        if eps_scale == 1.0:
            self.coll.geom.eps_abs = eps_abs_PTR70
        else:
            self.coll.geom.eps_abs = lambda T: eps_scale * eps_abs_PTR70(T)
        self.hot = hot
        self.cold = cfg['htf']['T_cold_C'] if cold_C is None else float(cold_C)
        self.segments = segments
        self.htf = self.coll.htf
        self.delta_h = enthalpy(self.htf, hot, self.cold)
        self.minimum_flow, self.maximum_flow = 0.5, 60.0

    def march(self, q_per_m, ambient, wind, mdot, T_in):
        """Axial enthalpy transport: m dh/dx = q_abs' - q_loss'(T).

        Temperature is capped only to evaluate the overshoot sign at low flow.
        Operating points that hit the target remain inside the cap.
        """
        T = T_in
        loss = useful = 0.0
        dx = self.coll.L_total / self.segments
        T_lo = min(self.cold, T_in) - 40.0
        T_hi = min(self.hot + 50.0, getattr(self.htf, 'T_max_C', self.hot + 50.0))
        if T_hi <= self.hot + 0.05:
            T_hi = self.hot + 1.0
        for _ in range(self.segments):
            T_eval = min(max(T, T_lo), T_hi)
            r0 = hce_steady(T_eval, mdot, q_per_m, ambient, wind, self.coll.geom, self.htf,
                            air=self.coll.air, sky_model='swinbank')
            T_mid = T_eval + 0.5 * r0.q_useful_per_m * dx / (mdot * self.htf._cp(T_eval))
            T_mid = min(max(T_mid, T_lo), T_hi)
            r = hce_steady(T_mid, mdot, q_per_m, ambient, wind, self.coll.geom, self.htf,
                           air=self.coll.air, sky_model='swinbank')
            h_out = enthalpy(self.htf, T, self.cold) + r.q_useful_per_m * dx / mdot
            h_hi = enthalpy(self.htf, T_hi, self.cold)
            h_lo = enthalpy(self.htf, T_lo, self.cold)
            if h_out >= h_hi:
                T = T_hi
            elif h_out <= h_lo:
                T = T_lo
            else:
                T = brentq(lambda t: enthalpy(self.htf, t, self.cold) - h_out, T_lo, T_hi)
            loss += r.q_loss_per_m * dx
            useful += r.q_useful_per_m * dx
        return loss, T, useful

    def point(self, dni, angle, ambient, wind, allowed=True, T_in=None):
        T_in = self.cold if T_in is None else T_in
        absorbed = self.coll.optics.absorbed_power_per_length(angle, dni) * self.coll.L_total if allowed else 0.0
        if absorbed <= 0:
            return FieldPoint(0, 0, T_in, 0, 0, 0, False)
        q = absorbed / self.coll.L_total
        tol = 0.05

        def outlet(mdot):
            return self.march(q, ambient, wind, mdot, T_in)[1]

        T_min = outlet(self.minimum_flow)
        if T_min < self.hot - tol:
            loss, _, _ = self.march(q, ambient, wind, self.minimum_flow, T_in)
            return FieldPoint(0, 0, T_in, loss, absorbed, 0, False)
        T_max = outlet(self.maximum_flow)
        if T_max > self.hot + tol:
            def gap(scale):
                return self.march(q * scale, ambient, wind, self.maximum_flow, T_in)[1] - self.hot
            scale = brentq(gap, 1e-6, 1.0)
            loss, T_out, useful = self.march(q * scale, ambient, wind, self.maximum_flow, T_in)
            return FieldPoint(useful, self.maximum_flow, T_out, loss, absorbed,
                              absorbed - loss - useful, True)
        if abs(T_min - self.hot) <= tol:
            mdot = self.minimum_flow
        elif abs(T_max - self.hot) <= tol:
            mdot = self.maximum_flow
        else:
            mdot = brentq(lambda m: outlet(m) - self.hot, self.minimum_flow, self.maximum_flow)
        loss, T_out, useful = self.march(q, ambient, wind, mdot, T_in)
        return FieldPoint(useful, mdot, T_out, loss, absorbed, absorbed - loss - useful, True)


def prepare_weather(records, site, field):
    """Resource denominator is full measured DNI, independent of collection gates."""
    rows = []
    for dt, dni, ambient, wind in records:
        sun = solar_position(dt, site)
        angle = incidence_angle(sun, site.get('axis', 'NS'))
        allowed = sun.zenith_deg < 88 and angle < 75 and dni >= 50
        point = field.point(dni, angle, ambient, wind, allowed)
        rows.append((dt, dni, ambient, wind, point))
    return rows


@dataclass(frozen=True)
class DrainConfig:
    """Parameters for Strategy 5: nightly gravity draining with compressed-air assist and solar preheat/refill."""
    drain_scope: str = 'full_loop'  # 'full_loop' or 'receivers_only'
    residual_frac: float = 0.03
    valve_trace_loss_frac: float = 0.05
    drain_transit_dT_K: float = 5.0
    refill_margin_above_guard_K: float = 15.0
    refill_duration_h: float = 0.25
    refill_static_head_m: float = 6.0
    header_steel_kg: float = 1500.0
    purge_loop_volumes: float = 2.0
    air_pressure_gauge_MPa: float = 0.6
    compressor_kWh_per_Nm3: float = 0.11
    cold_tank_freeboard_frac: float = 0.10
    cold_tank_min_heel_frac: float = 0.10
    cold_tank_upsize_enabled: bool = True


def empty_receiver_loss_per_m(T_abs_C, ambient_C, wind, geom, air=None, sky_model='swinbank'):
    """Exact 1-D annulus-to-ambient heat loss (W/m) for a drained empty absorber tube at T_abs_C."""
    from msptc.atmosphere import sky_temp_C
    T_abs = float(T_abs_C) + 273.15
    T_amb = float(ambient_C) + 273.15
    T_sky = (sky_temp_C(ambient_C, sky_model) if sky_model is not None else (ambient_C - 8.0)) + 273.15
    eps_a = geom.eps_abs(T_abs_C) if callable(geom.eps_abs) else geom.eps_abs
    denom = 1.0 / eps_a + (1.0 - geom.eps_glass) / geom.eps_glass * (geom.d_abs_out_m / geom.d_glass_in_m)
    A_abs_out = math.pi * geom.d_abs_out_m
    A_glass_out = math.pi * geom.d_glass_out_m

    def balance(T_g_C):
        T_g = T_g_C + 273.15
        q_ann = SIGMA * A_abs_out * (T_abs ** 4 - T_g ** 4) / denom
        T_film_C = 0.5 * (T_g + T_amb) - 273.15
        h_w = _h_wind(wind, geom.d_glass_out_m, air, T_film_C)
        q_ext = h_w * A_glass_out * (T_g - T_amb) + SIGMA * geom.eps_glass * A_glass_out * (T_g ** 4 - T_sky ** 4)
        return q_ann - q_ext

    lo = min(ambient_C, T_abs_C) - 35.0
    hi = max(ambient_C, T_abs_C) + 35.0
    T_g_sol = brentq(balance, lo, hi, xtol=1e-6)
    T_g = T_g_sol + 273.15
    return SIGMA * A_abs_out * (T_abs ** 4 - T_g ** 4) / denom


class ReceiverStandby:
    """Lumped receiver sensible heat; substeps prevent instant cooldown.

    No phase change is allowed. Correlation extrapolation is explicit for hypothetical salts.
    Startup to the cold header is charged to solar heat, never obtained for free.
    """
    def __init__(self, field, minimum_C, guard=12, strategy='steady', substep_s=300,
                 initial_C=None, header=None, recirc_dT_K=10.0, drain_cfg: DrainConfig | None = None):
        self.field, self.guard_C, self.strategy = field, minimum_C + guard, strategy
        self.dt = substep_s
        self.temperature = field.cold if initial_C is None else initial_C
        header_cfg = header or {}
        self.header_len = float(header_cfg.get('length_m', 0.0))
        self.header_U = float(header_cfg.get('U_W_mK', 0.0))
        self.header_inv = float(header_cfg.get('inventory_m3', 0.0))
        self.recirc_dT_K = float(recirc_dT_K)
        self.drain_cfg = drain_cfg or DrainConfig()
        g = field.coll.geom
        self.vol_receiver = math.pi * g.d_abs_in_m**2 / 4 * field.coll.L_total
        self.vol_header = self.header_inv
        self.rho_cold = field.htf._rho(field.cold)
        self.mass_fluid = self.rho_cold * self.vol_receiver
        self.mass_metal = 8000 * math.pi * (g.d_abs_out_m**2 - g.d_abs_in_m**2) / 4 * field.coll.L_total
        self.mass_header = self.rho_cold * self.header_inv if self.header_inv > 0.0 else 0.0
        self.mass_loop_total = self.mass_fluid + self.mass_header
        self.mass_header_steel = self.drain_cfg.header_steel_kg if self.header_len > 0.0 else 0.0

        # State for 'drain_refill'
        if self.strategy == 'drain_refill':
            if field.htf.__class__.__name__ == 'TherminolVP1':
                raise ValueError("'drain_refill' strategy is only supported for molten-salt HTF")
            if self.drain_cfg.drain_scope not in ('full_loop', 'receivers_only'):
                raise ValueError(f"Unknown drain_scope: {self.drain_cfg.drain_scope}")
            self.state = 'DRAINED'
            self.vol_drainable = (
                self.vol_receiver + self.vol_header
                if self.drain_cfg.drain_scope == 'full_loop'
                else self.vol_receiver
            )
            self.vol_drain = (1.0 - self.drain_cfg.residual_frac) * self.vol_drainable
            self.mass_drain = self.rho_cold * self.vol_drain
            self.mass_residual_rec = self.drain_cfg.residual_frac * self.mass_fluid
            self.mass_residual_hdr = (
                self.drain_cfg.residual_frac * self.mass_header
                if self.drain_cfg.drain_scope == 'full_loop'
                else self.mass_header
            )
            self.loop_salt_mass_kg = self.mass_loop_total - self.mass_drain
            self.tank_drained_salt_mass_kg = self.mass_drain
            self.T_rec_steel = 10.0 if initial_C is None else float(initial_C)
            self.T_hdr_steel = (10.0 if initial_C is None else float(initial_C)) if self.drain_cfg.drain_scope == 'full_loop' else self.guard_C
            self.T_refill = min(max(self.guard_C + self.drain_cfg.refill_margin_above_guard_K, self.guard_C), field.cold)
        else:
            self.state = 'FILLED'
            self.vol_drainable = 0.0
            self.vol_drain = 0.0
            self.mass_drain = 0.0
            self.loop_salt_mass_kg = self.mass_loop_total
            self.tank_drained_salt_mass_kg = 0.0
            self.T_rec_steel = self.temperature
            self.T_hdr_steel = self.temperature
            self.T_refill = field.cold

    def energy(self, T):
        if self.strategy == 'drain_refill' and self.state == 'DRAINED':
            e = (
                self.mass_metal * 500.0 * (self.T_rec_steel - self.guard_C)
                + self.mass_residual_rec * enthalpy(self.field.htf, self.T_rec_steel, self.guard_C)
            )
            if self.drain_cfg.drain_scope == 'full_loop':
                e += (
                    self.mass_header_steel * 500.0 * (self.T_hdr_steel - self.guard_C)
                    + self.mass_residual_hdr * enthalpy(self.field.htf, self.T_hdr_steel, self.guard_C)
                )
            else:
                e += (
                    self.mass_header_steel * 500.0 * (self.T_hdr_steel - self.guard_C)
                    + self.mass_header * enthalpy(self.field.htf, self.T_hdr_steel, self.guard_C)
                )
            return e
        e = self.mass_fluid * enthalpy(self.field.htf, T, self.guard_C) + self.mass_metal * 500 * (T - self.guard_C)
        if self.mass_header > 0.0:
            e += self.mass_header * enthalpy(self.field.htf, T, self.guard_C)
        return e

    def q_loss(self, T, ambient, wind):
        # Proxy cp/rho are intentionally used outside Solar Salt's empirical interval.
        htf = deepcopy(self.field.htf)
        htf.T_min_C = min(htf.T_min_C, self.guard_C)
        r = hce_steady(T, .5, 0, ambient, wind, self.field.coll.geom, htf,
                       air=self.field.coll.air, sky_model='swinbank')
        q = r.q_loss_per_m * self.field.coll.L_total
        if self.header_U > 0.0 and self.header_len > 0.0:
            q += self.header_U * self.header_len * (T - ambient)
        return q

    def q_loss_empty_rec(self, T_abs_C, ambient, wind):
        return empty_receiver_loss_per_m(
            T_abs_C, ambient, wind, self.field.coll.geom,
            air=self.field.coll.air, sky_model='swinbank',
        ) * self.field.coll.L_total

    def step(self, ambient, wind, dt, available_solar_J):
        """Return delivered solar, electric/thermal maintenance, startup, cooling loss."""
        if self.strategy == 'none':
            return available_solar_J, 0.0, 0.0, 0.0
        if self.strategy == 'steady':
            needed = max(self.q_loss(self.guard_C, ambient, wind), 0) * dt if available_solar_J <= 0 else 0.0
            return available_solar_J, needed, 0.0, 0.0
        if self.strategy == 'recirc':
            if self.field.htf.__class__.__name__ == 'TherminolVP1':
                raise ValueError("'recirc' strategy is only supported for molten-salt HTF")
            if available_solar_J > 0:
                return available_solar_J, 0.0, 0.0, 0.0
            T_loop = self.field.cold - 0.5 * self.recirc_dT_K
            needed = max(self.q_loss(T_loop, ambient, wind), 0.0) * dt
            return available_solar_J, needed, 0.0, 0.0
        start_needed = max(self.energy(self.field.cold) - self.energy(self.temperature), 0.0)
        if available_solar_J > 0:
            used = min(start_needed, available_solar_J)
            target = self.energy(self.temperature) + used
            if used:
                self.temperature = brentq(lambda t: self.energy(t) - target, self.guard_C, self.field.cold + 1e-6)
            if available_solar_J > used:
                # The lump represents the cold-header inventory, not the hot outlet.
                self.temperature = self.field.cold
            return available_solar_J - used, 0.0, used, 0.0
        heating = cooling = 0.0
        remaining = dt
        while remaining > 0:
            step = min(self.dt, remaining)
            loss = self.q_loss(self.temperature, ambient, wind) * step
            before = self.energy(self.temperature)
            needed = max(loss - before, 0.0)
            after = before - loss + needed
            self.temperature = brentq(lambda t: self.energy(t) - after,
                                      self.guard_C, max(self.temperature, ambient, self.guard_C) + 5)
            heating += needed
            cooling += loss
            remaining -= step
        return 0.0, heating, 0.0, cooling

    def step_drain_refill(self, ambient, wind, dt, sun_up: bool, absorbed_W: float,
                          available_solar_J: float, avail_cold_tank_vol_m3: float, eta_pump: float = 0.7):
        """Step Strategy 5 (nightly gravity draining, compressed-air purge, solar preheat & refill).

        Returns dict with:
          solar_to_dispatch_J, electric_heat_J, startup_J, cooling_J,
          solar_preheat_J, header_preheat_elec_J, air_comp_J, refill_pump_J,
          tank_drain_load_J, drain_triggered, drain_blocked, refill_triggered,
          refill_deferred, daytime_cloud_filled
        """
        dc = self.drain_cfg
        out = {
            'solar_to_dispatch_J': 0.0,
            'electric_heat_J': 0.0,
            'startup_J': 0.0,
            'cooling_J': 0.0,
            'solar_preheat_J': 0.0,
            'header_preheat_elec_J': 0.0,
            'air_comp_J': 0.0,
            'refill_pump_J': 0.0,
            'tank_drain_load_J': 0.0,
            'drain_triggered': 0,
            'drain_blocked': 0,
            'refill_triggered': 0,
            'refill_deferred': 0,
            'daytime_cloud_filled': 0,
        }
        cp_cold = self.field.htf._cp(self.field.cold)

        # Case 1: Loop is FILLED
        if self.state == 'FILLED':
            if available_solar_J > 0.0:
                # Reheat from standby temperature to cold header if needed (e.g. after daytime cloud gap)
                start_needed = max(self.energy(self.field.cold) - self.energy(self.temperature), 0.0)
                used = min(start_needed, available_solar_J)
                if used > 0.0:
                    target = self.energy(self.temperature) + used
                    self.temperature = brentq(lambda t: self.energy(t) - target, self.guard_C, self.field.cold + 1e-6)
                if available_solar_J > used:
                    self.temperature = self.field.cold
                out['solar_to_dispatch_J'] = available_solar_J - used
                out['startup_J'] = used
                return out

            # No useful solar output in this hour
            if sun_up:
                # Daytime cloud gap: keep filled, cool passively with electric backup at T_g
                out['daytime_cloud_filled'] = 1
                heating = cooling = 0.0
                remaining = dt
                while remaining > 0.0:
                    step = min(self.dt, remaining)
                    loss = self.q_loss(self.temperature, ambient, wind) * step
                    before = self.energy(self.temperature)
                    needed = max(loss - before, 0.0)
                    after = before - loss + needed
                    self.temperature = brentq(lambda t: self.energy(t) - after,
                                              self.guard_C, max(self.temperature, ambient, self.guard_C) + 5.0)
                    heating += needed
                    cooling += loss
                    remaining -= step
                out['electric_heat_J'] = heating
                out['cooling_J'] = cooling
                return out

            # Sunset / Nighttime: attempt single gravity drain to cold tank
            if avail_cold_tank_vol_m3 >= self.vol_drain - 1e-9:
                T_loop = self.temperature
                T_arr = max(T_loop - dc.drain_transit_dT_K, self.guard_C - 5.0)
                self.state = 'DRAINED'
                self.loop_salt_mass_kg -= self.mass_drain
                self.tank_drained_salt_mass_kg += self.mass_drain
                self.T_rec_steel = T_loop
                self.T_hdr_steel = T_loop if dc.drain_scope == 'full_loop' else self.guard_C
                out['drain_triggered'] = 1
                out['tank_drain_load_J'] = self.mass_drain * self.field.htf._cp(0.5 * (self.field.cold + T_arr)) * max(self.field.cold - T_arr, 0.0)
                if dc.air_pressure_gauge_MPa > 0.0 and dc.purge_loop_volumes > 0.0:
                    v_air_nm3 = (
                        dc.purge_loop_volumes * self.vol_drain
                        * ((0.101325 + dc.air_pressure_gauge_MPa) / 0.101325)
                        * (293.15 / (T_loop + 273.15))
                    )
                    out['air_comp_J'] = v_air_nm3 * dc.compressor_kWh_per_Nm3 * 3.6e6
                # Cool drained hardware for this first hour (and apply valve trace heating)
            else:
                # Cold tank lacks receiving space: fall back to filled inertia standby for this hour
                out['drain_blocked'] = 1
                heating = cooling = 0.0
                remaining = dt
                while remaining > 0.0:
                    step = min(self.dt, remaining)
                    loss = self.q_loss(self.temperature, ambient, wind) * step
                    before = self.energy(self.temperature)
                    needed = max(loss - before, 0.0)
                    after = before - loss + needed
                    self.temperature = brentq(lambda t: self.energy(t) - after,
                                              self.guard_C, max(self.temperature, ambient, self.guard_C) + 5.0)
                    heating += needed
                    cooling += loss
                    remaining -= step
                out['electric_heat_J'] = heating
                out['cooling_J'] = cooling
                return out

        # Case 2: Loop is DRAINED
        # Check if solar preheat & refill can proceed (sun_up and absorbed_W > 0)
        C_rec_empty = self.mass_metal * 500.0 + self.mass_residual_rec * cp_cold
        C_hdr_empty = self.mass_header_steel * 500.0 + self.mass_residual_hdr * cp_cold
        hdr_U_eff = self.header_U * self.header_len if (self.header_U > 0.0 and self.header_len > 0.0) else 0.0

        if sun_up and absorbed_W > 0.0:
            elapsed = 0.0
            remaining = dt
            preheat_reached = (self.T_rec_steel >= self.T_refill - 1e-6)
            solar_preheat_used = 0.0
            while remaining > 0.0 and not preheat_reached:
                step = min(self.dt, remaining)
                q_loss_rec = self.q_loss_empty_rec(self.T_rec_steel, ambient, wind)
                q_net = absorbed_W - q_loss_rec
                if q_net > 0.0 and self.T_rec_steel < self.T_refill:
                    dT_needed = self.T_refill - self.T_rec_steel
                    t_need = C_rec_empty * dT_needed / q_net
                    if t_need <= step:
                        self.T_rec_steel = self.T_refill
                        solar_preheat_used += absorbed_W * t_need
                        elapsed += t_need
                        remaining -= t_need
                        preheat_reached = True
                        break
                    self.T_rec_steel += q_net * step / C_rec_empty
                    solar_preheat_used += absorbed_W * step
                else:
                    # Passive cool if absorbed < loss
                    self.T_rec_steel = max(ambient - 5.0, self.T_rec_steel + q_net * step / C_rec_empty)
                # Cool header passively during preheat substeps if full_loop
                if dc.drain_scope == 'full_loop' and hdr_U_eff > 0.0:
                    q_lh = hdr_U_eff * (self.T_hdr_steel - ambient)
                    self.T_hdr_steel = max(ambient, self.T_hdr_steel - q_lh * step / C_hdr_empty)
                    out['cooling_J'] += q_lh * step
                out['cooling_J'] += q_loss_rec * step
                elapsed += step
                remaining -= step

            # If receiver reached T_refill and useful solar delivery is available, refill!
            if preheat_reached and available_solar_J > 0.0:
                if dc.drain_scope == 'full_loop':
                    hdr_elec = C_hdr_empty * max(self.T_refill - self.T_hdr_steel, 0.0)
                    self.T_hdr_steel = self.T_refill
                    out['header_preheat_elec_J'] = hdr_elec
                    out['electric_heat_J'] += hdr_elec
                else:
                    # receivers_only: header stayed filled at T_g during elapsed preheat time
                    if hdr_U_eff > 0.0 and elapsed > 0.0:
                        hdr_keep = max(hdr_U_eff * (self.guard_C - ambient), 0.0) * elapsed
                        out['electric_heat_J'] += hdr_keep
                        out['cooling_J'] += hdr_keep

                # Refill pumping electricity
                mdot_fill = self.mass_drain / max(dc.refill_duration_h * 3600.0, 60.0)
                dp_fill = darcy_colebrook_dp(
                    mdot_fill, self.rho_cold, self.field.htf._mu(self.field.cold),
                    D=self.field.coll.geom.d_abs_in_m, L=self.field.coll.L_total + self.header_len,
                )
                out['refill_pump_J'] = self.mass_drain * (9.81 * dc.refill_static_head_m + dp_fill / self.rho_cold) / max(eta_pump, 0.1)

                # Transition to FILLED
                self.state = 'FILLED'
                self.loop_salt_mass_kg += self.mass_drain
                self.tank_drained_salt_mass_kg -= self.mass_drain
                out['refill_triggered'] = 1

                # Remaining fraction of the hour after preheat + refill delay
                frac_collect = max(0.0, 1.0 - elapsed / dt - dc.refill_duration_h)
                gross_solar_rem = available_solar_J * frac_collect
                # Residual sensible gap from T_refill (rec) & T_hdr_steel (hdr) up to 290 C
                res_debit = (
                    (self.mass_metal * 500.0 + self.mass_residual_rec * cp_cold) * max(self.field.cold - self.T_rec_steel, 0.0)
                    + (self.mass_header_steel * 500.0 + self.mass_residual_hdr * cp_cold) * max(self.field.cold - self.T_hdr_steel, 0.0)
                )
                delivered = max(0.0, gross_solar_rem - res_debit)
                self.temperature = self.field.cold
                self.T_rec_steel = self.field.cold
                self.T_hdr_steel = self.field.cold
                out['solar_to_dispatch_J'] = delivered
                out['startup_J'] = max(0.0, available_solar_J - delivered)
                out['solar_preheat_J'] = solar_preheat_used + min(res_debit, gross_solar_rem)
                return out

            # Otherwise refill deferred (either T_rec < T_refill or DNI too weak for 540 C)
            out['refill_deferred'] = 1
            out['solar_preheat_J'] = solar_preheat_used
            out['startup_J'] = available_solar_J
            # Passive cooling / trace during remaining time if any
            if dc.drain_scope == 'full_loop' and remaining > 0.0:
                if hdr_U_eff > 0.0:
                    q_lh = hdr_U_eff * (self.T_hdr_steel - ambient)
                    self.T_hdr_steel = max(ambient, self.T_hdr_steel - q_lh * remaining / C_hdr_empty)
                    out['cooling_J'] += q_lh * remaining
                if dc.valve_trace_loss_frac > 0.0:
                    q_tr = dc.valve_trace_loss_frac * max(self.q_loss(self.guard_C, ambient, wind), 0.0)
                    out['electric_heat_J'] += q_tr * remaining
            elif dc.drain_scope == 'receivers_only' and hdr_U_eff > 0.0:
                hdr_keep = max(hdr_U_eff * (self.guard_C - ambient), 0.0) * dt
                out['electric_heat_J'] += hdr_keep
                out['cooling_J'] += hdr_keep
            return out

        # Night / zero-DNI while DRAINED: passive cooling of drained steel + valve trace (or filled header)
        remaining = dt
        while remaining > 0.0:
            step = min(self.dt, remaining)
            q_lr = self.q_loss_empty_rec(self.T_rec_steel, ambient, wind)
            self.T_rec_steel = max(ambient - 5.0, self.T_rec_steel - q_lr * step / C_rec_empty)
            out['cooling_J'] += q_lr * step
            if dc.drain_scope == 'full_loop' and hdr_U_eff > 0.0:
                q_lh = hdr_U_eff * (self.T_hdr_steel - ambient)
                self.T_hdr_steel = max(ambient, self.T_hdr_steel - q_lh * step / C_hdr_empty)
                out['cooling_J'] += q_lh * step
            remaining -= step
        if dc.drain_scope == 'full_loop':
            if dc.valve_trace_loss_frac > 0.0:
                q_tr = dc.valve_trace_loss_frac * max(self.q_loss(self.guard_C, ambient, wind), 0.0)
                out['electric_heat_J'] += q_tr * dt
        else:
            if hdr_U_eff > 0.0:
                hdr_keep = max(hdr_U_eff * (self.guard_C - ambient), 0.0) * dt
                out['electric_heat_J'] += hdr_keep
                out['cooling_J'] += hdr_keep
        return out


def annual(cfg, field, weather, site, hours=6, strategy='steady', minimum_C=None,
           guard=12, tes_supply=False, detailed=False, rated_thermal_W=None, initial_E_J=0.0,
           initial_receiver_C=None, recycle_charge_return=False, solar_multiple=2.5,
           header=None, pump=None, dispatch='nonvalley', tank_loss_frac=0.015, tank_ref='own',
           drain_cfg: DrainConfig | None = None):
    """Single annual dispatch and accounting path for every Paper A comparison.

    Default oil TES uses pinch-feasible 375/305/360/320 C bounds. The hydraulic
    field inlet stays at the cold header; unstored charge-return enthalpy is an
    explicit dump unless recycle_charge_return mixes the actual charge-return
    mass back into the inlet. That recycle path is a reduced header mix, not a
    UA/pressure-drop HX design. 0 h storage and a full tank have no charge
    branch, so they cannot raise the inlet temperature.
    """
    if dispatch not in ('nonvalley', 'peak_first'):
        raise ValueError(f'Unknown dispatch mode: {dispatch}')
    if tank_ref not in ('own', 'salt515'):
        raise ValueError(f'Unknown tank_ref mode: {tank_ref}')
    dt = 3600.0
    indirect = field.htf.__class__.__name__ == 'TherminolVP1'
    hot, cold = field.hot, field.cold
    approach = cfg['storage']['dT_approach_C'] if indirect else 0.0
    bounds = storage_boundaries(hot, cold, approach, indirect)
    design = field.point(900, 0, 25, 3)
    rated = rated_thermal_W if rated_thermal_W is not None else design.Q_W / solar_multiple
    pb_cfg = cfg if pump is None else {
        **cfg, 'powerblock': {**cfg['powerblock'], 'parasitic_frac': float(pump['aux_frac'])}
    }
    pb = PowerBlock(pb_cfg)
    cap_J = hours * dt * rated
    dT_ref = (540.0 - 25.0) if tank_ref == 'salt515' else (bounds.store_hot_C - 25)
    ua = tank_loss_frac * cap_J / 86400 / dT_ref if cap_J else 0.0
    tes = FixedTemperatureTES(cap_J, bounds.store_hot_C, bounds.store_cold_C, ua, E_J=initial_E_J)
    freeze = ReceiverStandby(field, minimum_C if minimum_C is not None else field.htf.freeze_point_C,
                             guard, strategy, initial_C=initial_receiver_C, header=header, drain_cfg=drain_cfg)
    dc = freeze.drain_cfg
    if strategy == 'drain_refill' and cap_J > 0.0 and dc.cold_tank_upsize_enabled:
        rho_sc = field.htf._rho(bounds.store_cold_C)
        v_active = cap_J / (enthalpy(field.htf, bounds.store_hot_C, bounds.store_cold_C) * rho_sc)
        v_cold_nom = v_active / max(1.0 - dc.cold_tank_freeboard_frac - dc.cold_tank_min_heel_frac, 0.1)
        v_extra_gross = freeze.vol_drain / max(1.0 - dc.cold_tank_freeboard_frac, 0.1)
        drain_ua_scale = ((v_cold_nom + v_extra_gross) / v_cold_nom) ** (2.0 / 3.0)
    else:
        v_active = (cap_J / (enthalpy(field.htf, bounds.store_hot_C, bounds.store_cold_C) * field.htf._rho(bounds.store_cold_C))) if cap_J > 0.0 else 0.0
        drain_ua_scale = 1.0
    econ, market = cfg['economics'], cfg['market']
    peak_set = set(market['peak_hours'])
    area = field.coll.aperture_m * field.coll.L_total
    rated_e = rated * pb.cycle_efficiency(hot)[1]
    capital = capex_total(econ, area, cap_J / 3.6e6, rated_e / 1e6, indirect)
    rows = []
    totals = {k: 0.0 for k in ['solar', 'generated', 'export', 'import', 'receiver_heat', 'tank_heat',
                               'tes_freeze', 'recirc_tes', 'pump', 'startup', 'tank_loss', 'charge',
                               'discharge', 'dumped', 'hx_unstored', 'revenue', 'purchase',
                               'exsolar', 'cooling', 'solar_preheat', 'header_preheat_elec',
                               'air_comp', 'refill_pump', 'drain_tank_cooling']}
    drain_counts = {'drain_events': 0, 'drain_blocked_events': 0, 'refill_events': 0,
                    'refill_deferred_hours': 0, 'daytime_cloud_filled_hours': 0}
    max_residual = 0.0
    max_field_residual = 0.0
    max_salt_mass_residual_kg = 0.0
    start_E = tes.E_J
    start_receiver_J = freeze.energy(freeze.temperature)
    start_receiver_C = freeze.temperature
    for dt_utc, dni, ambient, wind, point in weather:
        before = tes.E_J
        T_in = cold
        extra_dump = 0.0
        drain_info = None
        if strategy == 'drain_refill':
            sun = solar_position(dt_utc, site)
            sun_up = sun.zenith_deg < 90.0
            soc = (tes.E_J / cap_J) if cap_J > 0.0 else 0.0
            v_avail = soc * v_active + (freeze.vol_drain if dc.cold_tank_upsize_enabled else 0.0)
            eta_p = float(pump['eta_pump']) if pump is not None else 0.7
            drain_info = freeze.step_drain_refill(
                ambient, wind, dt, sun_up, point.absorbed_W, point.Q_W * dt, v_avail, eta_pump=eta_p
            )
            solar_to_dispatch = drain_info['solar_to_dispatch_J']
            maintenance = drain_info['electric_heat_J']
            startup = drain_info['startup_J']
            cooling = drain_info['cooling_J']
            Qfield = solar_to_dispatch / dt
            qdirect = min(Qfield, rated)
            excess = max(Qfield - rated, 0.0) * dt
            q_to_tes, hx_unstored = charge_heat(field.htf, excess, hot, cold, bounds)
            for ck in drain_counts:
                key_map = {
                    'drain_events': 'drain_triggered',
                    'drain_blocked_events': 'drain_blocked',
                    'refill_events': 'refill_triggered',
                    'refill_deferred_hours': 'refill_deferred',
                    'daytime_cloud_filled_hours': 'daytime_cloud_filled',
                }
                drain_counts[ck] += int(drain_info[key_map[ck]])
        elif recycle_charge_return:
            remaining = max(tes.capacity_J - tes.E_J, 0.0)
            freeze_T = freeze.temperature
            sun = solar_position(dt_utc, site)
            angle = incidence_angle(sun, site.get('axis', 'NS'))
            allowed = sun.zenith_deg < 88 and angle < 75 and dni >= 50

            def recycle_at(T):
                freeze.temperature = freeze_T
                trial = field.point(dni, angle, ambient, wind, allowed, T_in=T)
                delivered, maint, start, cool = freeze.step(ambient, wind, dt, trial.Q_W * dt)
                q = delivered / dt
                return trial, delivered, maint, start, cool, recycle_header_split(
                    field.htf, q, T, hot, cold, bounds, rated, remaining, dt)

            point, solar_to_dispatch, maintenance, startup, cooling, split = recycle_at(cold)
            T_in = split.T_in_C
            if remaining > 0 and abs(split.T_in_C - cold) > 1e-6:
                lo, hi = cold, max(bounds.charge_return_C, split.T_in_C)
                g_lo = split.T_in_C - cold
                _, _, _, _, _, split_hi = recycle_at(hi)
                g_hi = split_hi.T_in_C - hi
                if g_lo * g_hi > 0:
                    raise RuntimeError(f'recycle header mix is not bracketed at {dt_utc}')
                T_in = brentq(lambda T: recycle_at(T)[-1].T_in_C - T, lo, hi, xtol=1e-6)
                point, solar_to_dispatch, maintenance, startup, cooling, split = recycle_at(T_in)
            tol_E = max(1e-6 * max(abs(split.Q_field_W), 1.0), 1.0)
            if abs(split.energy_residual_W) > tol_E:
                raise RuntimeError(
                    f'recycle energy residual {split.energy_residual_W} W at {dt_utc}')
            qdirect = split.Q_pb_W
            q_to_tes = split.Q_charge_W * dt
            hx_unstored = 0.0
            extra_dump = split.Q_dump_W * dt
        else:
            solar_to_dispatch, maintenance, startup, cooling = freeze.step(
                ambient, wind, dt, point.Q_W * dt)
            Qfield = solar_to_dispatch / dt
            qdirect = min(Qfield, rated)
            excess = max(Qfield - rated, 0.0) * dt
            q_to_tes, hx_unstored = charge_heat(field.htf, excess, hot, cold, bounds)
        if strategy == 'recirc':
            recirc_tes = tes.discharge(maintenance)
            tes_freeze = 0.0
            electric_heat = maintenance - recirc_tes
        else:
            tes_freeze = tes.discharge(maintenance) if tes_supply and bounds.delivery_C >= freeze.guard_C else 0.0
            recirc_tes = 0.0
            electric_heat = maintenance - tes_freeze
        recirc_pump_J = 0.0
        if strategy == 'recirc' and maintenance > 0.0:
            T_loop = freeze.field.cold - 0.5 * freeze.recirc_dT_K
            q_need_W = maintenance / dt
            cp_loop = field.htf._cp(T_loop)
            rho_loop = field.htf._rho(T_loop)
            mu_loop = field.htf._mu(T_loop)
            mdot_recirc = q_need_W / (cp_loop * freeze.recirc_dT_K)
            L_pipe = field.coll.L_total + freeze.header_len
            dp_recirc = darcy_colebrook_dp(mdot_recirc, rho_loop, mu_loop,
                                           D=field.coll.geom.d_abs_in_m, L=L_pipe)
            eta_p = float(pump['eta_pump']) if pump is not None else 0.7
            recirc_pump_J = (mdot_recirc * dp_recirc / (rho_loop * eta_p)) * dt
        local_hour = (dt_utc + timedelta(hours=site.get('tz_hours', 8))).hour
        price = tou_price(local_hour, market)
        high = price >= market['price_flat']
        charged, dumped = tes.charge(q_to_tes, bounds.store_hot_C)
        dumped += extra_dump
        max_field_residual = max(
            max_field_residual,
            abs(solar_to_dispatch - qdirect * dt - q_to_tes - hx_unstored - extra_dump))
        if dispatch == 'peak_first':
            if local_hour in peak_set:
                discharged = tes.discharge(max(rated - qdirect, 0) * dt)
            elif high:
                rem_peak = sum(1 for h in peak_set if h > local_hour)
                avail_flat = max(0.0, tes.E_J - rem_peak * rated * dt)
                discharged = tes.discharge(min(max(rated - qdirect, 0) * dt, avail_flat))
            else:
                discharged = 0.0
        else:
            discharged = tes.discharge(max(rated - qdirect, 0) * dt) if high else 0.0
        qstore = discharged / dt
        mix = mixed_temperature(field.htf, qdirect, hot, qstore, bounds.delivery_C, cold)
        generated = pb.electric_power(mix, qdirect + qstore).P_elec_W * dt
        field_pump_J = 0.0
        if pump is not None and point.mdot > 0.0:
            T_pump = 0.5 * (T_in + point.T_out_C)
            rho_f = field.htf._rho(T_pump)
            mu_f = field.htf._mu(T_pump)
            L_pipe = field.coll.L_total + freeze.header_len
            dp_f = darcy_colebrook_dp(point.mdot, rho_f, mu_f,
                                      D=field.coll.geom.d_abs_in_m, L=L_pipe)
            field_pump_J = (point.mdot * dp_f / (rho_f * float(pump['eta_pump']))) * dt
            generated = max(0.0, generated - field_pump_J)
        refill_pump_J = drain_info['refill_pump_J'] if drain_info is not None else 0.0
        air_comp_J = drain_info['air_comp_J'] if drain_info is not None else 0.0
        solar_preheat_J = drain_info['solar_preheat_J'] if drain_info is not None else 0.0
        hdr_preheat_elec_J = drain_info['header_preheat_elec_J'] if drain_info is not None else 0.0
        tank_drain_load_J = drain_info['tank_drain_load_J'] if drain_info is not None else 0.0
        standalone_drain_loss_J = 0.0
        if strategy == 'drain_refill' and cap_J == 0.0 and freeze.tank_drained_salt_mass_kg > 0.0:
            standalone_drain_loss_J = tank_loss_frac * freeze.tank_drained_salt_mass_kg * field.htf._cp(cold) * max(cold - ambient, 0.0) * dt / 86400.0
        pump_J = recirc_pump_J + field_pump_J + refill_pump_J
        tank_loss, tank_heat = tes.losses(
            ambient, dt, extra_requested_J=tank_drain_load_J + standalone_drain_loss_J, ua_scale=drain_ua_scale
        )
        heating = electric_heat + tank_heat + recirc_pump_J + air_comp_J + refill_pump_J
        export = max(generated - heating, 0)
        imported = max(heating - generated, 0)
        residual = tes.E_J - (before + charged - discharged - tes_freeze - recirc_tes - tank_loss)
        max_residual = max(max_residual, abs(residual))
        mass_res = abs((freeze.loop_salt_mass_kg + freeze.tank_drained_salt_mass_kg) - freeze.mass_loop_total)
        max_salt_mass_residual_kg = max(max_salt_mass_residual_kg, mass_res)
        values = {'solar': dni * area * dt, 'generated': generated, 'export': export,
                  'import': imported, 'receiver_heat': electric_heat, 'tank_heat': tank_heat,
                  'tes_freeze': tes_freeze, 'recirc_tes': recirc_tes, 'pump': pump_J,
                  'startup': startup, 'tank_loss': tank_loss,
                  'charge': charged, 'discharge': discharged, 'dumped': dumped,
                  'hx_unstored': hx_unstored,
                  'revenue': export / 3.6e6 * price, 'purchase': imported / 3.6e6 * price,
                  'exsolar': solar_exergy_W(dni * area, ambient) * dt, 'cooling': cooling,
                  'solar_preheat': solar_preheat_J, 'header_preheat_elec': hdr_preheat_elec_J,
                  'air_comp': air_comp_J, 'refill_pump': refill_pump_J,
                  'drain_tank_cooling': tank_drain_load_J + standalone_drain_loss_J}
        for k, v in values.items():
            totals[k] += v
        row_det = {'month': (dt_utc + timedelta(hours=site.get('tz_hours', 8))).month,
                   'dt_utc': dt_utc.isoformat(),
                   'ambient_C': ambient,
                   'dni_W_m2': dni,
                   'mdot_kg_s': point.mdot, 'T_in_C': T_in, 'T_out_C': point.T_out_C,
                   'T_standby_C': freeze.T_rec_steel if strategy == 'drain_refill' else freeze.temperature,
                   'T_hdr_C': freeze.T_hdr_steel if strategy == 'drain_refill' else freeze.temperature,
                   'loop_state': freeze.state,
                   'loop_salt_mass_kg': freeze.loop_salt_mass_kg,
                   'tank_drained_salt_mass_kg': freeze.tank_drained_salt_mass_kg,
                   'T_PB_C': mix,
                   'tes_J': tes.E_J, 'tes_residual_J': residual,
                   **{k + ('_CNY' if k in ['revenue', 'purchase'] else '_J'): v for k, v in values.items()}}
        if drain_info is not None:
            row_det.update({
                'drain_triggered': drain_info['drain_triggered'],
                'drain_blocked': drain_info['drain_blocked'],
                'refill_triggered': drain_info['refill_triggered'],
                'refill_deferred': drain_info['refill_deferred'],
                'daytime_cloud_filled': drain_info['daytime_cloud_filled'],
            })
        rows.append(row_det)
    annual_cost = capital * (crf(econ['discount_rate'], econ['lifetime_years']) + econ['opex_frac'])
    net = totals['export'] - totals['import']
    result = {k + '_MWh': totals[k] / 3.6e9 for k in totals if k not in ['revenue', 'purchase']}
    result.update({'net_MWh': net / 3.6e9, 'CAPEX_CNY': capital, 'annual_cost_CNY': annual_cost,
                   'revenue_CNY': totals['revenue'], 'purchase_CNY': totals['purchase'],
                   'LCOE_net_CNY_MWh': annual_cost / (net / 3.6e9) if net > 0 else float('inf'),
                   'LCOE_export_CNY_MWh': (annual_cost + totals['purchase']) / (totals['export'] / 3.6e9)
                   if totals['export'] > 0 else float('inf'),
                   'VF': totals['revenue'] / (totals['export'] / 3.6e6 * mean_price(market))
                   if totals['export'] > 0 else 0,
                   'eta_annual': net / totals['solar'], 'eta_exergy': net / totals['exsolar'],
                   'grid_CO2_t': net / 3.6e6 * .58 / 1000,
                   'rated_thermal_MW': rated / 1e6, 'rated_electric_MW': rated_e / 1e6,
                   'storage_kWhth': cap_J / 3.6e6, 'SM': solar_multiple,
                   'start_inventory_MWhth': start_E / 3.6e9,
                   'end_inventory_MWhth': tes.E_J / 3.6e9,
                   'inventory_gap_MWhth': (tes.E_J - start_E) / 3.6e9,
                   'tes_inventory_gap_MWhth': (tes.E_J - start_E) / 3.6e9,
                   'start_receiver_C': start_receiver_C,
                   'end_receiver_C': freeze.T_rec_steel if strategy == 'drain_refill' else freeze.temperature,
                   'start_receiver_MWhth': start_receiver_J / 3.6e9,
                   'end_receiver_MWhth': freeze.energy(freeze.temperature) / 3.6e9,
                   'receiver_inventory_gap_MWhth': (freeze.energy(freeze.temperature) - start_receiver_J) / 3.6e9,
                   'system_inventory_gap_MWhth': ((tes.E_J - start_E) + (freeze.energy(freeze.temperature) - start_receiver_J)) / 3.6e9,
                   'max_tes_residual_J': max_residual,
                   'max_field_energy_residual_J': max_field_residual,
                   'max_salt_mass_residual_kg': max_salt_mass_residual_kg,
                   'end_loop_state': freeze.state,
                   **drain_counts,
                   'receiver_strategy': strategy, 'tes_supply': tes_supply, 'hours': hours,
                   'recycle_charge_return': recycle_charge_return,
                   'storable_enthalpy_fraction': storable_enthalpy_fraction(field.htf, hot, cold, bounds),
                   'minimum_C': freeze.guard_C - guard, 'guard_C': guard,
                   'hot_C': hot, 'store_hot_C': bounds.store_hot_C, 'store_cold_C': bounds.store_cold_C,
                   'delivery_C': bounds.delivery_C, 'charge_return_C': bounds.charge_return_C,
                   'approach_K': bounds.approach_K,
                   'tank_loss_model': (
                       '1.5 percent of capacity per day at store_hot minus 25 C'
                       if tank_loss_frac == 0.015 and tank_ref == 'own'
                       else f'{tank_loss_frac * 100:.3g} percent of capacity per day ({tank_ref})'
                   ),
                   'cost_basis': 'inherited CNY screening scenario; not a traced procurement or literature conversion',
                   'elevation_m': field.coll.air.elev_m if hasattr(field.coll.air, 'elev_m') else None})
    return result, rows if detailed else None
