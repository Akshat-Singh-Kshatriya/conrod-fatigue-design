"""Zero-dimensional, single-zone diesel cycle model.

Closed part (IVC to EVO): first law of thermodynamics integrated with RK4,
  dp/dtheta = (gamma-1)/V * (dQ_comb - dQ_wall) - gamma * p / V * dV/dtheta
- combustion heat release: double Wiebe function (premixed + diffusion burn)
- wall heat transfer: Woschni correlation
- gamma(T) = 1.392 - 8.13e-5 T (Brunt), for air / burnt-gas mixtures

Open part (gas exchange): simple model. Blowdown from EVO decays to the
exhaust back pressure, the exhaust stroke sits at back pressure, the intake
stroke at boost pressure. Good enough for loads and torque; it is not a
gas-dynamics model.
"""
from dataclasses import dataclass, field
import math
import numpy as np

from .kinematics import cylinder_volume

R_GAS = 287.0                 # J/(kg K)
WOSCHNI_C1 = 2.28
WOSCHNI_C2_COMB = 3.24e-3     # m/(s K)
MOTORED_POLYTROPIC_N = 1.35


def gamma_of_T(T):
    return 1.392 - 8.13e-5 * T


def wiebe(theta, soc, duration, a, m):
    """Mass fraction burned and its derivative (per deg)."""
    z = np.clip((np.asarray(theta, dtype=float) - soc) / duration, 0.0, None)
    xb = 1 - np.exp(-a * z ** (m + 1))
    dxb = a * (m + 1) / duration * z ** m * np.exp(-a * z ** (m + 1))
    return xb, dxb


def chen_flynn_fmep(p_max_bar, mean_piston_speed):
    """Friction mean effective pressure (bar), Chen-Flynn form, heavy-duty diesel coefficients."""
    return 0.3 + 0.005 * p_max_bar + 0.09 * mean_piston_speed + 0.0009 * mean_piston_speed ** 2


@dataclass
class CycleResult:
    rpm: float
    fired: bool
    theta: np.ndarray          # deg, -360 .. 360
    V: np.ndarray              # m^3
    p: np.ndarray              # Pa
    T: np.ndarray              # K (NaN outside the closed part)
    xb: np.ndarray             # mass fraction burned
    hrr: np.ndarray            # apparent heat-release rate, J/deg
    q_wall: np.ndarray         # wall heat-loss rate, J/deg
    metrics: dict = field(default_factory=dict)


def run_cycle(spec, rpm=None, fired=True, dtheta=0.1):
    rpm = spec.rated_speed_rpm if rpm is None else rpm
    n_steps = int(round(720 / dtheta))
    theta = np.linspace(-360.0, 360.0, n_steps + 1)
    V, _ = cylinder_volume(spec, theta)

    Ap, B, Vd = spec.piston_area, spec.bore, spec.swept_volume
    r, l, Vc = spec.crank_radius, spec.conrod_length, spec.clearance_volume
    h_clear = Vc / Ap
    Sp = spec.mean_piston_speed(rpm)
    deg_per_s = 6.0 * rpm

    i_ivc = int(round((spec.ivc + 360) / dtheta))
    i_evo = int(round((spec.evo + 360) / dtheta))
    p_ivc = spec.p_intake
    T_ivc = spec.T_intake + spec.residual_heating
    V_ivc = V[i_ivc]
    m_charge = p_ivc * V_ivc / (R_GAS * T_ivc)
    m_fuel = m_charge * spec.phi / spec.afr_stoich if fired else 0.0
    Q_fuel = m_fuel * spec.lhv * spec.comb_eff

    a = spec.wiebe_a
    fp = spec.premix_fraction

    def vol(th):
        t = math.radians(th)
        s, c = math.sin(t), math.cos(t)
        S = math.sqrt(l * l - (r * s) ** 2)
        x = r * (1 - c) + l - S
        dx = r * s + r * r * s * c / S
        return Vc + Ap * x, Ap * dx * math.pi / 180, x

    def dwiebe(th, dur, m):
        if th <= spec.soc:
            return 0.0
        z = (th - spec.soc) / dur
        return a * (m + 1) / dur * z ** m * math.exp(-a * z ** (m + 1))

    def wall_loss(th, p, Vv, x):
        T = p * Vv / (m_charge * R_GAS)
        p_mot = p_ivc * (V_ivc / Vv) ** MOTORED_POLYTROPIC_N
        c2 = WOSCHNI_C2_COMB if (fired and th >= spec.soc) else 0.0
        w = WOSCHNI_C1 * Sp + c2 * Vd * T_ivc / (p_ivc * V_ivc) * (p - p_mot)
        w = max(w, 0.5 * WOSCHNI_C1 * Sp)
        h = 3.26 * B ** -0.2 * (p / 1e3) ** 0.8 * T ** -0.55 * w ** 0.8
        area = 2 * Ap + math.pi * B * (x + h_clear)    # head + piston crown + exposed liner
        return h * area * (T - spec.T_wall) / deg_per_s, T

    def dpdth(th, p):
        Vv, dV, x = vol(th)
        q_w, T = wall_loss(th, p, Vv, x)
        q_c = 0.0
        if fired:
            q_c = Q_fuel * (fp * dwiebe(th, spec.premix_duration, spec.wiebe_m_premix)
                            + (1 - fp) * dwiebe(th, spec.diffusion_duration, spec.wiebe_m_diff))
        g = gamma_of_T(T)
        return (g - 1) / Vv * (q_c - q_w) - g * p / Vv * dV

    # --- closed part: RK4 ---
    p = np.empty_like(theta)
    p[i_ivc] = p_ivc
    h = dtheta
    for i in range(i_ivc, i_evo):
        th, pi_ = theta[i], p[i]
        k1 = dpdth(th, pi_)
        k2 = dpdth(th + h / 2, pi_ + h / 2 * k1)
        k3 = dpdth(th + h / 2, pi_ + h / 2 * k2)
        k4 = dpdth(th + h, pi_ + h * k3)
        p[i + 1] = pi_ + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    # --- open part: simplified gas exchange ---
    p_evo = p[i_evo]
    for i in range(i_evo + 1, len(theta)):
        th = theta[i]
        if th <= 180:
            p[i] = spec.p_exhaust + (p_evo - spec.p_exhaust) * math.exp(-(th - spec.evo) / 10.0)
        else:
            p[i] = spec.p_exhaust
    p_overlap = 0.5 * (spec.p_exhaust + spec.p_intake)
    for i in range(0, i_ivc):
        th = theta[i]
        p[i] = spec.p_intake
        if th < -340:                       # valve overlap ramp at gas-exchange TDC
            p[i] = p_overlap + (spec.p_intake - p_overlap) * (th + 360) / 20
    ramp = theta > 340
    p[ramp] = spec.p_exhaust + (p_overlap - spec.p_exhaust) * (theta[ramp] - 340) / 20

    # --- post-processing on the closed part ---
    closed = slice(i_ivc, i_evo + 1)
    T = np.full_like(theta, np.nan)
    T[closed] = p[closed] * V[closed] / (m_charge * R_GAS)
    xb = np.zeros_like(theta)
    hrr = np.zeros_like(theta)
    if fired:
        xp, dxp = wiebe(theta, spec.soc, spec.premix_duration, a, spec.wiebe_m_premix)
        xd, dxd = wiebe(theta, spec.soc, spec.diffusion_duration, a, spec.wiebe_m_diff)
        xb = fp * xp + (1 - fp) * xd
        hrr = Q_fuel * (fp * dxp + (1 - fp) * dxd)
    q_wall = np.zeros_like(theta)
    for i in range(i_ivc, i_evo + 1):
        Vv, _, x = vol(theta[i])
        q_wall[i], _ = wall_loss(theta[i], p[i], Vv, x)

    # --- performance ---
    hp = (theta >= -180) & (theta <= 180)
    W_gross = np.trapezoid(p[hp], V[hp])
    W_net = np.trapezoid(p, V)
    imep_g = W_gross / Vd
    imep_n = W_net / Vd
    p_max = p.max()
    fmep = chen_flynn_fmep(p_max / 1e5, Sp) * 1e5
    bmep = imep_n - fmep
    cycles_per_s = rpm / 120
    P_ind = W_net * spec.n_cyl * cycles_per_s
    P_brake = bmep * Vd * spec.n_cyl * cycles_per_s
    torque_brake = bmep * spec.displacement / (4 * math.pi)
    fuel_rate = m_fuel * spec.n_cyl * cycles_per_s
    Q_wall_total = np.trapezoid(q_wall[closed], theta[closed])

    metrics = {
        "rpm": rpm,
        "trapped_mass_g": m_charge * 1e3,
        "fuel_per_cycle_mg": m_fuel * 1e6,
        "p_max_bar": p_max / 1e5,
        "theta_p_max_deg": float(theta[np.argmax(p)]),
        "T_max_K": float(np.nanmax(T)),
        "imep_gross_bar": imep_g / 1e5,
        "imep_net_bar": imep_n / 1e5,
        "pmep_bar": (imep_n - imep_g) / 1e5,
        "fmep_bar": fmep / 1e5,
        "bmep_bar": bmep / 1e5,
        "mech_eff": bmep / imep_n if imep_n > 0 else float("nan"),
        "indicated_eff_gross": W_gross / (m_fuel * spec.lhv) if fired else float("nan"),
        "indicated_power_kW": P_ind / 1e3,
        "brake_power_kW": P_brake / 1e3,
        "brake_torque_Nm": torque_brake,
        "bsfc_g_per_kWh": fuel_rate * 3.6e9 / P_brake if fired and P_brake > 0 else float("nan"),
        "heat_to_walls_pct_fuel": 100 * Q_wall_total / (m_fuel * spec.lhv) if fired else float("nan"),
        "energy_balance": {
            "Q_fuel_released_J": Q_fuel,
            "W_closed_J": float(np.trapezoid(p[closed], V[closed])),
            "Q_wall_J": float(Q_wall_total),
        },
    }
    return CycleResult(rpm, fired, theta, V, p, T, xb, hrr, q_wall, metrics)
