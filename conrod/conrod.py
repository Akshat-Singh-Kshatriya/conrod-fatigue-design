"""Connecting-rod shank design check: axial + whipping stress, buckling, fatigue.

Shank section: the standard "4t x 5t" I-section used in machine-design texts
(flange width 4t, depth 5t, web and flange thickness t):
    A = 11 t^2,  Ixx = 419 t^4 / 12  (bending in the plane of rotation),
    Iyy = 131 t^4 / 12               (bending out of that plane).
"""
from dataclasses import dataclass, asdict
import math
import numpy as np

from engine.cycle import run_cycle
from engine.kinematics import cylinder_forces
from .beam_fe import solve_pinned_beam_triangular, exact_max_moment
from .fatigue import (STEEL_42CrMo4_QT, endurance_limit, fatigue_notch_factor, safety_factors)


@dataclass(frozen=True)
class ISection:
    t: float = 0.0105            # m

    @property
    def area(self):
        return 11 * self.t ** 2

    @property
    def Ixx(self):
        return 419 * self.t ** 4 / 12

    @property
    def Iyy(self):
        return 131 * self.t ** 4 / 12

    @property
    def depth(self):
        return 5 * self.t

    @property
    def width(self):
        return 4 * self.t


@dataclass(frozen=True)
class ConrodDesign:
    section: ISection = ISection()
    Kt: float = 1.6              # shank-to-eye transition fillet, from charts
    q: float = 0.9               # notch sensitivity of a high-strength steel
    finish: str = "machined"
    reliability: float = 0.99


def johnson_euler_buckling(A, I, Le, Sy, E):
    """Critical load (N). Johnson parabola for short/intermediate columns, Euler beyond."""
    k = math.sqrt(I / A)
    slenderness = Le / k
    transition = math.sqrt(2 * math.pi ** 2 * E / Sy)
    if slenderness < transition:
        Pcr = A * (Sy - (Sy * slenderness / (2 * math.pi)) ** 2 / E)
        method = "Johnson"
    else:
        Pcr = math.pi ** 2 * E * I / Le ** 2
        method = "Euler"
    return Pcr, slenderness, method


def rankine_buckling(A, I, Le, sigma_c, a=1 / 7500):
    """Rankine-Gordon critical load (N), as in Indian machine-design texts."""
    k2 = I / A
    return sigma_c * A / (1 + a * Le ** 2 / k2)


def analyse_conrod(spec, rpm=None, design=ConrodDesign(), material=STEEL_42CrMo4_QT, cycle=None):
    rpm = spec.rated_speed_rpm if rpm is None else rpm
    cyc = cycle if cycle is not None else run_cycle(spec, rpm)
    f = cylinder_forces(spec, cyc.theta, cyc.p, rpm)
    sec = design.section
    L = spec.conrod_length
    r = spec.crank_radius
    omega = rpm * 2 * math.pi / 60
    E = material.E * 1e6
    Sy = material.Sy * 1e6

    # --- axial stress (tension positive) ---
    sigma_axial = -f["F_rod"] / sec.area / 1e6                    # MPa

    # --- whipping: transverse inertia, triangular load, pinned-pinned ---
    theta_rad = np.radians(cyc.theta)
    a_trans = r * omega ** 2 * np.sin(theta_rad + f["phi"])       # big-end transverse accel.
    # Transverse acceleration grows linearly from 0 (small end) to a_trans (big end), so
    # the inertia load is triangular; its total, m * a_trans / 2, needs w0 = m * a_trans / L.
    w0 = spec.m_conrod * a_trans / L                               # N/m at the big end
    M_whip = exact_max_moment(L, w0)                              # N*m, signed
    sigma_bend = M_whip * (sec.depth / 2) / sec.Ixx / 1e6         # MPa, outer fibre
    fibre_1 = sigma_axial + sigma_bend
    fibre_2 = sigma_axial - sigma_bend

    # FE cross-check of the worst whipping moment
    i_wmax = int(np.argmax(np.abs(w0)))
    fe = solve_pinned_beam_triangular(L, E * sec.Ixx, abs(w0[i_wmax]), 32)
    M_fe = float(fe["M_nodes"].max())

    # --- fatigue at the worse fibre ---
    Se, marin = endurance_limit(material, design.finish, "axial", None, design.reliability)
    Kf = fatigue_notch_factor(design.Kt, design.q)
    fibres = {}
    for name, sig in (("fibre_1", fibre_1), ("fibre_2", fibre_2)):
        s_max, s_min = float(sig.max()), float(sig.min())
        s_a = Kf * (s_max - s_min) / 2
        s_m = Kf * (s_max + s_min) / 2
        fibres[name] = {"sigma_max": s_max, "sigma_min": s_min, "sigma_a": s_a, "sigma_m": s_m,
                        "n": safety_factors(s_a, s_m, Se, material.Su, material.Sy)}
    worst = min(fibres, key=lambda k: fibres[k]["n"]["goodman"])

    # --- buckling (max compressive rod force) ---
    F_comp = float(f["F_rod"].max())
    Pcr_in, sl_in, m_in = johnson_euler_buckling(sec.area, sec.Ixx, L, Sy, E)          # pinned ends
    Pcr_out, sl_out, m_out = johnson_euler_buckling(sec.area, sec.Iyy, L / 2, Sy, E)   # fixed ends
    P_rankine = min(rankine_buckling(sec.area, sec.Ixx, L, Sy),
                    rankine_buckling(sec.area, sec.Iyy, L / 2, Sy))

    return {
        "rpm": rpm,
        "cycle": cyc,
        "forces": f,
        "sigma_axial": sigma_axial,
        "sigma_bend": sigma_bend,
        "fibre_1": fibre_1,
        "fibre_2": fibre_2,
        "summary": {
            "rpm": rpm,
            "section_t_mm": sec.t * 1e3,
            "section_area_mm2": sec.area * 1e6,
            "F_rod_comp_max_kN": F_comp / 1e3,
            "F_rod_tens_max_kN": float(-f["F_rod"].min()) / 1e3,
            "theta_F_comp_max_deg": float(cyc.theta[np.argmax(f["F_rod"])]),
            "M_whip_max_Nm": float(np.abs(M_whip).max()),
            "M_whip_FE_Nm": M_fe,
            "sigma_bend_max_MPa": float(np.abs(sigma_bend).max()),
            "Se_MPa": Se,
            "marin": marin,
            "Kf": Kf,
            "worst_fibre": worst,
            "fibres": fibres,
            "buckling": {
                "in_plane": {"Pcr_kN": Pcr_in / 1e3, "slenderness": sl_in, "method": m_in,
                             "n": Pcr_in / F_comp},
                "out_of_plane": {"Pcr_kN": Pcr_out / 1e3, "slenderness": sl_out, "method": m_out,
                                 "n": Pcr_out / F_comp},
                "rankine_n": P_rankine / F_comp,
            },
            "design": asdict(design),
            "material": asdict(material),
        },
    }
