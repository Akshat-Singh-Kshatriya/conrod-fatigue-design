"""Checks that the models obey known physics and hand calculations."""
import math

import numpy as np
import pytest

from engine.specs import EngineSpec
from engine.cycle import run_cycle
from engine.kinematics import piston_kinematics, cylinder_volume, cylinder_forces, engine_torque
from conrod.beam_fe import (solve_pinned_beam_triangular, exact_deflection,
                            exact_moment, exact_max_moment)
from conrod.fatigue import safety_factors

SPEC = EngineSpec()


@pytest.fixture(scope="module")
def fired():
    return run_cycle(SPEC)


# ---------------- engine ----------------
def test_piston_stroke_and_volumes():
    x, _, _, _ = piston_kinematics(np.array([0.0, 180.0]), SPEC.crank_radius, SPEC.conrod_length)
    assert x[0] == pytest.approx(0, abs=1e-12)
    assert x[1] == pytest.approx(SPEC.stroke, rel=1e-12)
    V, _ = cylinder_volume(SPEC, np.array([0.0, 180.0]))
    assert V[1] / V[0] == pytest.approx(SPEC.compression_ratio, rel=1e-9)


def test_kinematic_derivatives_match_finite_differences():
    th = np.linspace(-170, 170, 41)
    r, l = SPEC.crank_radius, SPEC.conrod_length
    h = 1e-4
    x_p, dx_p, _, _ = piston_kinematics(th + h, r, l)
    x_m, dx_m, _, _ = piston_kinematics(th - h, r, l)
    _, dx, d2x, _ = piston_kinematics(th, r, l)
    dth = math.radians(h)
    assert np.allclose(dx, (x_p - x_m) / (2 * dth), rtol=1e-6, atol=1e-9)
    assert np.allclose(d2x, (dx_p - dx_m) / (2 * dth), rtol=1e-6, atol=1e-9)


def test_motored_pressure_close_to_polytropic():
    m = run_cycle(SPEC, fired=False)
    V, _ = cylinder_volume(SPEC, np.array([SPEC.ivc, 0.0]))
    p_poly = SPEC.p_intake * (V[0] / V[1]) ** 1.36
    assert m.metrics["p_max_bar"] * 1e5 == pytest.approx(p_poly, rel=0.06)
    assert m.metrics["imep_gross_bar"] < 0          # motoring absorbs work


def test_fired_cycle_is_plausible(fired):
    m = fired.metrics
    assert 150 < m["p_max_bar"] < 220
    assert 0 < m["theta_p_max_deg"] < 15
    assert 180 < m["bsfc_g_per_kWh"] < 220
    assert 0.40 < m["indicated_eff_gross"] < 0.52


def test_mean_torque_equals_imep(fired):
    f = cylinder_forces(SPEC, fired.theta, fired.p, SPEC.rated_speed_rpm)
    mean_torque = np.trapezoid(f["torque"], np.radians(fired.theta)) / (4 * math.pi)
    expected = fired.metrics["imep_net_bar"] * 1e5 * SPEC.swept_volume / (4 * math.pi)
    assert mean_torque == pytest.approx(expected, rel=2e-3)
    # reciprocating inertia does no net work over a cycle
    inertia_mean = np.trapezoid(f["torque_inertia"], np.radians(fired.theta)) / (4 * math.pi)
    assert abs(inertia_mean) < 1e-3 * abs(mean_torque)


def test_engine_torque_is_six_times_single(fired):
    f = cylinder_forces(SPEC, fired.theta, fired.p, SPEC.rated_speed_rpm)
    total = engine_torque(SPEC, fired.theta, f["torque"])
    assert total[:-1].mean() == pytest.approx(6 * f["torque"][:-1].mean(), rel=1e-3)


# ---------------- connecting rod ----------------
@pytest.mark.parametrize("n_el", [2, 5, 16])
def test_beam_fe_nodal_values_exact(n_el):
    L, EI, w0 = 0.26, 9e4, 1e4
    r = solve_pinned_beam_triangular(L, EI, w0, n_el)
    assert np.allclose(r["v"], exact_deflection(r["x"], L, EI, w0), rtol=1e-8, atol=1e-14)
    assert np.allclose(r["M_nodes"], exact_moment(r["x"], L, w0), rtol=1e-8, atol=1e-8)


def test_beam_fe_curvature_moment_converges():
    L, EI, w0 = 0.26, 9e4, 1e4
    errs = []
    for n in (8, 16, 32):
        r = solve_pinned_beam_triangular(L, EI, w0, n)
        errs.append(np.max(np.abs(r["M_mid"] - exact_moment(r["x_mid"], L, w0))))
    assert errs[1] < errs[0] / 3.5 and errs[2] < errs[1] / 3.5     # second-order convergence
    assert errs[2] / exact_max_moment(L, w0) < 1e-3


def test_fatigue_criteria_ordering():
    n = safety_factors(sig_a=150, sig_m=200, Se=250, Su=1000, Sy=750)
    assert n["soderberg"] < n["goodman"] < n["gerber"]
    assert safety_factors(150, -200, 250, 1000, 750)["goodman"] == pytest.approx(250 / 150)
