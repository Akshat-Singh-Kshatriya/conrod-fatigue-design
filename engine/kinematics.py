"""Exact slider-crank kinematics and the forces/torque one cylinder puts on the crank.

Sign conventions
- theta: crank angle in degrees, 0 = firing TDC.
- x: piston displacement from TDC, positive towards the crank.
- Piston force F_piston > 0 pushes the piston towards the crank (rod in compression).
"""
import numpy as np


def piston_kinematics(theta_deg, r, l):
    """Return x, dx/dtheta, d2x/dtheta2 (per radian) and the rod angle phi (rad)."""
    th = np.radians(theta_deg)
    s, c = np.sin(th), np.cos(th)
    S = np.sqrt(l ** 2 - (r * s) ** 2)
    x = r * (1 - c) + l - S
    dx = r * s + r ** 2 * s * c / S
    d2x = r * c + r ** 2 * (c ** 2 - s ** 2) / S + r ** 4 * s ** 2 * c ** 2 / S ** 3
    phi = np.arcsin(r * s / l)
    return x, dx, d2x, phi


def cylinder_volume(spec, theta_deg):
    """Cylinder volume V and dV/dtheta (m^3 per degree)."""
    x, dx, _, _ = piston_kinematics(theta_deg, spec.crank_radius, spec.conrod_length)
    V = spec.clearance_volume + spec.piston_area * x
    dV = spec.piston_area * dx * np.pi / 180
    return V, dV


def cylinder_forces(spec, theta_deg, p, rpm):
    """Forces in one cylinder's running gear over the cycle.

    theta_deg, p: crank angle (deg) and cylinder pressure (Pa) arrays.
    Returns a dict of arrays (N, N*m).
    """
    r, l = spec.crank_radius, spec.conrod_length
    omega = rpm * 2 * np.pi / 60
    x, dx, d2x, phi = piston_kinematics(theta_deg, r, l)
    accel = omega ** 2 * d2x                       # piston acceleration, m/s^2

    F_gas = (p - spec.p_crankcase) * spec.piston_area
    F_inertia = -spec.m_reciprocating * accel      # d'Alembert force on the piston
    F_piston = F_gas + F_inertia
    F_rod = F_piston / np.cos(phi)                 # + = compression
    # Torque by virtual work: T = F_piston * dx/dtheta (exact, equal to F_t * r)
    torque = F_piston * dx
    torque_gas = F_gas * dx
    torque_inertia = F_inertia * dx
    F_tangential = torque / r
    F_radial = F_rod * np.cos(np.radians(theta_deg) + phi)

    return {
        "x": x, "accel": accel, "phi": phi,
        "F_gas": F_gas, "F_inertia": F_inertia, "F_piston": F_piston,
        "F_rod": F_rod, "F_tangential": F_tangential, "F_radial": F_radial,
        "torque": torque, "torque_gas": torque_gas, "torque_inertia": torque_inertia,
    }


def engine_torque(spec, theta_deg, single_cyl_torque):
    """Sum the single-cylinder torque over all cylinders using the firing order.

    theta_deg must be a uniform grid covering one 720 deg cycle.
    """
    period = 720.0
    total = np.zeros_like(single_cyl_torque)
    for angle in spec.firing_angles.values():
        shifted = ((theta_deg - angle + 360) % period) - 360
        total += np.interp(shifted, theta_deg, single_cyl_torque, period=period)
    return total
