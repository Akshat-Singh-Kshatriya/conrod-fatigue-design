"""Fatigue tools: Marin factors, endurance limit, mean-stress criteria.

Follows the stress-life method in Shigley's Mechanical Engineering Design.
Stresses in MPa.
"""
from dataclasses import dataclass
import math

SURFACE_FACTORS = {            # ka = a * Su^b, Su in MPa
    "ground": (1.58, -0.085),
    "machined": (4.51, -0.265),
    "hot-rolled": (57.7, -0.718),
    "as-forged": (272.0, -0.995),
}
RELIABILITY_FACTORS = {0.5: 1.0, 0.9: 0.897, 0.95: 0.868, 0.99: 0.814, 0.999: 0.753}
LOAD_FACTORS = {"bending": 1.0, "axial": 0.85, "torsion": 0.59}


@dataclass(frozen=True)
class Material:
    name: str
    Su: float          # ultimate tensile strength, MPa
    Sy: float          # yield strength, MPa
    E: float = 210e3   # MPa
    G: float = 80e3    # MPa


STEEL_42CrMo4_QT = Material("42CrMo4 (AISI 4140) quenched & tempered, forged", Su=1000.0, Sy=750.0)


def surface_factor(Su, finish):
    a, b = SURFACE_FACTORS[finish]
    return a * Su ** b


def size_factor(d_mm, loading):
    """kb for a round section of diameter d (Shigley). Axial loading has no size effect."""
    if loading == "axial" or d_mm is None:
        return 1.0
    if d_mm <= 51:
        return 1.24 * d_mm ** -0.107
    return 1.51 * d_mm ** -0.157


def endurance_limit(mat, finish="machined", loading="axial", d_mm=None, reliability=0.99, kd=1.0):
    """Corrected endurance limit Se and the Marin factors used."""
    Se_prime = 0.5 * mat.Su if mat.Su <= 1400 else 700.0
    ka = surface_factor(mat.Su, finish)
    kb = size_factor(d_mm, loading)
    kc = LOAD_FACTORS[loading]
    ke = RELIABILITY_FACTORS[reliability]
    Se = ka * kb * kc * kd * ke * Se_prime
    return Se, {"Se_prime": Se_prime, "ka": ka, "kb": kb, "kc": kc, "kd": kd, "ke": ke}


def fatigue_notch_factor(Kt, q):
    return 1 + q * (Kt - 1)


def safety_factors(sig_a, sig_m, Se, Su, Sy):
    """Fatigue and first-cycle yield safety factors for one stress cycle.

    A compressive mean stress does not shorten fatigue life, so for sig_m <= 0
    the fatigue factor is Se / sig_a (Shigley, Sec. 6-14).
    """
    out = {"yield_langer": Sy / (abs(sig_a) + abs(sig_m))}
    if sig_a <= 0:
        out.update({k: math.inf for k in ("goodman", "gerber", "asme_elliptic", "soderberg")})
        return out
    if sig_m <= 0:
        n = Se / sig_a
        out.update({"goodman": n, "gerber": n, "asme_elliptic": n, "soderberg": n})
        return out
    out["goodman"] = 1 / (sig_a / Se + sig_m / Su)
    out["soderberg"] = 1 / (sig_a / Se + sig_m / Sy)
    r = sig_m / sig_a
    out["gerber"] = 0.5 * (Su / sig_m) ** 2 * (sig_a / Se) * (-1 + math.sqrt(1 + (2 * sig_m * Se / (Su * sig_a)) ** 2))
    out["asme_elliptic"] = math.sqrt(1 / ((sig_a / Se) ** 2 + (sig_m / Sy) ** 2))
    return out
