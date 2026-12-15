"""Engine specification shared by both projects.

A generic 15 L inline-6 turbocharged diesel on genset duty (1500 rpm, 50 Hz).
The numbers are typical of this engine class, not taken from any one product.
All units are SI unless a name says otherwise.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class EngineSpec:
    name: str = "Generic 15 L inline-6 turbocharged diesel (genset duty)"

    # --- geometry ---
    bore: float = 0.137               # m
    stroke: float = 0.165             # m
    conrod_length: float = 0.261      # m, centre to centre
    compression_ratio: float = 16.5
    n_cyl: int = 6
    firing_order: tuple = (1, 5, 3, 6, 2, 4)
    rated_speed_rpm: float = 1500.0   # 50 Hz generator

    # --- masses ---
    m_piston_assy: float = 4.2        # piston + pin + rings, kg
    m_conrod: float = 4.8             # kg
    conrod_small_end_fraction: float = 1 / 3   # share of rod mass treated as reciprocating

    # --- gas exchange (absolute pressures) ---
    p_intake: float = 2.6e5           # boost pressure after charge-air cooler, Pa
    T_intake: float = 325.0           # K
    residual_heating: float = 20.0    # K rise from hot walls + residual gas at IVC
    p_exhaust: float = 2.2e5          # turbine back pressure, Pa
    p_crankcase: float = 1.0e5        # Pa

    # --- valve events, crank deg, firing TDC = 0 ---
    ivc: float = -145.0               # inlet valve closes (35 deg ABDC)
    evo: float = 130.0                # exhaust valve opens (50 deg BBDC)

    # --- fuel and combustion (double Wiebe) ---
    phi: float = 0.62                 # fuel/air equivalence ratio at full load
    afr_stoich: float = 14.5
    lhv: float = 42.5e6               # J/kg, diesel
    comb_eff: float = 0.98
    soc: float = -8.0                 # start of combustion, deg ATDC
    premix_fraction: float = 0.12
    premix_duration: float = 10.0     # deg
    diffusion_duration: float = 55.0  # deg
    wiebe_a: float = 6.9
    wiebe_m_premix: float = 2.0
    wiebe_m_diff: float = 1.0
    T_wall: float = 450.0             # mean combustion-chamber wall temperature, K

    # --- derived quantities ---
    @property
    def crank_radius(self) -> float:
        return self.stroke / 2

    @property
    def piston_area(self) -> float:
        return math.pi * self.bore ** 2 / 4

    @property
    def swept_volume(self) -> float:
        """Swept volume of one cylinder, m^3."""
        return self.piston_area * self.stroke

    @property
    def clearance_volume(self) -> float:
        return self.swept_volume / (self.compression_ratio - 1)

    @property
    def displacement(self) -> float:
        """Total engine displacement, m^3."""
        return self.swept_volume * self.n_cyl

    @property
    def m_reciprocating(self) -> float:
        return self.m_piston_assy + self.conrod_small_end_fraction * self.m_conrod

    @property
    def m_rotating_rod(self) -> float:
        return (1 - self.conrod_small_end_fraction) * self.m_conrod

    @property
    def firing_angles(self) -> dict:
        """Crank angle (deg) at which each cylinder fires, cylinder 1 at 0 deg."""
        interval = 720.0 / self.n_cyl
        return {cyl: i * interval for i, cyl in enumerate(self.firing_order)}

    def mean_piston_speed(self, rpm: float) -> float:
        return 2 * self.stroke * rpm / 60
