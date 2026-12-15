# Diesel Connecting-Rod Fatigue Design

Sizing the connecting-rod shank of a heavy-duty diesel for fatigue and buckling, starting from a
simulation of the combustion cycle.

**Engine:** a generic 15 L inline-6 turbocharged diesel on genset duty: bore x stroke 137 x 165 mm,
1500 rpm (50 Hz), about 380 kW. The engine data is typical of this class, not taken from any one
manufacturer's product.

![Pressure and heat release](outputs/fig1_pressure_heat_release.png)

## Problem

On the firing stroke, gas pressure compresses the rod with about 250 kN. Near the exhaust TDC,
piston inertia pulls it in tension. Too thin a shank cracks in fatigue or buckles; too thick a
shank adds reciprocating mass. **Goal: the lightest shank with a fatigue safety factor of at least
1.5 and a buckling safety factor of at least 3.0 at full load.**

## Method

```
Engine cycle (0-D)  ->  cylinder pressure p(θ)
Slider-crank        ->  gas force, inertia force, rod force F(θ), rod angle φ(θ)
Shank stress        ->  axial F/A + whipping bending (transverse inertia, own FE solver)
Fatigue             ->  Marin-corrected Se, Kf, mean/alternating stress, Goodman / Gerber / ASME
Buckling            ->  Johnson (short column) / Euler in both planes, Rankine cross-check
Sizing              ->  sweep shank thickness t, pick the smallest t meeting both targets
```

1. **Cycle model** (`engine/cycle.py`). The first law is integrated with RK4 at 0.1 deg steps from
   IVC to EVO. Combustion uses a double Wiebe function (premixed + diffusion burn), wall heat loss
   uses Woschni's correlation, and γ varies with temperature. Gas exchange is simplified.
2. **Kinematics and loads** (`engine/kinematics.py`). Exact slider-crank equations give piston
   acceleration, rod angle and rod force `F_rod = (F_gas − m_rec·a) / cos φ`.
3. **Whipping** (`conrod/beam_fe.py`). The rod swings sideways, so its transverse inertia acts as a
   triangular load on a pin-pinned beam. It is solved with an Euler-Bernoulli beam finite-element
   solver (Hermite elements, consistent loads), checked against the closed-form solution, with a
   mesh-convergence study.
4. **Fatigue** (`conrod/fatigue.py`). Endurance limit `Se = ka·kb·kc·kd·ke·Se'` (machined surface,
   axial load, 99 % reliability). Fatigue notch factor `Kf = 1 + q(Kt − 1)` at the shank-to-eye
   fillet. A compressive mean stress is handled as in Shigley.
5. **Buckling** (`conrod/conrod.py`). In the plane of rotation the rod is pinned at both ends
   (Le = L). Out of plane, the eyes act close to fixed (Le = L/2). That is why the I-section is
   deeper than it is wide.

## Results (full load, 1500 rpm)

| | |
|---|---|
| Peak cylinder pressure | 182 bar at 8.6 deg ATDC |
| Brake power / torque / BSFC | 378 kW / 2409 N·m / 195 g/kWh |
| Peak rod compression / tension | 252 kN / 13.5 kN (18.5 kN at 115 % overspeed with fuel cut) |
| Chosen shank | 4t x 5t I-section, t = 10.7 mm, A = 1259 mm², 42CrMo4 quenched and tempered |
| Corrected endurance limit | 250 MPa (Kf = 1.54) |
| Fatigue safety factor | 1.50 at rated speed, 1.48 at 1800 rpm |
| Buckling safety factor | 3.69 (Johnson), 3.66 (Rankine) |
| Whipping moment, closed form vs FE | 164 vs 163 N·m |
| FE mesh convergence | moment error 12 % at 2 elements, 0.06 % at 32 |

Full tables: [outputs/results.md](outputs/results.md).

| Haigh diagram | Shank sizing |
|---|---|
| ![Haigh](outputs/fig5_haigh_diagram.png) | ![Sizing](outputs/fig7_shank_sizing.png) |

| Rod forces over the cycle | FE validation and mesh convergence |
|---|---|
| ![Forces](outputs/fig3_rod_forces.png) | ![FE](outputs/fig6_fe_validation.png) |

**Takeaways**
- Gas load governs. Peak compression is about 19 times peak tension, so the stress cycle has a
  large compressive mean, which does not shorten fatigue life. The alternating part sets the size.
- Whipping adds only about 10 MPa at 1500 rpm. It scales with speed squared, so it matters more in
  faster engines.
- Buckling is not critical (slenderness about 14, a short column). Fatigue sets the size.

## Verification

- Slider-crank derivatives match finite differences; stroke and compression ratio come out exactly.
- Motored pressure matches a polytropic hand calculation within 6 %.
- Mean crank torque equals IMEP x Vd / 4π to within 0.2 %; inertia torque does no net work.
- FE nodal deflections and moments match the closed form exactly; the moment between nodes
  converges at second order.

## Run it

```
pip install -r requirements.txt
python -m conrod.run      # rewrites outputs/ in a few seconds
python -m pytest          # 11 checks
```

## Limits and next steps

- Single-zone 0-D cycle with simplified gas exchange: realistic pressures, but no emissions or
  turbocharger matching.
- Stresses are nominal beam stresses times an assumed Kt. The real hot spots (small-end eye,
  big-end bolts) need a 3-D model. Next step: a CAD model of the rod with 3-D static, fatigue and
  modal FEA, using the loads computed here.
