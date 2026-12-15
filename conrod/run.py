"""Project 1: diesel cycle simulation -> connecting-rod loads -> FEA -> fatigue and buckling.

Run from the repository root:  python -m conrod.run
Writes plots, results.json and results.md to outputs/project1/.
"""
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from engine.specs import EngineSpec
from engine.cycle import run_cycle
from engine.kinematics import cylinder_forces
from .beam_fe import solve_pinned_beam_triangular, exact_deflection, exact_moment, exact_max_moment
from .conrod import ConrodDesign, ISection, analyse_conrod
from .fatigue import STEEL_42CrMo4_QT

OUT = Path(__file__).resolve().parents[1] / "outputs"
TARGET_FATIGUE_N = 1.5
TARGET_BUCKLING_N = 3.0
OVERSPEED_FACTOR = 1.15

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)


def size_shank(spec, cycle):
    """Smallest shank thickness t (0.1 mm steps) meeting both safety-factor targets."""
    rows = []
    for t_mm in np.arange(8.0, 13.01, 0.1):
        d = ConrodDesign(section=ISection(t=t_mm / 1e3))
        s = analyse_conrod(spec, design=d, cycle=cycle)["summary"]
        n_f = s["fibres"][s["worst_fibre"]]["n"]["goodman"]
        n_b = min(s["buckling"]["in_plane"]["n"], s["buckling"]["out_of_plane"]["n"])
        rows.append((round(t_mm, 1), n_f, n_b))
    ok = [r for r in rows if r[1] >= TARGET_FATIGUE_N and r[2] >= TARGET_BUCKLING_N]
    return rows, ok[0][0]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    spec = EngineSpec()
    rated = spec.rated_speed_rpm
    cyc = run_cycle(spec, rated)
    motored = run_cycle(spec, rated, fired=False)
    th = cyc.theta

    # ---------- Fig 1: pressure and heat release ----------
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(th, cyc.p / 1e5, label="Fired (full load)", color="C3")
    ax.plot(th, motored.p / 1e5, "--", label="Motored", color="C0")
    ax.set_xlim(-90, 120)
    ax.set_xlabel("Crank angle (deg ATDC firing)")
    ax.set_ylabel("Cylinder pressure (bar)")
    ax2 = ax.twinx()
    ax2.plot(th, cyc.hrr, color="C2", alpha=0.8, label="Heat-release rate")
    ax2.set_ylabel("Heat-release rate (J/deg)")
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right")
    ax.set_title(f"Cylinder pressure at {rated:.0f} rpm, full load")
    save(fig, "fig1_pressure_heat_release.png")

    # ---------- Fig 2: log p - log V ----------
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.loglog(cyc.V * 1e3, cyc.p / 1e5, color="C3", label="Fired")
    ax.loglog(motored.V * 1e3, motored.p / 1e5, "--", color="C0", label="Motored")
    ax.set_xlabel("Cylinder volume (L)")
    ax.set_ylabel("Pressure (bar)")
    ax.set_title("Indicator diagram (log p - log V)")
    ax.legend()
    save(fig, "fig2_pv_diagram.png")

    # ---------- shank sizing ----------
    sizing_rows, t_final = size_shank(spec, cyc)
    design = ConrodDesign(section=ISection(t=t_final / 1e3))
    res = analyse_conrod(spec, design=design, cycle=cyc)
    s = res["summary"]
    f = res["forces"]

    # ---------- Fig 3: rod forces ----------
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(th, f["F_gas"] / 1e3, label="Gas force", color="C3")
    ax.plot(th, f["F_inertia"] / 1e3, label="Reciprocating inertia force", color="C0")
    ax.plot(th, f["F_rod"] / 1e3, label="Rod axial force (+ = compression)", color="k", lw=1.2)
    ax.set_xlim(-360, 360)
    ax.set_xticks(np.arange(-360, 361, 90))
    ax.set_xlabel("Crank angle (deg)")
    ax.set_ylabel("Force (kN)")
    ax.set_title("Connecting-rod loads over one 720 deg cycle")
    ax.legend()
    save(fig, "fig3_rod_forces.png")

    # ---------- Fig 4: shank stress ----------
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(th, res["sigma_axial"], label="Axial only", color="0.5")
    ax.plot(th, res["fibre_1"], label="Axial + whipping, fibre 1", color="C1")
    ax.plot(th, res["fibre_2"], label="Axial + whipping, fibre 2", color="C4")
    ax.set_xlim(-360, 360)
    ax.set_xticks(np.arange(-360, 361, 90))
    ax.set_xlabel("Crank angle (deg)")
    ax.set_ylabel("Nominal shank stress (MPa, tension +)")
    ax.set_title(f"Shank stress history, t = {t_final:.1f} mm")
    ax.legend()
    save(fig, "fig4_shank_stress.png")

    # ---------- Fig 5: Haigh diagram ----------
    mat = STEEL_42CrMo4_QT
    Se = s["Se_MPa"]
    wf = s["fibres"][s["worst_fibre"]]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    sm = np.linspace(0, mat.Su, 200)
    ax.plot(sm, Se * (1 - sm / mat.Su), label="Modified Goodman", color="C3")
    ax.plot(sm, Se * (1 - (sm / mat.Su) ** 2), label="Gerber", color="C1")
    ax.plot(sm[sm <= mat.Sy], Se * np.sqrt(np.clip(1 - (sm[sm <= mat.Sy] / mat.Sy) ** 2, 0, None)),
            label="ASME elliptic", color="C2")
    ax.plot([0, mat.Sy], [mat.Sy, 0], "k:", label="Langer (first-cycle yield)")
    smc = np.linspace(-mat.Sy, 0, 50)
    ax.plot(smc, np.minimum(Se, mat.Sy + smc), color="C3")
    ax.plot([-mat.Sy, 0], [0, mat.Sy], "k:")
    ax.plot(wf["sigma_m"], wf["sigma_a"], "o", color="C0", ms=8,
            label=f"Shank at {rated:.0f} rpm (n = {wf['n']['goodman']:.2f})")
    ax.plot([0, wf["sigma_m"]], [0, wf["sigma_a"]], "--", color="C0", lw=0.8)
    ax.set_xlim(-mat.Sy, mat.Su)
    ax.set_ylim(0, mat.Sy * 1.05)
    ax.set_xlabel("Mean stress (MPa)")
    ax.set_ylabel("Alternating stress (MPa)")
    ax.set_title("Haigh diagram (stresses include Kf)")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "fig5_haigh_diagram.png")

    # ---------- Fig 6: beam FE validation and mesh convergence ----------
    L = spec.conrod_length
    EI = mat.E * 1e6 * design.section.Ixx
    w0 = 1.0e4
    fe = solve_pinned_beam_triangular(L, EI, w0, 8)
    xx = np.linspace(0, L, 200)
    n_list = [2, 4, 8, 16, 32, 64, 128]
    err_mid, err_peak = [], []
    M_exact_peak = exact_max_moment(L, w0)
    for n in n_list:
        r = solve_pinned_beam_triangular(L, EI, w0, n)
        err_mid.append(100 * np.max(np.abs(r["M_mid"] - exact_moment(r["x_mid"], L, w0))) / M_exact_peak)
        err_peak.append(100 * abs(r["M_nodes"].max() - M_exact_peak) / M_exact_peak)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(xx * 1e3, exact_deflection(xx, L, EI, w0) * 1e6, color="k", label="Closed form")
    axs[0].plot(fe["x"] * 1e3, fe["v"] * 1e6, "o", color="C3", label="FE, 8 elements")
    axs[0].set_xlabel("Distance from small end (mm)")
    axs[0].set_ylabel("Deflection (micrometre)")
    axs[0].set_title("Whipping deflection, w0 = 10 kN/m")
    axs[0].legend()
    axs[1].loglog(n_list, err_mid, "o-", label="Moment from element curvature")
    axs[1].loglog(n_list, err_peak, "s-", label="Peak moment at nodes")
    axs[1].set_xlabel("Number of elements")
    axs[1].set_ylabel("Error vs closed form (%)")
    axs[1].set_title("Mesh convergence")
    axs[1].legend()
    save(fig, "fig6_fe_validation.png")

    # ---------- Fig 7: shank sizing ----------
    t_arr = np.array([r[0] for r in sizing_rows])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(t_arr, [r[1] for r in sizing_rows], label="Fatigue (Goodman)", color="C3")
    ax.plot(t_arr, [r[2] for r in sizing_rows], label="Buckling (Johnson)", color="C0")
    ax.axhline(TARGET_FATIGUE_N, color="C3", ls=":", lw=1)
    ax.axhline(TARGET_BUCKLING_N, color="C0", ls=":", lw=1)
    ax.axvline(t_final, color="k", ls="--", lw=1, label=f"Chosen t = {t_final:.1f} mm")
    ax.set_xlabel("I-section thickness t (mm)")
    ax.set_ylabel("Safety factor")
    ax.set_title("Shank sizing: smallest t meeting both targets")
    ax.legend()
    save(fig, "fig7_shank_sizing.png")

    # ---------- Fig 8: speed sweep ----------
    speeds = np.arange(800, 1801, 100)
    sweep = []
    for rpm in speeds:
        ss = analyse_conrod(spec, rpm, design=design)["summary"]
        wfs = ss["fibres"][ss["worst_fibre"]]
        sweep.append({"rpm": int(rpm), "F_comp_kN": ss["F_rod_comp_max_kN"], "F_tens_kN": ss["F_rod_tens_max_kN"],
                      "n_fatigue": wfs["n"]["goodman"],
                      "n_buckling": min(ss["buckling"]["in_plane"]["n"], ss["buckling"]["out_of_plane"]["n"])})
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(speeds, [w["F_comp_kN"] for w in sweep], "o-", label="Peak compression")
    axs[0].plot(speeds, [w["F_tens_kN"] for w in sweep], "s-", label="Peak tension")
    axs[0].set_xlabel("Engine speed (rpm)")
    axs[0].set_ylabel("Rod force (kN)")
    axs[0].set_title("Rod force vs speed (full load)")
    axs[0].legend()
    axs[1].plot(speeds, [w["n_fatigue"] for w in sweep], "o-", color="C3", label="Fatigue")
    axs[1].axhline(TARGET_FATIGUE_N, color="C3", ls=":", lw=1)
    axs[1].axvline(rated, color="k", ls="--", lw=1, label="Rated speed")
    axs[1].set_xlabel("Engine speed (rpm)")
    axs[1].set_ylabel("Fatigue safety factor")
    axs[1].set_title("Fatigue safety factor vs speed")
    axs[1].legend()
    save(fig, "fig8_speed_sweep.png")

    # ---------- overspeed, fuel cut: worst tension ----------
    os_rpm = rated * OVERSPEED_FACTOR
    os_cyc = run_cycle(spec, os_rpm, fired=False)
    os_f = cylinder_forces(spec, os_cyc.theta, os_cyc.p, os_rpm)
    F_tens_os = float(-os_f["F_rod"].min())
    sigma_tens_os = F_tens_os / design.section.area / 1e6 * s["Kf"]

    # ---------- write results ----------
    results = {
        "engine": {"name": spec.name, "displacement_L": spec.displacement * 1e3,
                   "bore_mm": spec.bore * 1e3, "stroke_mm": spec.stroke * 1e3,
                   "rated_rpm": rated},
        "cycle_rated": cyc.metrics,
        "cycle_motored": {k: motored.metrics[k] for k in ("p_max_bar", "imep_gross_bar")},
        "conrod_rated": s,
        "sizing": {"target_fatigue_n": TARGET_FATIGUE_N, "target_buckling_n": TARGET_BUCKLING_N,
                   "t_chosen_mm": t_final,
                   "table": [{"t_mm": r[0], "n_fatigue": r[1], "n_buckling": r[2]} for r in sizing_rows]},
        "speed_sweep": sweep,
        "overspeed_fuel_cut": {"rpm": os_rpm, "F_tension_kN": F_tens_os / 1e3,
                               "sigma_tension_with_Kf_MPa": sigma_tens_os,
                               "n_yield": STEEL_42CrMo4_QT.Sy / sigma_tens_os},
        "fe_convergence": {"elements": n_list, "err_moment_curvature_pct": err_mid,
                           "err_peak_nodal_pct": err_peak},
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float))
    write_markdown(results)
    print((OUT / "results.md").read_text(encoding="utf-8"))


def write_markdown(r):
    c, s = r["cycle_rated"], r["conrod_rated"]
    wf = s["fibres"][s["worst_fibre"]]
    b = s["buckling"]
    os_ = r["overspeed_fuel_cut"]
    lines = [
        "# Project 1 results (generated by `python -m conrod.run`)",
        "",
        f"Engine: {r['engine']['name']}, {r['engine']['displacement_L']:.1f} L, "
        f"bore x stroke {r['engine']['bore_mm']:.0f} x {r['engine']['stroke_mm']:.0f} mm, "
        f"{r['engine']['rated_rpm']:.0f} rpm.",
        "",
        "## Engine cycle at rated speed, full load",
        "",
        "| Quantity | Value |", "|---|---|",
        f"| Peak cylinder pressure | {c['p_max_bar']:.0f} bar at {c['theta_p_max_deg']:.1f} deg ATDC |",
        f"| Peak bulk gas temperature | {c['T_max_K']:.0f} K |",
        f"| IMEP (net) / FMEP / BMEP | {c['imep_net_bar']:.1f} / {c['fmep_bar']:.1f} / {c['bmep_bar']:.1f} bar |",
        f"| Brake power / torque | {c['brake_power_kW']:.0f} kW / {c['brake_torque_Nm']:.0f} N·m |",
        f"| Gross indicated efficiency | {100 * c['indicated_eff_gross']:.1f} % |",
        f"| Mechanical efficiency | {100 * c['mech_eff']:.1f} % |",
        f"| BSFC | {c['bsfc_g_per_kWh']:.0f} g/kWh |",
        f"| Heat lost to walls | {c['heat_to_walls_pct_fuel']:.1f} % of fuel energy |",
        f"| Motored peak pressure | {r['cycle_motored']['p_max_bar']:.0f} bar |",
        "",
        "## Connecting rod, chosen design",
        "",
        f"Shank: 4t x 5t I-section, t = {s['section_t_mm']:.1f} mm, area = {s['section_area_mm2']:.0f} mm². "
        f"Material: {s['material']['name']} (Su = {s['material']['Su']:.0f} MPa, Sy = {s['material']['Sy']:.0f} MPa).",
        "",
        "| Check | Result |", "|---|---|",
        f"| Peak rod compression | {s['F_rod_comp_max_kN']:.0f} kN at {s['theta_F_comp_max_deg']:.1f} deg |",
        f"| Peak rod tension (rated, fired) | {s['F_rod_tens_max_kN']:.1f} kN |",
        f"| Peak whipping moment (closed form / FE) | {s['M_whip_max_Nm']:.0f} / {s['M_whip_FE_Nm']:.0f} N·m |",
        f"| Corrected endurance limit Se | {s['Se_MPa']:.0f} MPa "
        f"(ka {s['marin']['ka']:.2f}, kc {s['marin']['kc']:.2f}, ke {s['marin']['ke']:.3f}) |",
        f"| Fatigue notch factor Kf | {s['Kf']:.2f} |",
        f"| Stress amplitude / mean (with Kf) | {wf['sigma_a']:.0f} / {wf['sigma_m']:.0f} MPa |",
        f"| **Fatigue safety factor** | **{wf['n']['goodman']:.2f}** (target {r['sizing']['target_fatigue_n']}) |",
        f"| First-cycle yield (Langer) | {wf['n']['yield_langer']:.2f} |",
        f"| **Buckling safety factor**, in plane / out of plane | **{b['in_plane']['n']:.2f} / {b['out_of_plane']['n']:.2f}** "
        f"({b['in_plane']['method']}); Rankine {b['rankine_n']:.2f} |",
        f"| Overspeed {os_['rpm']:.0f} rpm, fuel cut: rod tension | {os_['F_tension_kN']:.1f} kN, "
        f"yield safety factor {os_['n_yield']:.1f} |",
        "",
        "## FE solver validation",
        "",
        "Nodal deflections match the closed form to machine precision. Moment from element curvature:",
        "",
        "| Elements | Error (%) |", "|---|---|",
    ]
    for n, e in zip(r["fe_convergence"]["elements"], r["fe_convergence"]["err_moment_curvature_pct"]):
        lines.append(f"| {n} | {e:.3f} |")
    lines += ["", "## Speed sweep (full load)", "",
              "| rpm | Peak compression (kN) | Peak tension (kN) | Fatigue n | Buckling n |",
              "|---|---|---|---|---|"]
    for w in r["speed_sweep"]:
        lines.append(f"| {w['rpm']} | {w['F_comp_kN']:.0f} | {w['F_tens_kN']:.1f} | "
                     f"{w['n_fatigue']:.2f} | {w['n_buckling']:.2f} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
