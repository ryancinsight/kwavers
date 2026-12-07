"""
Chapter 15 figure generation — Safety and Dosimetry
====================================================

Produces publication-quality figures for docs/book/safety_and_dosimetry.md.
Figures derive from FDA/IEC safety indices (MI, TI) and CEM43 thermal dose.

Output directory: docs/book/figures/ch15/

Figures produced
----------------
fig01  Mechanical index MI = p_neg / sqrt(f) vs frequency and pressure
fig02  Surface TIS and below-surface TIB in scanning and non-scanning modes
fig03  CEM43 thermal dose accumulation vs temperature
fig04  Arrhenius damage integral vs exposure time at 3 temperatures
fig05  FDA safety parameter space: ISPTA, ISPPA, MI limits

References
----------
FDA (2019) Guidance for Ultrasonic Diagnostic Systems
WFUMB (2019) Safety Statements for Diagnostic Ultrasound
IEC 62359:2010+A1:2017 Ultrasonics — Field characterization
Sapareto & Dewey (1984) Int. J. Radiat. Oncol. 10:787
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import pykwavers as kw

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, "docs", "book", "figures", "ch15")
os.makedirs(OUT_DIR, exist_ok=True)


def savefig(name: str) -> None:
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=150, bbox_inches="tight")
    print(f"  saved: docs/book/figures/ch15/{name}.{{pdf,png}}")


plt.rcParams.update({
    "font.family": "serif", "font.size": 11,
    "axes.titlesize": 12, "axes.labelsize": 11,
    "legend.fontsize": 9, "lines.linewidth": 1.6,
})


# ── Figure 01: Mechanical index ───────────────────────────────────────────────
def fig01_mechanical_index() -> None:
    """
    MI = p_neg [MPa] / sqrt(f [MHz])
    Computed via kw.mechanical_index(p_neg_pa, f_hz) (Rust kernel).
    FDA limit: MI ≤ 1.9 (general imaging).
    Safe threshold for stable cavitation: MI < 0.3.
    """

    f_MHz = np.logspace(-1, 1, 300)  # 0.1–10 MHz
    p_neg_MPa = np.array([0.1, 0.3, 1.0, 1.9, 3.0])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(p_neg_MPa)))
    for p, col in zip(p_neg_MPa, colors):
        MI = np.array([kw.mechanical_index(p * 1e6, f * 1e6) for f in f_MHz])
        ax.semilogx(f_MHz, MI, color=col, label=f"$p_- = {p:.1f}$ MPa")

    ax.axhline(1.9, color="r", linestyle="--", linewidth=1.5, label="FDA limit MI = 1.9")
    ax.axhline(0.3, color="orange", linestyle=":", linewidth=1.5, label="Cavitation threshold MI = 0.3")
    ax.fill_between(f_MHz, 0, 0.3, alpha=0.1, color="green", label="Safe zone")
    ax.fill_between(f_MHz, 1.9, 4.0, alpha=0.1, color="red")
    ax.set_xlabel("Frequency $f$ (MHz)")
    ax.set_ylabel(r"Mechanical Index $\mathrm{MI} = p_-/\sqrt{f}$")
    ax.set_title(r"Mechanical Index: $\mathrm{MI} = p_-\,[\mathrm{MPa}]\,/\sqrt{f\,[\mathrm{MHz}]}$")
    ax.legend(fontsize=8)
    ax.set_xlim(0.1, 10)
    ax.set_ylim(0, 4)
    fig.tight_layout()
    savefig("fig01_mechanical_index")
    plt.close(fig)


# ── Figure 02: Thermal index ──────────────────────────────────────────────────
def fig02_thermal_index() -> None:
    """Compare the IEC surface and below-surface thermal index calculations.

    The scanning TIB curves coincide with the at-surface TIS curves for the
    same bounded-square output power and working frequency. The non-scanning
    example selects the sample with the largest derated power–intensity
    product at or beyond the break-point before calculating the index there.
    """

    bounded_power_mw = np.linspace(0.0, 300.0, 301)
    fig, (ax_surface, ax_depth) = plt.subplots(1, 2, figsize=(10, 4))
    for f_mhz in (2.0, 3.5):
        tis = [kw.thermal_index_soft_tissue(power, f_mhz) for power in bounded_power_mw]
        tib = [kw.thermal_index_bone_scanning(power, f_mhz) for power in bounded_power_mw]
        (line,) = ax_surface.plot(bounded_power_mw, tis, label=f"{f_mhz:g} MHz")
        ax_surface.plot(bounded_power_mw[::24], tib[::24], "o",
                        color=line.get_color(), fillstyle="none", markersize=4)

    ax_surface.set(
        xlabel="Bounded-square output power (mW)",
        ylabel="Thermal index",
        title="At-surface TIS (lines) and scanning TIB (points)",
    )
    ax_surface.legend()

    aperture_diameter_cm = 1.0
    samples = [(1.5, 4.0, 1600.0), (2.0, 2.0, 2500.0), (3.0, 44.0, 100.0)]
    candidate_tib = [
        kw.thermal_index_bone_non_scanning([sample], aperture_diameter_cm)[0]
        for sample in samples
    ]
    selected_tib, selected_depth = kw.thermal_index_bone_non_scanning(
        samples, aperture_diameter_cm
    )
    ax_depth.plot([sample[0] for sample in samples], candidate_tib, "o--",
                  color="0.45", label="Index at each candidate depth")
    ax_depth.plot(selected_depth, selected_tib, "o", color="#d55e00",
                  label="Selected by maximum derated power × intensity")
    ax_depth.axvline(1.5 * aperture_diameter_cm, color="0.65", linestyle=":",
                     label="Break-point")
    ax_depth.set(xlabel="Beam-axis depth (cm)", ylabel="Below-surface TIB",
                 xticks=[sample[0] for sample in samples],
                 title="Non-scanning TIB for an example field")
    ax_depth.legend(fontsize=7)

    fig.tight_layout()
    savefig("fig02_thermal_index")
    plt.close(fig)


# ── Figure 03: CEM43 thermal dose ────────────────────────────────────────────
def fig03_cem43() -> None:
    """
    CEM43 = Σ R(T)^{43−T} · Δt / 60  [min]  (Sapareto & Dewey 1984).
    R = 0.5 for T ≥ 43 °C, R = 0.25 for T < 43 °C.
    Computed via kw.cem43_at_temperatures (Rust kernel, returns [min]/step).
    Running accumulation for constant step-function heating.
    """
    t_s = np.linspace(0, 300, 3000)  # 5 min exposure
    dt = float(t_s[1] - t_s[0])      # 0.1 s per step
    T_vals = [(41.0, "#1f77b4", "41°C"), (43.0, "#ff7f0e", "43°C"),
              (45.0, "#2ca02c", "45°C"), (50.0, "#d62728", "50°C")]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for T, col, lbl in T_vals:
        # Running CEM43 accumulation via kw.cem43_cumulative (Sapareto & Dewey 1984).
        # Passes full constant-T time series to Rust; returns running [min] array.
        T_series = np.full(len(t_s), T)
        CEM43 = np.asarray(kw.cem43_cumulative(T_series, dt))  # [min]
        ax.semilogy(t_s / 60, np.maximum(CEM43, 1e-12), color=col, label=lbl)

    ax.axhline(240, color="r", linestyle="--", linewidth=1.5, label="CEM43=240 min (necrosis threshold)")
    ax.axhline(1, color="orange", linestyle=":", linewidth=1, label="CEM43=1 min (reversible)")
    ax.set_xlabel("Exposure time (min)")
    ax.set_ylabel("CEM43 (min)")
    ax.set_title(r"CEM43 thermal dose: $\mathrm{CEM43} = \int R^{43-T}\,dt$")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 5)
    fig.tight_layout()
    savefig("fig03_cem43")
    plt.close(fig)


# ── Figure 04: Arrhenius damage integral ─────────────────────────────────────
def fig04_arrhenius_damage() -> None:
    """
    Ω(t) = A ∫₀ᵗ exp(-E_a / (R_g T)) dτ  (constant T → linear in t).
    Ω = 1: threshold for irreversible thermal damage (Henriques & Moritz 1947).
    A = 3.1×10⁹⁸ s⁻¹, E_a = 6.28×10⁵ J/mol.
    Computed via kw.arrhenius_damage_integral(T_arr, dt_s, a_per_s, ea_j_mol).
    Per-step Ω = arrhenius_damage_integral([T], dt, A, Ea); running sum for const T.
    """
    A_coeff = 3.1e98    # s⁻¹
    Ea = 6.28e5         # J/mol

    t_max_s = 100.0
    t = np.linspace(0, t_max_s, 10000)
    dt = float(t[1] - t[0])

    T_celsius = [55.0, 60.0, 70.0]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for T_c, col in zip(T_celsius, colors):
        # Running Arrhenius Ω(t) via kw.arrhenius_cumulative (Henriques & Moritz 1947).
        # Passes full constant-T time series; Rust returns running sum array.
        T_series = np.full(len(t), T_c)
        Omega = np.asarray(kw.arrhenius_cumulative(T_series, dt, A_coeff, Ea))
        ax.semilogy(t, Omega, color=col, label=f"$T = {T_c:.0f}°C$")
        # Mark time when Ω first reaches 1 (damage threshold).
        idx_thresh = np.searchsorted(Omega, 1.0)
        if idx_thresh < len(t):
            ax.scatter(t[idx_thresh], 1.0, s=80, color=col, zorder=5)

    ax.axhline(1.0, color="r", linestyle="--", linewidth=1.5, label=r"$\Omega=1$ (damage threshold)")
    ax.set_xlabel("Exposure time $t$ (s)")
    ax.set_ylabel(r"Arrhenius damage integral $\Omega$")
    ax.set_title(r"Arrhenius thermal damage: $\Omega = A e^{-E_a/R_gT}\cdot t$")
    ax.legend()
    ax.set_xlim(0, t_max_s)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    savefig("fig04_arrhenius_damage")
    plt.close(fig)


# ── Figure 05: FDA safety parameter space ────────────────────────────────────
def fig05_fda_parameter_space() -> None:
    """
    FDA Output Display Standard (ODS) limits (kw.fda_ispta_limit_mw_cm2 / fda_isppa_limit_w_cm2):
    - ISPTA.3 ≤ 720 mW/cm²  (all modes except ophthalmology)
    - ISPPA.3 ≤ 190 W/cm²   (all modes except ophthalmology)
    - MI ≤ 1.9
    Plot ISPTA.3 vs ISPPA.3 with FDA limit boundaries.
    Representative operating points for common imaging modes.
    """

    ISPPA = np.logspace(0, 3, 300)   # W/cm²

    # FDA limits from kw constants
    ISPTA_limit = kw.fda_ispta_limit_mw_cm2()   # 720 mW/cm²
    ISPPA_limit = kw.fda_isppa_limit_w_cm2()    # 190 W/cm²

    fig, ax = plt.subplots(figsize=(8, 5))

    # FDA limits
    ax.axhline(ISPTA_limit, color="r", linestyle="--", linewidth=1.5,
               label=rf"$I_\mathrm{{SPTA.3}} = {ISPTA_limit:.0f}\,\mathrm{{mW/cm^2}}$")
    ax.axvline(ISPPA_limit, color="b", linestyle="--", linewidth=1.5,
               label=rf"$I_\mathrm{{SPPA.3}} = {ISPPA_limit:.0f}\,\mathrm{{W/cm^2}}$")

    # Shade allowed region using kw-derived limits
    ax.fill_between([1, ISPPA_limit], [0, 0], [ISPTA_limit, ISPTA_limit], alpha=0.1, color="green")
    ax.text(5, 100, "FDA\nallowed\nregion", fontsize=9, color="green")

    # Representative operating points
    modes = [
        ("B-mode imaging", 15, 50, "#1f77b4", "o"),
        ("Color Doppler", 80, 150, "#ff7f0e", "s"),
        ("Pulsed Doppler", 400, 100, "#2ca02c", "^"),
        ("HIFU therapy", 9000, 600, "#d62728", "D"),
        ("Lithotripsy", 15000, 300, "#9467bd", "v"),
    ]

    for name, isppa, ispta, col, mk in modes:
        ax.scatter(isppa, ispta, s=100, color=col, marker=mk, zorder=5, label=name)

    ax.set_xlabel(r"$I_\mathrm{SPPA.3}$ (W/cm²)")
    ax.set_ylabel(r"$I_\mathrm{SPTA.3}$ (mW/cm²)")
    ax.set_title("FDA ultrasound safety parameter space")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 1e4)
    ax.set_ylim(1, 1e4)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    savefig("fig05_fda_parameter_space")
    plt.close(fig)


if __name__ == "__main__":
    print("Generating Chapter 15 figures (Safety and Dosimetry)...")
    fig01_mechanical_index()
    fig02_thermal_index()
    fig03_cem43()
    fig04_arrhenius_damage()
    fig05_fda_parameter_space()
    print("Done. Output: docs/book/figures/ch15/")
