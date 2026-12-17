//! Signal Behavior Test
//!
//! Validates that signal generators (SineWave, etc.) produce correct
//! amplitudes at t=0 and throughout the simulation.
//!
//! Mathematical Specification:
//! - SineWave: A·sin(2πf·t + φ)
//! - At t=0 with φ=0: amplitude should be 0
//! - At t=T/4: amplitude should be A (where T=1/f)
//! - At t=T/2: amplitude should be 0
//!
//! This test ensures sources don't inject spurious energy at t=0.
//!
//! Author: Ryan Clanton (@ryancinsight)
//! Date: 2025-01-20

use kwavers_boundary::cpml::CPMLConfig;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_signal::{Signal, SineWave};
use kwavers_solver::forward::pstd::config::BoundaryConfig;
use kwavers_solver::forward::pstd::config::{KSpaceMethod, PSTDConfig};
use kwavers_solver::forward::pstd::implementation::core::orchestrator::PSTDSolver;
use std::f64::consts::PI;

#[test]
fn test_sinewave_initial_amplitude() {
    // Create sine wave with zero phase
    let frequency = 1e6; // 1 MHz
    let amplitude = 1e5; // 100 kPa
    let phase = 0.0;

    let signal = SineWave::new(frequency, amplitude, phase);

    eprintln!("\n=== SineWave Initial Amplitude Test ===");
    eprintln!("Frequency: {} Hz", frequency);
    eprintln!("Amplitude: {} Pa", amplitude);
    eprintln!("Phase: {} rad", phase);

    // Test at t=0
    let amp_t0 = signal.amplitude(0.0);
    eprintln!("\nAt t=0:");
    eprintln!("  amplitude(0) = {:.6e}", amp_t0);
    eprintln!("  Expected: ~0 (sin(0) = 0)");

    // Should be exactly zero for zero phase sine wave
    assert!(
        amp_t0.abs() < 1e-10,
        "SineWave with zero phase should have zero amplitude at t=0, got {:.3e}",
        amp_t0
    );

    eprintln!("  ✓ Amplitude at t=0 is zero");

    // Test at t=T/4 (quarter period - peak)
    let period = 1.0 / frequency;
    let t_quarter = period / 4.0;
    let amp_t_quarter = signal.amplitude(t_quarter);

    eprintln!("\nAt t=T/4 ({:.3e} s):", t_quarter);
    eprintln!("  amplitude(T/4) = {:.6e}", amp_t_quarter);
    eprintln!("  Expected: {:.6e} (sin(π/2) = 1)", amplitude);

    assert!(
        (amp_t_quarter - amplitude).abs() < 1e-6,
        "Amplitude at T/4 should be A, got {:.3e} (expected {:.3e})",
        amp_t_quarter,
        amplitude
    );

    eprintln!("  ✓ Amplitude at T/4 is A");

    // Test at t=T/2 (half period - zero crossing)
    let t_half = period / 2.0;
    let amp_t_half = signal.amplitude(t_half);

    eprintln!("\nAt t=T/2 ({:.3e} s):", t_half);
    eprintln!("  amplitude(T/2) = {:.6e}", amp_t_half);
    eprintln!("  Expected: ~0 (sin(π) = 0)");

    assert!(
        amp_t_half.abs() < 1e-6,
        "Amplitude at T/2 should be zero, got {:.3e}",
        amp_t_half
    );

    eprintln!("  ✓ Amplitude at T/2 is zero");

    eprintln!("\n✓ SineWave initial amplitude test PASSED");
}

#[test]
fn test_sinewave_with_phase_offset() {
    // Test sine wave with π/2 phase offset (becomes cosine)
    let frequency = 1e6;
    let amplitude = 1e5;
    let phase = PI / 2.0; // cos(ωt) = sin(ωt + π/2)

    let signal = SineWave::new(frequency, amplitude, phase);

    eprintln!("\n=== SineWave with Phase Offset Test ===");
    eprintln!("Phase: {} rad (π/2)", phase);

    // At t=0, cos(0) = 1
    let amp_t0 = signal.amplitude(0.0);
    eprintln!("\nAt t=0:");
    eprintln!("  amplitude(0) = {:.6e}", amp_t0);
    eprintln!("  Expected: {:.6e} (cos(0) = 1)", amplitude);

    assert!(
        (amp_t0 - amplitude).abs() < 1e-6,
        "Cosine (phase=π/2) should have amplitude A at t=0, got {:.3e}",
        amp_t0
    );

    eprintln!("  ✓ Cosine starts at maximum");

    // At t=T/4, cos(π/2) = 0
    let period = 1.0 / frequency;
    let t_quarter = period / 4.0;
    let amp_t_quarter = signal.amplitude(t_quarter);

    eprintln!("\nAt t=T/4:");
    eprintln!("  amplitude(T/4) = {:.6e}", amp_t_quarter);
    eprintln!("  Expected: ~0 (cos(π/2) = 0)");

    assert!(
        amp_t_quarter.abs() < 1e-6,
        "Cosine at T/4 should be zero, got {:.3e}",
        amp_t_quarter
    );

    eprintln!("  ✓ Cosine has zero crossing at T/4");

    eprintln!("\n✓ Phase offset test PASSED");
}

#[test]
fn test_sinewave_negative_time() {
    // Verify signal handles negative times correctly (should extend smoothly)
    let signal = SineWave::new(1e6, 1e5, 0.0);

    eprintln!("\n=== SineWave Negative Time Test ===");

    // Test at small negative time
    let t_neg = -1e-7; // -0.1 µs
    let amp_neg = signal.amplitude(t_neg);

    eprintln!("At t={:.3e} s:", t_neg);
    eprintln!("  amplitude = {:.6e}", amp_neg);

    // sin(-x) = -sin(x), so should be negative small value
    assert!(
        amp_neg < 0.0,
        "Amplitude at negative time should be negative (sin is odd function)"
    );

    // Check symmetry: amplitude(-t) ≈ -amplitude(t)
    let t_pos = 1e-7;
    let amp_pos = signal.amplitude(t_pos);

    let symmetry_error = (amp_neg + amp_pos).abs();
    eprintln!("\nSymmetry check:");
    eprintln!("  amplitude(-t) = {:.6e}", amp_neg);
    eprintln!("  amplitude(+t) = {:.6e}", amp_pos);
    eprintln!("  amplitude(-t) + amplitude(+t) = {:.6e}", symmetry_error);

    assert!(
        symmetry_error < 1e-6,
        "Sine wave should be antisymmetric: sin(-t) = -sin(t)"
    );

    eprintln!("  ✓ Antisymmetry verified");

    eprintln!("\n✓ Negative time test PASSED");
}

#[test]
fn test_sinewave_amplitude_range() {
    // Verify amplitude never exceeds specified maximum
    let frequency = 1e6;
    let max_amplitude = 1e5;
    let signal = SineWave::new(frequency, max_amplitude, 0.0);

    eprintln!("\n=== SineWave Amplitude Range Test ===");
    eprintln!("Maximum amplitude: {:.3e} Pa", max_amplitude);

    let period = 1.0 / frequency;
    let num_samples = 100;
    let mut measured_max: f64 = 0.0;
    let mut measured_min: f64 = 0.0;

    for i in 0..num_samples {
        let t = (i as f64 / num_samples as f64) * period;
        let amp = signal.amplitude(t);
        measured_max = measured_max.max(amp);
        measured_min = measured_min.min(amp);
    }

    eprintln!("\nMeasured over one period:");
    eprintln!("  Max amplitude: {:.6e}", measured_max);
    eprintln!("  Min amplitude: {:.6e}", measured_min);
    eprintln!("  Peak-to-peak: {:.6e}", measured_max - measured_min);

    assert!(
        (measured_max - max_amplitude).abs() < 1e-6,
        "Maximum should be A = {:.3e}, got {:.3e}",
        max_amplitude,
        measured_max
    );

    assert!(
        (measured_min + max_amplitude).abs() < 1e-6,
        "Minimum should be -A = {:.3e}, got {:.3e}",
        -max_amplitude,
        measured_min
    );

    eprintln!("  ✓ Amplitude range correct");

    eprintln!("\n✓ Amplitude range test PASSED");
}

#[test]
fn test_sinewave_frequency() {
    // Verify frequency by counting zero crossings
    let frequency = 1e6; // 1 MHz
    let signal = SineWave::new(frequency, 1e5, 0.0);

    eprintln!("\n=== SineWave Frequency Test ===");
    eprintln!("Expected frequency: {:.3e} Hz", frequency);

    let period = 1.0 / frequency;
    let total_time = 10.0 * period; // 10 periods
    let dt = period / 100.0; // 100 samples per period
    let num_samples = (total_time / dt) as usize;

    let mut zero_crossings = 0;
    let mut last_sign = 0;
    let mut first_crossing_time: Option<f64> = None;
    let mut last_crossing_time: Option<f64> = None;

    for i in 0..=num_samples {
        let t = i as f64 * dt;
        let amp = signal.amplitude(t);
        let sign = if amp > 0.0 {
            1
        } else if amp < 0.0 {
            -1
        } else {
            0
        };

        if sign != 0 && last_sign != 0 && sign != last_sign {
            zero_crossings += 1;
            if first_crossing_time.is_none() {
                first_crossing_time = Some(t);
            }
            last_crossing_time = Some(t);
        }
        if sign != 0 {
            last_sign = sign;
        }
    }

    let first_t = first_crossing_time.expect("Should have at least one crossing");
    let last_t = last_crossing_time.expect("Should have multiple crossings");
    let measured_duration = last_t - first_t;
    let measured_periods = (zero_crossings - 1) as f64 / 2.0;
    let measured_frequency = measured_periods / measured_duration;

    eprintln!("\nMeasured over {:.1} periods:", total_time / period);
    eprintln!("  Zero crossings: {}", zero_crossings);
    eprintln!("  Measured periods: {:.1}", measured_periods);
    eprintln!("  Measured frequency: {:.6e} Hz", measured_frequency);
    eprintln!(
        "  Relative error: {:.2}%",
        (measured_frequency - frequency).abs() / frequency * 100.0
    );

    let freq_error = (measured_frequency - frequency).abs() / frequency;
    assert!(
        freq_error < 0.01,
        "Frequency error too large: {:.2}%",
        freq_error * 100.0
    );

    eprintln!("  ✓ Frequency correct");

    eprintln!("\n✓ Frequency test PASSED");
}

/// Theorem (CPML Absorption Effectiveness Diagnostic):
///
/// A Gaussian pressure pulse in a CPML-bounded domain should lose energy faster
/// than in a periodic (no-boundary) domain.  After `nt` steps the energy ratio
/// E_cpml / E_none measures how much the PML has absorbed.
///
/// Expected results:
/// - `E_cpml / E_none < 1.0` always (CPML absorbs ≥ no-boundary).
/// - If CPML is fully broken (σ = 0 everywhere), ratio ≈ 1.0.
/// - For a 20-cell PML with pml_alpha = 2.0, ratio should be << 0.1
///   once the pulse has had time to reach and be absorbed by the boundary.
///
/// This test does NOT fail on the exact ratio; it prints the absorption
/// fraction so the value can be compared against k-Wave to diagnose the
/// "3x amplitude too high" parity gap (project memory 2026-03-26).
#[test]
fn test_cpml_absorption_effectiveness() -> kwavers_core::error::KwaversResult<()> {
    eprintln!("\n=== CPML Absorption Effectiveness Diagnostic ===");

    // 1-D like grid: 128 cells along x, 1 cell in y and z.
    let nx = 128;
    let ny = 1;
    let nz = 1;
    let dx = 0.5e-3; // 0.5 mm
    let c0 = 1500.0;
    let rho0 = 1000.0;
    let pml_layers = 20;

    let grid = Grid::new(nx, ny, nz, dx, dx, dx)?;
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);

    // dt from CFL (0.3 factor, 1-D grid so no sqrt(3))
    let dt = 0.3 * dx / c0; // ≈ 1e-7 s

    // One-way travel time across interior (128 - 2*pml = 88 cells × dx = 44 mm)
    let interior_cells = nx - 2 * pml_layers;
    let one_way_steps = ((interior_cells as f64 * dx) / (c0 * dt)).ceil() as usize;
    eprintln!(
        "Grid: {}×{}×{}, dx={:.2e} m, dt={:.2e} s",
        nx, ny, nz, dx, dt
    );
    eprintln!(
        "Interior: {} cells = {:.1} mm, one-way travel ≈ {} steps",
        interior_cells,
        interior_cells as f64 * dx * 1e3,
        one_way_steps
    );

    // Run for slightly more than one round-trip so the pulse has reached the boundary
    let nt = (one_way_steps * 2 + 50).min(600);

    // Helper: compute total acoustic energy ∝ Σ p²
    let total_energy =
        |p: &leto::Array3<f64>| -> f64 { p.iter().map(|&v| v * v).sum::<f64>() * dx * dx * dx };

    // --- Run 1: No boundary (periodic PSTD) ---
    let config_none = PSTDConfig {
        dt,
        nt,
        kspace_method: KSpaceMethod::KSpaceFirstOrder,
        boundary: BoundaryConfig::None,
        ..Default::default()
    };
    let mut solver_none = PSTDSolver::new(config_none, grid.clone(), &medium, Default::default())?;

    // Inject Gaussian initial pressure pulse at centre of interior
    let cx = nx / 2;
    let sigma_cells = 5usize; // pulse width in cells
    {
        let s2 = (sigma_cells as f64 * dx).powi(2);
        let amplitude = 1e5_f64; // 100 kPa
        for i in 0..nx {
            let dist = (i as f64 - cx as f64) * dx;
            let val = amplitude * (-(dist * dist) / (2.0 * s2)).exp();
            // Use the public `rhox/rhoy/rhoz` fields to set initial density
            // so that p = c² * (ρx + ρy + ρz) = amplitude at the peak.
            // Each split component = val / (3 * c²) so sum = val / c².
            let rho_per_component = val / (3.0 * c0 * c0);
            solver_none.rhox[[i, 0, 0]] = rho_per_component;
            solver_none.rhoy[[i, 0, 0]] = rho_per_component;
            solver_none.rhoz[[i, 0, 0]] = rho_per_component;
        }
        // fields.p is updated from density on the first step_forward()
    }
    // Initial energy: p_initial = c² × (ρx+ρy+ρz) = amplitude, so E ∝ Σ val²
    let e0_none = {
        let s2 = (sigma_cells as f64 * dx).powi(2);
        let amplitude = 1e5_f64;
        (0..nx)
            .map(|i| {
                let dist = (i as f64 - cx as f64) * dx;
                let val = amplitude * (-(dist * dist) / (2.0 * s2)).exp();
                val * val
            })
            .sum::<f64>()
            * dx
    };

    for _ in 0..nt {
        solver_none.step_forward()?;
    }
    let e_none = total_energy(&solver_none.fields.p);

    // --- Run 2: CPML boundary ---
    let cpml_config = CPMLConfig::with_thickness(pml_layers);
    let config_cpml = PSTDConfig {
        dt,
        nt,
        kspace_method: KSpaceMethod::KSpaceFirstOrder,
        boundary: BoundaryConfig::CPML(cpml_config),
        ..Default::default()
    };
    let mut solver_cpml = PSTDSolver::new(config_cpml, grid.clone(), &medium, Default::default())?;

    // Same initial conditions
    {
        let s2 = (sigma_cells as f64 * dx).powi(2);
        let amplitude = 1e5_f64;
        for i in 0..nx {
            let dist = (i as f64 - cx as f64) * dx;
            let val = amplitude * (-(dist * dist) / (2.0 * s2)).exp();
            let rho_per_component = val / (3.0 * c0 * c0);
            solver_cpml.rhox[[i, 0, 0]] = rho_per_component;
            solver_cpml.rhoy[[i, 0, 0]] = rho_per_component;
            solver_cpml.rhoz[[i, 0, 0]] = rho_per_component;
        }
        // fields.p is updated from density on the first step_forward()
    }
    let e0_cpml = e0_none; // same initial conditions

    for _ in 0..nt {
        solver_cpml.step_forward()?;
    }
    let e_cpml = total_energy(&solver_cpml.fields.p);

    // Normalise by initial energy (both should start with the same energy)
    let retained_none = e_none / e0_none.max(1e-30);
    let retained_cpml = e_cpml / e0_cpml.max(1e-30);
    let absorption_ratio = retained_cpml / retained_none.max(1e-30);

    eprintln!("\nAfter {} steps:", nt);
    eprintln!(
        "  No-boundary retained energy: {:.4} ({:.2e} → {:.2e})",
        retained_none, e0_none, e_none
    );
    eprintln!(
        "  CPML retained energy:         {:.4} ({:.2e} → {:.2e})",
        retained_cpml, e0_cpml, e_cpml
    );
    eprintln!(
        "  Absorption ratio (CPML/none): {:.4}  (< 1 = absorbing, ≈ 1 = broken CPML)",
        absorption_ratio
    );

    // CPML must absorb more than no-boundary
    assert!(
        retained_cpml < retained_none,
        "CPML should absorb more energy than no-boundary (periodic). \
         CPML retained {:.4} vs no-boundary {:.4}. \
         Check sigma profiles and PML application in update_velocity / update_density.",
        retained_cpml,
        retained_none
    );

    // CPML should absorb at least 50 % of initial energy after one round-trip
    assert!(
        retained_cpml < 0.5,
        "CPML retained {:.1}% of energy after {} steps — expected < 50%. \
         Likely cause: PML sigma is too small or not being applied.",
        retained_cpml * 100.0,
        nt
    );

    eprintln!("\n✓ CPML absorption effectiveness test PASSED");
    eprintln!(
        "  DIAGNOSIS: CPML absorbs {:.1}% of energy relative to no-boundary",
        (1.0 - absorption_ratio) * 100.0
    );

    Ok(())
}
