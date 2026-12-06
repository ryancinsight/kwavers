//! Tests for the broadband residual-gas (bubble-cloud) absorption operator.
//!
//! These pin the correctness claims:
//! 1. the spectral shape `ĝ(f)` is the genuine resonant Commander–Prosperetti
//!    spectrum — it has an interior peak near the Minnaert resonance, which a
//!    power law `f^y` (strictly monotonic) cannot reproduce;
//! 2. the PSTD solver applies that exact spectrum per wavenumber to the
//!    **state variables** (split densities and velocities): a pure mode in a
//!    state field is attenuated by `dt·c₀·m·ĝ(c|k|)` per application, and two
//!    modes are attenuated in the ratio of the true CP spectrum, not
//!    `(f₁/f₂)^y`;
//! 3. through the production stepping path, a plane wave's amplitude decays
//!    as `exp(−α_cp(f)·L)` over a propagation path `L` — the loss accumulates
//!    in the state variables (issue #1258: a pressure-side loss cannot, since
//!    `update_pressure` rebuilds `p` from the densities every step).

use super::{
    apply_residual_gas_dispersion, apply_residual_gas_loss, cp_dispersion_stiffness,
    cp_spectral_shape, multiply_spectral_shape,
};
use crate::forward::pstd::config::{BoundaryConfig, PSTDConfig};
use crate::multiphysics::residual_gas_coupling::BubblyMediumProps;
use crate::pstd::PSTDSolver;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_math::fft::Complex64;
use kwavers_medium::HomogeneousMedium;
use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
use kwavers_source::GridSource;
use leto::Array3;
use std::f64::consts::PI;

/// Minnaert resonance frequency \[Hz\] of an air bubble of radius `r` in a liquid
/// at ambient pressure `p0`: f_M = (1/2πr)·√(3γp0/ρ).
fn minnaert_freq(r: f64, p0: f64, gamma: f64, rho: f64) -> f64 {
    (3.0 * gamma * p0 / rho).sqrt() / (2.0 * PI * r)
}

#[test]
fn spectral_shape_is_resonant_not_power_law() {
    let r = 2.0e-6;
    let props = BubblyMediumProps::air_water(r, 0.3e6);
    let c = SOUND_SPEED_WATER_SIM;
    let rho = DENSITY_WATER_NOMINAL;
    let f_res = minnaert_freq(r, props.p0, props.polytropic, rho);

    // Normalised at the drive frequency.
    let s_drive = cp_spectral_shape(props.frequency, props.frequency, c, rho, &props);
    assert!((s_drive - 1.0).abs() < 1e-12, "shape(drive) must equal 1");

    // DC carries no attenuation.
    assert_eq!(cp_spectral_shape(0.0, props.frequency, c, rho, &props), 0.0);

    // Interior peak near resonance: a strictly monotonic power law cannot do this.
    let s_low = cp_spectral_shape(f_res / 4.0, props.frequency, c, rho, &props);
    let s_res = cp_spectral_shape(f_res, props.frequency, c, rho, &props);
    let s_high = cp_spectral_shape(f_res * 4.0, props.frequency, c, rho, &props);
    assert!(
        s_res > s_low && s_res > s_high,
        "CP spectrum must peak near resonance (non-power-law): low={s_low:.4}, res={s_res:.4}, high={s_high:.4}"
    );

    // Quantify departure from a power law: no single exponent y fits both the
    // below- and above-resonance ratios. For a power law,
    // ln(s(f)/s(drive))/ln(f/drive) would be a constant y at every f.
    let y_below = (s_low / s_drive).ln() / (f_res / 4.0 / props.frequency).ln();
    let y_above = (s_high / s_drive).ln() / (f_res * 4.0 / props.frequency).ln();
    assert!(
        (y_below - y_above).abs() > 0.5,
        "effective exponent must vary strongly across resonance (genuinely non-power-law): \
         y_below={y_below:.3}, y_above={y_above:.3}"
    );
}

/// Fill `p[i,j,k] = cos(2π·m·i/nx)` — a single x-axis wavenumber mode.
fn fill_mode(p: &mut Array3<f64>, m: usize) {
    let [nx, ny, nz] = p.shape();
    for i in 0..nx {
        let v = (2.0 * PI * m as f64 * i as f64 / nx as f64).cos();
        for j in 0..ny {
            for k in 0..nz {
                p[[i, j, k]] = v;
            }
        }
    }
}

#[test]
fn solver_damps_state_variables_with_true_cp_spectrum() {
    let nx = 32usize;
    let dx = 1.0e-4;
    let grid = Grid::new(nx, 4, 4, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let dt = 1.0e-8;
    let config = PSTDConfig {
        absorption_mode: AbsorptionMode::Lossless,
        dt,
        ..PSTDConfig::default()
    };
    let mut solver = PSTDSolver::new(config, grid.clone(), &medium, GridSource::default()).unwrap();

    let c = SOUND_SPEED_WATER_SIM;
    let rho = DENSITY_WATER_NOMINAL;
    // Residual cloud: 2 µm bubbles, uniform β, drive below resonance.
    let r = 2.0e-6;
    let props = BubblyMediumProps::air_water(r, 0.3e6);
    let beta = 1.0e-3;
    let void = Array3::from_elem([nx, 4, 4], beta);
    assert!(
        solver
            .set_residual_gas_absorption(void.view(), c, rho, &props)
            .unwrap(),
        "operator installs when gas is present"
    );

    // Mode frequencies f_m = c·|k_m|/2π = c·m/(nx·dx).
    let freq_of = |m: usize| c * m as f64 / (nx as f64 * dx);
    let m1 = 2usize;
    let m2 = 6usize;

    // Apply the operator once to a pure mode carried by a STATE variable
    // (split density ρx, then velocity ux); measure the realised attenuation
    // factor κ_m = (v_before − v_after)/v_before at i=0 (cos = 1).
    let kappa_rho = |solver: &mut PSTDSolver, m: usize| -> f64 {
        solver.rhox.fill(0.0);
        fill_mode(&mut solver.rhox, m);
        let before = solver.rhox[[0, 0, 0]];
        solver.apply_residual_gas_absorption().unwrap();
        let after = solver.rhox[[0, 0, 0]];
        (before - after) / before
    };
    let kappa_vel = |solver: &mut PSTDSolver, m: usize| -> f64 {
        solver.fields.ux.fill(0.0);
        fill_mode(&mut solver.fields.ux, m);
        let before = solver.fields.ux[[0, 0, 0]];
        solver.apply_residual_gas_absorption().unwrap();
        let after = solver.fields.ux[[0, 0, 0]];
        (before - after) / before
    };
    let k1 = kappa_rho(&mut solver, m1);
    let k2 = kappa_rho(&mut solver, m2);
    let k1u = kappa_vel(&mut solver, m1);
    let k2u = kappa_vel(&mut solver, m2);

    // The magnitude m(x) is the CP attenuation at the drive frequency.
    let mag = kwavers_physics::acoustics::bubble_dynamics::commander_prosperetti_attenuation(
        props.frequency,
        beta,
        r,
        c,
        rho,
        props.mu_liquid,
        props.p0,
        props.polytropic,
    );

    // Both state families must see the analytic per-mode attenuation
    // dt·c·m·ĝ(f_m) (symmetric damping ⇒ full α in the wave amplitude).
    for &(m, k_meas) in &[(m1, k1), (m2, k2), (m1, k1u), (m2, k2u)] {
        let expected =
            dt * c * mag * cp_spectral_shape(freq_of(m), props.frequency, c, rho, &props);
        let rel = (k_meas - expected).abs() / expected.abs().max(1e-30);
        assert!(
            rel < 1e-6,
            "mode {m}: solver κ={k_meas:.6e} vs analytic dt·c·m·ĝ={expected:.6e} (rel {rel:.2e})"
        );
    }

    // The loss must NOT write the derived pressure field: with ρ_total
    // (div_u) zero, the dispersion term contributes nothing, so p — filled
    // with a mode here — survives an application untouched. (Pre-fix the loss
    // subtracted from p directly, and the state variables were untouched:
    // exactly backwards, since update_pressure rebuilds p from the densities
    // every step.)
    fill_mode(&mut solver.fields.p, m1);
    let p_before = solver.fields.p.clone();
    solver.apply_residual_gas_absorption().unwrap();
    assert!(
        solver
            .fields
            .p
            .iter()
            .zip(p_before.iter())
            .all(|(a, b)| (a - b).abs() < 1e-12),
        "the residual-gas loss must not modify the derived field p"
    );

    // Two-mode ratio follows the TRUE CP spectrum, not a power law (f1/f2)^y.
    let ratio_meas = k1 / k2;
    let ratio_cp = cp_spectral_shape(freq_of(m1), props.frequency, c, rho, &props)
        / cp_spectral_shape(freq_of(m2), props.frequency, c, rho, &props);
    assert!(
        (ratio_meas - ratio_cp).abs() / ratio_cp < 1e-6,
        "mode ratio must match CP spectrum: meas={ratio_meas:.5}, cp={ratio_cp:.5}"
    );
    // Power-law prediction with any fixed exponent y: (f1/f2)^y. f1<f2 so this is
    // < 1 for y>0; the CP ratio straddling resonance is materially different.
    let f_ratio = freq_of(m1) / freq_of(m2);
    let pow_law_y11 = f_ratio.powf(1.1);
    assert!(
        (ratio_cp - pow_law_y11).abs() / ratio_cp > 0.05,
        "CP ratio {ratio_cp:.5} must differ from power-law (f1/f2)^1.1={pow_law_y11:.5}"
    );
}

/// Project the pressure field onto mode `m` (complex coefficient magnitude
/// via cos/sin sums over the x axis of a `[nx, 1, 1]` field).
fn mode_coefficient_magnitude(p: &Array3<f64>, m: usize) -> f64 {
    let nx = p.shape()[0];
    let (mut a, mut b) = (0.0_f64, 0.0_f64);
    for i in 0..nx {
        let theta = 2.0 * PI * m as f64 * i as f64 / nx as f64;
        a += p[[i, 0, 0]] * theta.cos();
        b += p[[i, 0, 0]] * theta.sin();
    }
    (2.0 / nx as f64) * (a * a + b * b).sqrt()
}

/// Issue #1258 regression, through the production stepping path: a plane
/// wave launched in a uniform residual cloud loses amplitude as
/// `exp(−α_cp(f)·c₀·t)` (path `L = c₀·t` at the host sound speed), at two
/// frequencies with materially different `α_cp`. Pre-fix, the loss was
/// subtracted from the derived pressure field and rebuilt away every step,
/// so the measured decay was ≈ 0.05 % instead of the ≈ 50 % asserted here.
#[test]
fn plane_wave_decay_matches_exp_minus_alpha_cp() {
    let nx = 128usize;
    let dx = 1.0e-4;
    let c = SOUND_SPEED_WATER_SIM;
    let rho = DENSITY_WATER_NOMINAL;
    // CFL 0.3.
    let dt = 0.3 * dx / c;

    let r = 2.0e-6;
    let props = BubblyMediumProps::air_water(r, 0.3e6);
    // β = 1e-5 ⇒ dispersion scale s = β/β_ref = 0.1: large enough for a
    // measurable α, small enough that the operator's algebraic dispersion
    // application stays in its stable regime over the run (at s = 1 a
    // parasitic odd–even mode of the combined scheme grows secularly —
    // a pre-existing property of the dispersion half, present on main,
    // independent of where the loss is applied).
    let beta = 1.0e-5;

    // The operator's applied per-mode attenuation is its separable CP form
    // α(f) = m·ĝ(f): the magnitude m = α_cp(f_drive, β) times the spectral
    // shape ĝ normalised at the drive frequency (the module's documented
    // construction; ĝ is evaluated at the shape-reference void fraction, so
    // α(f) tracks α_cp(f, β) closely off resonance and is the exact applied
    // rate everywhere).
    let mag = kwavers_physics::acoustics::bubble_dynamics::commander_prosperetti_attenuation(
        props.frequency,
        beta,
        r,
        c,
        rho,
        props.mu_liquid,
        props.p0,
        props.polytropic,
    );
    let alpha_applied = |f: f64| mag * cp_spectral_shape(f, props.frequency, c, rho, &props);

    // Two modes with materially different CP attenuation (703 kHz on the
    // low-frequency tail, 1.52 MHz just below the ≈1.63 MHz resonance).
    for m in [6_usize, 13_usize] {
        let freq = c * m as f64 / (nx as f64 * dx);
        let alpha = alpha_applied(freq);
        assert!(
            alpha > 0.0,
            "CP attenuation must be positive at {freq:.3e} Hz"
        );
        // Run long enough for α·c·t ≈ 0.7 (amplitude ratio ≈ 0.5), so the
        // decay is far above numerical noise yet far from total extinction —
        // and always at least four wave periods, so the first/last
        // measurement windows below are disjoint.
        let steps_per_period = (1.0 / (freq * dt)).round() as usize;
        let n_steps = ((0.7 / (alpha * c * dt)).round() as usize)
            .max(4 * steps_per_period)
            .min(20_000);

        let grid = Grid::new(nx, 1, 1, dx, dx, dx).unwrap();
        let medium = HomogeneousMedium::new(rho, c, 0.0, 0.0, &grid);
        let config = PSTDConfig {
            absorption_mode: AbsorptionMode::Lossless,
            dt,
            nt: n_steps,
            boundary: BoundaryConfig::None,
            ..PSTDConfig::default()
        };
        let mut solver =
            PSTDSolver::new(config, grid.clone(), &medium, GridSource::default()).unwrap();
        let void = Array3::from_elem([nx, 1, 1], beta);
        assert!(solver
            .set_residual_gas_absorption(void.view(), c, rho, &props)
            .unwrap());

        // Right-going plane wave of unit pressure amplitude: ρ carried by
        // ρx, u_x = p/(ρ₀c₀) (host impedance).
        for i in 0..nx {
            let v = (2.0 * PI * m as f64 * i as f64 / nx as f64).cos();
            solver.fields.p[[i, 0, 0]] = v;
            solver.rhox[[i, 0, 0]] = v / (c * c);
            solver.fields.ux[[i, 0, 0]] = v / (rho * c);
        }

        // The instantaneous modal coefficient carries a ±10 % ripple (the
        // continuous initial condition is not an exact discrete eigenwave,
        // so a small counter-propagating companion beats against the main
        // wave, and the dispersive cloud adds its own split). The decay
        // observable is therefore the RMS of the coefficient over one wave
        // period, which averages the ripple out; the expected ratio is
        // evaluated between the two window centres, `n_steps + 1 - w` steps
        // apart.
        let mut history = Vec::with_capacity(n_steps + 1);
        history.push(mode_coefficient_magnitude(&solver.fields.p, m));
        for _ in 0..n_steps {
            solver.step_forward().unwrap();
            history.push(mode_coefficient_magnitude(&solver.fields.p, m));
        }
        let rms = |window: &[f64]| {
            (window.iter().map(|v| v * v).sum::<f64>() / window.len() as f64).sqrt()
        };
        let w = (steps_per_period + 1).min(history.len());
        let amp0 = rms(&history[..w]);
        let amp1 = rms(&history[history.len() - w..]);
        let measured = amp1 / amp0;
        let expected = (-alpha * c * (n_steps + 1 - w) as f64 * dt).exp();

        let rel = (measured - expected).abs() / expected;
        assert!(
            rel < 0.12,
            "mode {m} (f = {freq:.4e} Hz, α = {alpha:.3} Np/m): amplitude ratio after \
             {n_steps} steps is {measured:.4}, expected exp(−α·c·t) = {expected:.4} \
             (rel {rel:.2e}); a ratio ≈ 1 means the loss is not accumulating in the \
             state variables"
        );
        assert!(
            measured < 0.85,
            "mode {m}: decay must be material (ratio {measured:.4}); the pre-fix \
             pressure-side loss left ≈ 99.95 % of the amplitude in place"
        );
    }
}

#[test]
fn solver_applies_cp_dispersion_per_wavenumber() {
    let nx = 32usize;
    let dx = 1.0e-4;
    let grid = Grid::new(nx, 4, 4, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let config = PSTDConfig {
        absorption_mode: AbsorptionMode::Lossless,
        dt: 1.0e-8,
        ..PSTDConfig::default()
    };
    let mut solver = PSTDSolver::new(config, grid.clone(), &medium, GridSource::default()).unwrap();

    let c = SOUND_SPEED_WATER_SIM;
    let rho = DENSITY_WATER_NOMINAL;
    // 2 µm bubbles → Minnaert resonance ≈ 1.6 MHz, between mode 2 (0.94 MHz) and
    // mode 6 (2.81 MHz), so the dispersion stiffness changes sign between them.
    let r = 2.0e-6;
    let props = BubblyMediumProps::air_water(r, 0.3e6);
    let beta = 1.0e-3;
    let beta_ref = 1.0e-4; // SHAPE_REFERENCE_VOID_FRACTION
    let void = Array3::from_elem([nx, 4, 4], beta);
    assert!(solver
        .set_residual_gas_absorption(void.view(), c, rho, &props)
        .unwrap());

    let freq_of = |m: usize| c * m as f64 / (nx as f64 * dx);

    // Drive the dispersion EOS term by placing a pure mode in ρ_total (div_u) and
    // zeroing p; the loss term then contributes nothing (FFT of p=0 is 0), so the
    // whole pressure change is the dispersion correction.
    let disp = |solver: &mut PSTDSolver, m: usize| -> f64 {
        solver.fields.p.fill(0.0);
        fill_mode(&mut solver.div_u, m);
        solver.apply_residual_gas_absorption().unwrap();
        solver.fields.p[[0, 0, 0]]
    };
    let d2 = disp(&mut solver, 2);
    let d6 = disp(&mut solver, 6);

    // p = c₀²·(β/β_ref)·ĥ(f_m) at i=0 (ρ_total mode = 1 there).
    for &(m, d_meas) in &[(2usize, d2), (6usize, d6)] {
        let expected =
            c * c * (beta / beta_ref) * cp_dispersion_stiffness(freq_of(m), c, rho, &props);
        let rel = (d_meas - expected).abs() / expected.abs().max(1e-30);
        assert!(
            rel < 1e-6,
            "mode {m}: solver dispersion {d_meas:.6e} vs analytic c₀²·s·ĥ {expected:.6e} (rel {rel:.2e})"
        );
    }

    // Anomalous dispersion: below resonance the stiffness deviation is negative
    // (slowdown, the Wood regime), above resonance it is positive.
    assert!(
        d2 < 0.0,
        "below-resonance dispersion must slow the wave: {d2:.4e}"
    );
    assert!(
        d6 > 0.0,
        "above-resonance dispersion must be anomalous (>0): {d6:.4e}"
    );
}

#[test]
fn no_gas_is_noop_and_clear_works() {
    let grid = Grid::new(16, 4, 4, 1e-4, 1e-4, 1e-4).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let config = PSTDConfig {
        absorption_mode: AbsorptionMode::Lossless,
        dt: 1e-8,
        ..PSTDConfig::default()
    };
    let mut solver = PSTDSolver::new(config, grid.clone(), &medium, GridSource::default()).unwrap();

    // No operator installed → apply is a no-op.
    fill_mode(&mut solver.fields.p, 3);
    let before = solver.fields.p.clone();
    solver.apply_residual_gas_absorption().unwrap();
    assert!(
        solver
            .fields
            .p
            .iter()
            .zip(before.iter())
            .all(|(a, b)| (a - b).abs() < 1e-15),
        "no installed operator must leave p untouched"
    );

    // Zero void fraction → build returns None (nothing installed).
    let zero = Array3::zeros([16, 4, 4]);
    let props = BubblyMediumProps::air_water(2e-6, 0.3e6);
    assert!(!solver
        .set_residual_gas_absorption(
            zero.view(),
            SOUND_SPEED_WATER_SIM,
            DENSITY_WATER_NOMINAL,
            &props
        )
        .unwrap());

    // Install then clear.
    let void = Array3::from_elem([16, 4, 4], 1e-3);
    assert!(solver
        .set_residual_gas_absorption(
            void.view(),
            SOUND_SPEED_WATER_SIM,
            DENSITY_WATER_NOMINAL,
            &props
        )
        .unwrap());
    solver.clear_residual_gas_absorption();
    fill_mode(&mut solver.fields.p, 3);
    let before2 = solver.fields.p.clone();
    solver.apply_residual_gas_absorption().unwrap();
    assert!(
        solver
            .fields
            .p
            .iter()
            .zip(before2.iter())
            .all(|(a, b)| (a - b).abs() < 1e-15),
        "cleared operator must leave p untouched"
    );
}

/// One volume below the lane walker's parallel floor and one above it.
const KERNEL_SHAPES: [[usize; 3]; 2] = [[5, 3, 7], [37, 29, 31]];

fn kernel_field(shape: [usize; 3], seed: f64) -> Array3<f64> {
    let values = (0..shape.iter().product::<usize>())
        .map(|index| (index as f64).mul_add(0.754_8, seed).sin())
        .collect();
    Array3::from_shape_vec(shape, values).expect("values match the shape")
}

fn kernel_at(field: &Array3<f64>, index: usize) -> f64 {
    field.as_slice().expect("owned arrays are contiguous")[index]
}

// The lane kernels compute the expressions of the per-element loops they
// replaced, in the same order, so the results agree to the bit.

#[test]
fn spectral_shape_multiply_is_the_per_element_product_to_the_bit() {
    for shape in KERNEL_SHAPES {
        let factors = kernel_field(shape, 1.0);
        let initial = kernel_field(shape, 2.0).mapv(|v| Complex64::new(v, v * 0.25));
        let mut spectrum = initial.clone();
        multiply_spectral_shape(&mut spectrum, &factors);
        let same = spectrum
            .iter()
            .zip(initial.iter())
            .enumerate()
            .all(|(i, (a, b))| {
                let expected = *b * kernel_at(&factors, i);
                a.re.to_bits() == expected.re.to_bits() && a.im.to_bits() == expected.im.to_bits()
            });
        assert!(same, "spectral shape diverges at {shape:?}");
    }
}

#[test]
fn residual_gas_loss_is_the_per_element_formula_to_the_bit() {
    let dt = 2.0e-8;
    for shape in KERNEL_SHAPES {
        let [c0, magnitude, loss] = [3.0, 4.0, 5.0].map(|seed| kernel_field(shape, seed));
        let initial = kernel_field(shape, 6.0);
        let mut pressure = initial.clone();
        apply_residual_gas_loss(&mut pressure, &c0, &magnitude, &loss, dt);
        let same = (0..pressure.len()).all(|i| {
            let expected = kernel_at(&initial, i)
                - dt * kernel_at(&c0, i) * kernel_at(&magnitude, i) * kernel_at(&loss, i);
            kernel_at(&pressure, i).to_bits() == expected.to_bits()
        });
        assert!(same, "residual-gas loss diverges at {shape:?}");
    }
}

#[test]
fn residual_gas_dispersion_is_the_per_element_formula_to_the_bit() {
    for shape in KERNEL_SHAPES {
        let [c0, scale, dispersion] = [7.0, 8.0, 9.0].map(|seed| kernel_field(shape, seed));
        let initial = kernel_field(shape, 10.0);
        let mut pressure = initial.clone();
        apply_residual_gas_dispersion(&mut pressure, &c0, &scale, &dispersion);
        let same = (0..pressure.len()).all(|i| {
            let c = kernel_at(&c0, i);
            let expected =
                kernel_at(&initial, i) + c * c * kernel_at(&scale, i) * kernel_at(&dispersion, i);
            kernel_at(&pressure, i).to_bits() == expected.to_bits()
        });
        assert!(same, "residual-gas dispersion diverges at {shape:?}");
    }
}
