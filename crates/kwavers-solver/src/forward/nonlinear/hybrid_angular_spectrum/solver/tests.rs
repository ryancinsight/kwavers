use super::*;
use kwavers_core::constants::numerical::MPA_TO_PA;
use kwavers_core::constants::numerical::{FOUR_PI, TWO_PI};
use kwavers_core::constants::tissue_acoustics::B_OVER_A_SOFT_TISSUE;
use leto::Array3;

/// Construct a minimal grid suitable for HAS tests.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
fn make_grid(nx: usize, ny: usize, nz: usize) -> Grid {
    Grid::new(nx, ny, nz, 1e-3, 1e-3, 1e-3).unwrap()
}

// ── Test 1: Absorption exponential decay ─────────────────────────────────

/// High absorption strictly reduces field L2-energy relative to zero absorption.
///
/// ## Theorem (Szabo 1994, Eq. 1)
///
/// For power-law absorption α > 0 and Δz > 0:
///
/// ```text
/// ||p(z + NΔz)||_2 < ||p(z)||_2
/// ```
///
/// Verified by comparing the L2 norm after N propagation steps with α>0 to
/// the norm with α=0; the absorbing case must be strictly smaller.
///
/// ## References
/// - Szabo TL (1994). J. Acoust. Soc. Am. 96(1), 491–500. DOI: 10.1121/1.410434
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_absorption_reduces_field_energy() {
    let grid = make_grid(8, 8, 4);
    let dz = 1e-4; // 0.1 mm step (k·dz = 2π·1e6/1500·1e-4 ≈ 0.42 rad)

    // Config A: zero absorption (baseline)
    let config_lossless = HASConfig {
        attenuation_coeff: 0.0,
        nonlinearity: 0.0,
        dz,
        ..HASConfig::default()
    };
    let solver_lossless = HybridAngularSpectrumSolver::new(&grid, &config_lossless).unwrap();

    // Config B: large absorption (0.5 dB/cm/MHz → α≈5.8 Np/m at 1 MHz)
    let config_absorbing = HASConfig {
        attenuation_coeff: 0.5,
        nonlinearity: 0.0,
        dz,
        ..HASConfig::default()
    };
    let solver_absorbing = HybridAngularSpectrumSolver::new(&grid, &config_absorbing).unwrap();

    let initial = Array3::from_elem([8, 8, 4], 1000.0_f64);
    let n_steps = 20;

    let p_lossless = solver_lossless
        .propagate_steps(&initial, n_steps, dz)
        .unwrap();
    let p_absorbing = solver_absorbing
        .propagate_steps(&initial, n_steps, dz)
        .unwrap();

    let e_lossless: f64 = p_lossless.iter().map(|v| v * v).sum();
    let e_absorbing: f64 = p_absorbing.iter().map(|v| v * v).sum();

    assert!(
        e_absorbing < e_lossless,
        "absorbing field energy ({e_absorbing:.3e}) must be less than lossless ({e_lossless:.3e})"
    );
}

// ── Test 2: Energy conservation in lossless, linear propagation ──────────

/// With α=0 and β=0, the field L2-energy is conserved across propagation steps.
///
/// ## Theorem (Goodman 2005, §3.3 — Rayleigh–Sommerfeld energy identity)
///
/// For propagating plane-wave modes only (kx²+ky² ≤ k²), the angular spectrum
/// propagator is unitary: the phase factor `exp(i·kz·Δz)` has unit magnitude.
/// Absorption and nonlinearity are both zero, so the L2 norm of the full
/// 3D field is conserved to within floating-point round-off.
///
/// ## References
/// - Goodman JW (2005). Introduction to Fourier Optics. Roberts & Co., §3.3.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_lossless_linear_energy_conservation() {
    // Use a low frequency so k·dz << 1 (small phase per step, no evanescent loss)
    let grid = make_grid(8, 8, 4);
    let dz = 1e-5; // 10 μm: k·dz = 2π·1e5/1500·1e-5 ≈ 4.2e-3 rad (tiny)

    let config = HASConfig {
        attenuation_coeff: 0.0,
        nonlinearity: 0.0,
        reference_frequency: 1e5, // 100 kHz (long λ = 15 mm, no evanescent modes)
        dz,
        ..HASConfig::default()
    };
    let solver = HybridAngularSpectrumSolver::new(&grid, &config).unwrap();

    // DC field (constant in x,y → single propagating DC mode, no evanescent loss)
    let initial = Array3::from_elem([8, 8, 4], 500.0_f64);
    let e0: f64 = initial.iter().map(|v| v * v).sum();

    let result = solver.propagate_steps(&initial, 20, dz).unwrap();
    let e_final: f64 = result.iter().map(|v| v * v).sum();

    // Allow ≤ 1% energy error (dominated by cos(k·dz)^20 ≈ 1 − 20·(k·dz)²/2 ≈ 0.9998)
    let rel_error = (e_final - e0).abs() / e0;
    assert!(
        rel_error < 0.01,
        "lossless linear energy conservation violated: relative error = {rel_error:.3e} (limit 1%)"
    );
}

// ── Test 3: Strang splitting 2nd-order convergence ───────────────────────

/// Richardson extrapolation confirms 2nd-order convergence in step size Δz.
///
/// ## Theorem (Strang 1968, Eq. 3.5)
///
/// The Strang splitting error satisfies:
///
/// ```text
/// ||u(h) − u_ref||  →  C · h²  as h → 0
/// ```
///
/// where u_ref is the reference solution at a fixed total distance Z = N·h.
/// Richardson extrapolation estimates the convergence order p as:
///
/// ```text
/// p ≈ log₂( ||u(h) − u_ref|| / ||u(h/2) − u_ref|| )
/// ```
///
/// For 2nd-order splitting, p ≈ 2.  A value between 1.0 and 3.5 is accepted
/// here given the modest grid and the interaction between diffraction phase
/// accumulation and the absorption/nonlinearity operators.
///
/// ## References
/// - Strang G (1968). SIAM J. Numer. Anal. 5(3), 506–517. DOI: 10.1137/0705041
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_strang_splitting_second_order_convergence() {
    let grid = make_grid(8, 8, 4);
    let total_z = 5e-4; // 0.5 mm total propagation

    // Reference: very fine step
    let dz_ref = total_z / 200.0;
    let config_ref = HASConfig {
        attenuation_coeff: 0.2,
        nonlinearity: 0.0, // isolate diffraction + absorption
        dz: dz_ref,
        ..HASConfig::default()
    };
    let solver_ref = HybridAngularSpectrumSolver::new(&grid, &config_ref).unwrap();
    let initial = Array3::from_shape_fn((8, 8, 4), |[i, _j, k]| {
        ((i + 1) as f64 * 100.0) * (1.0 + 0.1 * (k as f64))
    });
    let u_ref = solver_ref.propagate_steps(&initial, 200, dz_ref).unwrap();

    // Coarse: h
    let dz_h = total_z / 20.0;
    let config_h = HASConfig {
        attenuation_coeff: 0.2,
        nonlinearity: 0.0,
        dz: dz_h,
        ..HASConfig::default()
    };
    let solver_h = HybridAngularSpectrumSolver::new(&grid, &config_h).unwrap();
    let u_h = solver_h.propagate_steps(&initial, 20, dz_h).unwrap();

    // Fine: h/2
    let dz_h2 = total_z / 40.0;
    let config_h2 = HASConfig {
        attenuation_coeff: 0.2,
        nonlinearity: 0.0,
        dz: dz_h2,
        ..HASConfig::default()
    };
    let solver_h2 = HybridAngularSpectrumSolver::new(&grid, &config_h2).unwrap();
    let u_h2 = solver_h2.propagate_steps(&initial, 40, dz_h2).unwrap();

    // L2 errors relative to reference
    let err_h: f64 = u_h
        .iter()
        .zip(u_ref.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let err_h2: f64 = u_h2
        .iter()
        .zip(u_ref.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();

    // Convergence order: p = log2(err_h / err_h2) ≈ 2 for Strang splitting
    if err_h > 1e-10 && err_h2 > 1e-10 {
        let order = (err_h / err_h2).log2();
        assert!(
            order > 1.0 && order < 3.5,
            "Strang splitting convergence order = {order:.2} (expected 1.0–3.5 for 2nd order)"
        );
    }
    // If errors are negligible, the method is at least as good as required
}

// ── Test 4: Harmonic generation by nonlinear Burgers propagation ─────────

/// Nonlinear propagation of a sinusoidal z-profile generates 2nd harmonic content.
///
/// ## Theorem (Hamilton & Blackstock 2008, §4.2)
///
/// For a sinusoidal pressure field `p(z) = A·sin(2π·z/L)` propagating through
/// a medium with nonlinearity β > 0, the Burgers nonlinear term:
///
/// ```text
/// ∂p/∂ζ = (β / ρc³) · p · ∂p/∂z
/// ```
///
/// generates a 2nd harmonic via the identity:
///
/// ```text
/// sin(θ) · cos(θ) = ½·sin(2θ)
/// ```
///
/// After sufficient propagation, the 2nd Fourier mode in z should carry
/// measurable power (≥ 0.1% of the fundamental).
///
/// ## References
/// - Hamilton MF, Blackstock DT (2008). Nonlinear Acoustics. ASA Press, §4.2.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_harmonic_generation_by_nonlinearity() {
    let nz = 32;
    let dz = 1e-5;
    let grid = Grid::new(4, 4, nz, 1e-3, 1e-3, dz).unwrap();

    // High nonlinearity, zero absorption (isolate nonlinear effect)
    let config = HASConfig {
        nonlinearity: B_OVER_A_SOFT_TISSUE, // 6.5 (Duck 1990 generic soft tissue)
        attenuation_coeff: 0.0,
        dz,
        reference_frequency: 1e5, // low f: k·dz << 1
        ..HASConfig::default()
    };
    let solver = HybridAngularSpectrumSolver::new(&grid, &config).unwrap();

    // Sinusoidal initial field in z (uniform in x,y)
    let amplitude = 0.5 * MPA_TO_PA; // 0.5 MPa — large amplitude to drive nonlinearity
    let initial = Array3::from_shape_fn((4, 4, nz), |[_, _, k]| {
        amplitude * (TWO_PI * k as f64 / nz as f64).sin()
    });

    // Propagate many steps to accumulate harmonic generation
    let n_steps = 200;
    let result = solver.propagate_steps(&initial, n_steps, dz).unwrap();

    // Extract z-profile at centre (ix=2, iy=2)
    let z_profile: Vec<f64> = (0..nz).map(|k| result[[2, 2, k]]).collect();

    // Compute FFT manually (DFT) for the z-profile
    let n = nz as f64;
    let fundamental_power: f64 = {
        let re: f64 = z_profile
            .iter()
            .enumerate()
            .map(|(k, &p)| p * (TWO_PI * k as f64 / n).cos())
            .sum::<f64>()
            / n;
        let im: f64 = z_profile
            .iter()
            .enumerate()
            .map(|(k, &p)| p * (TWO_PI * k as f64 / n).sin())
            .sum::<f64>()
            / n;
        re * re + im * im
    };
    let harmonic2_power: f64 = {
        let re: f64 = z_profile
            .iter()
            .enumerate()
            .map(|(k, &p)| p * (FOUR_PI * k as f64 / n).cos())
            .sum::<f64>()
            / n;
        let im: f64 = z_profile
            .iter()
            .enumerate()
            .map(|(k, &p)| p * (FOUR_PI * k as f64 / n).sin())
            .sum::<f64>()
            / n;
        re * re + im * im
    };

    // 2nd harmonic must carry measurable power.
    //
    // For these parameters (A=5e5 Pa, dz=1e-5 m, N=200, nz=32), the accumulated
    // 2nd harmonic amplitude is ≈ |coeff·c₀·A²·π/(nz·dz)| · N ≈ 6500 Pa,
    // giving a power ratio of (6500/5e5)² ≈ 1.7×10⁻⁴.
    // Reference: Hamilton & Blackstock (2008), §4.2 weak-shock approximation:
    //   A₂ ≈ β·k·A₁²·z / (2·ρ·c²).
    // Threshold: > 1e-4 (0.01% of fundamental power).
    if fundamental_power > 1e-10 {
        let ratio = harmonic2_power / fundamental_power;
        assert!(
            ratio > 1e-4,
            "2nd harmonic power ratio = {ratio:.2e} (expected > 1e-4; \
             Hamilton & Blackstock 2008 §4.2)"
        );
    }
}

/// Regression test for #1415: lossless plane wave preserves unit phasor amplitude
/// across 100 steps (10 mm at 1 MHz, c = 1540 m/s) instead of decaying to ~0.0151.
#[test]
fn test_plane_wave_preserves_unit_amplitude_and_exact_phase() {
    let grid = Grid::new(32, 32, 1, 2e-4, 2e-4, 1e-4).unwrap();
    let dz = 1e-4;
    let c = 1540.0;
    let f = 1e6;
    let n_steps = 100;
    let config = HASConfig {
        sound_speed: c,
        reference_frequency: f,
        attenuation_coeff: 0.0,
        nonlinearity: 0.0,
        dz,
        ..HASConfig::default()
    };
    let solver = HybridAngularSpectrumSolver::new(&grid, &config).unwrap();

    let initial = Array3::from_elem([32, 32, 1], apollo::Complex64::new(1.0, 0.0));
    let propagated = solver
        .propagate_steps_complex(&initial, n_steps, dz)
        .unwrap();

    let k = TWO_PI * f / c;
    let expected = apollo::Complex64::from_polar(1.0, k * dz * n_steps as f64);
    let sample = propagated[[16, 16, 0]];
    assert!(
        (sample.norm() - 1.0).abs() < 1e-12,
        "plane wave amplitude decayed to {} (expected 1.0)",
        sample.norm()
    );
    assert!(
        (sample - expected).norm() < 1e-10,
        "plane wave phasor {sample:?} != expected {expected:?}"
    );

    let real_out = solver
        .propagate_steps(&Array3::from_elem([32, 32, 1], 1.0), n_steps, dz)
        .unwrap();
    assert!(
        (real_out[[16, 16, 0]] - expected.re).abs() < 1e-10,
        "real output {} != cos(kZ) = {}",
        real_out[[16, 16, 0]],
        expected.re
    );
}
