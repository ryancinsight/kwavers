//! Validation of the field-consuming Gor'kov evaluation against
//! closed forms.
//!
//! - (a) 1D standing wave: force curve vs the analytic
//!   `F = 4πΦ·k·a³·E_ac·sin(2kx)` (Bruus 2012), equilibrium
//!   positions, and the sign flip with the contrast factor.
//! - (b) Trap stiffness at the node vs the analytic second
//!   derivative `K = 8πΦ·k²·a³·E_ac`, plus an exactness check of
//!   the stiffness tensor machinery on a rotated quadratic
//!   potential (central differences are exact for quadratics).
//! - (c) The steered-vortex audit's saved focal plane (case B,
//!   Dec 2026): the force on a positive-contrast Rayleigh particle
//!   points toward the located vortex core, and the located
//!   equilibrium sits at the core.

use super::*;
use crate::analytical::sonogenetics::gorkov_potential;
use aequitas::systems::si::quantities::{Dimensionless, Length, MassDensity, Velocity};
use std::f64::consts::PI;

const RHO: f64 = 1000.0;
const C: f64 = 1500.0;
const F0: f64 = 1.0e6;

fn water() -> GorkovMedium {
    GorkovMedium::new(MassDensity::from_base(RHO), Velocity::from_base(C)).unwrap()
}

/// Polystyrene-like particle in water: ρ̃ = 1.05, κ̃ = 0.90,
/// Φ = f₁/3 + f₂/2 ≈ +0.0495 (positive contrast).
fn positive_particle() -> GorkovParticle {
    GorkovParticle::new(
        Length::from_base(5e-6),
        Dimensionless::from_base(1.05),
        Dimensionless::from_base(0.90),
    )
    .unwrap()
}

/// Bubble-like particle: ρ̃ = 0.5, κ̃ = 2.0, Φ ≈ −0.583 (negative
/// contrast).
fn negative_particle() -> GorkovParticle {
    GorkovParticle::new(
        Length::from_base(5e-6),
        Dimensionless::from_base(0.5),
        Dimensionless::from_base(2.0),
    )
    .unwrap()
}

#[test]
fn potential_matches_scalar_helper_pointwise() {
    // Deterministic pseudo-random mean-square fields; the field
    // evaluation must reproduce the scalar gorkov_potential at every
    // voxel exactly (it calls the same kernel).
    let shape = [9, 7, 5];
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 10_000) as f64 / 10_000.0
    };
    let mut p_sq = Array3::<f64>::zeros(shape);
    let mut v_sq = Array3::<f64>::zeros(shape);
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                p_sq[[i, j, k]] = next() * 1.0e10;
                v_sq[[i, j, k]] = next() * 1.0e-2;
            }
        }
    }
    let field =
        GorkovField::from_mean_square_fields(positive_particle(), water(), &p_sq, &v_sq, [1e-4; 3])
            .unwrap();
    let p = positive_particle();
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                let expected = gorkov_potential(
                    p.radius().into_base(),
                    p_sq[[i, j, k]],
                    v_sq[[i, j, k]],
                    RHO,
                    C,
                    p.density_ratio().into_base(),
                    p.compressibility_ratio().into_base(),
                );
                assert_eq!(field.potential()[[i, j, k]], expected);
            }
        }
    }
}

/// Standing-wave fixture: `p = P₀·cos(kx)·cos(ωt)` under a broad
/// Gaussian envelope in (y, z) so the trap is genuinely 3D.
/// Returns the evaluation, the grid geometry and the analytic
/// constants.
struct StandingWave {
    field: GorkovField,
    nx: usize,
    dx: f64,
    centre_j: usize,
    centre_k: usize,
    lambda: f64,
    phi: f64,
    e_ac: f64,
    k_wave: f64,
}

fn standing_wave(particle: GorkovParticle) -> StandingWave {
    let lambda = C / F0;
    let k_wave = 2.0 * PI / lambda;
    let p0 = 1.0e5;
    let nx = 201;
    let dx = lambda / 200.0;
    let ny = 41;
    let dy = lambda / 20.0;
    let w = 2.0 * lambda;
    let mut p_sq = Array3::<f64>::zeros([nx, ny, ny]);
    let mut v_sq = Array3::<f64>::zeros([nx, ny, ny]);
    for i in 0..nx {
        let x = i as f64 * dx;
        let cos2 = (k_wave * x).cos().powi(2);
        let sin2 = (k_wave * x).sin().powi(2);
        for j in 0..ny {
            let y = (j as f64 - 20.0) * dy;
            for kk in 0..ny {
                let z = (kk as f64 - 20.0) * dy;
                let env = (-(y * y + z * z) / (w * w)).exp();
                p_sq[[i, j, kk]] = 0.5 * p0 * p0 * cos2 * env;
                v_sq[[i, j, kk]] = 0.5 * p0 * p0 * sin2 / (RHO * RHO * C * C) * env;
            }
        }
    }
    let field = GorkovField::from_mean_square_fields(particle, water(), &p_sq, &v_sq, [dx, dy, dy])
        .unwrap();
    StandingWave {
        field,
        nx,
        dx,
        centre_j: 20,
        centre_k: 20,
        lambda,
        phi: particle.contrast_factor(),
        e_ac: p0 * p0 / (4.0 * RHO * C * C),
        k_wave,
    }
}

#[test]
fn standing_wave_force_matches_closed_form() {
    // (a) Fₓ(x) = 4πΦ·k·a³·E_ac·sin(2kx) on the trap axis.
    // Tolerance: the central-difference gradient of the sampled
    // potential truncates at (k·dx)²/6 ≈ 1.6e-4 relative; the bound
    // below is 2e-3 of F_max, an order above the truncation.
    let sw = standing_wave(positive_particle());
    let a: f64 = 5e-6;
    let f_max = 4.0 * PI * sw.phi.abs() * sw.k_wave * a.powi(3) * sw.e_ac;
    assert!(f_max > 0.0);
    let fx = &sw.field.force()[0];
    for i in 2..sw.nx - 2 {
        let x = i as f64 * sw.dx;
        let analytic = f_max * (2.0 * sw.k_wave * x).sin();
        let numeric = fx[[i, sw.centre_j, sw.centre_k]];
        assert!(
            (numeric - analytic).abs() <= 2.0e-3 * f_max,
            "i={i}: numeric {numeric:e} vs analytic {analytic:e} (F_max {f_max:e})"
        );
    }
}

#[test]
fn standing_wave_equilibria_and_stiffness_match_closed_form() {
    // (a)+(b): a positive-contrast particle traps at the pressure
    // nodes x = λ/4, 3λ/4; stiffness there is
    // K = 8πΦ·k²·a³·E_ac (analytic d²U/dx²). Tolerance 2%: the
    // stiffness is a difference of differences, truncating around
    // (k·dx)²/12 ≈ 8e-5 relative; 2% leaves ample margin.
    let sw = standing_wave(positive_particle());
    let equilibria = sw.field.equilibria();
    let stable: Vec<&TrapEquilibrium> = equilibria.iter().filter(|e| e.stable).collect();
    assert!(
        stable.len() >= 2,
        "expected stable traps at both nodes, got {equilibria:?}"
    );
    let a: f64 = 5e-6;
    let k_analytic = 8.0 * PI * sw.phi * sw.k_wave.powi(2) * a.powi(3) * sw.e_ac;
    for node in [sw.lambda / 4.0, 3.0 * sw.lambda / 4.0] {
        let eq = stable
            .iter()
            .find(|e| (e.position_m[0] - node).abs() < sw.dx)
            .unwrap_or_else(|| panic!("no stable equilibrium within dx of node x={node:e}"));
        // Transverse position is measured from the grid origin;
        // the trap axis sits at 20 voxels = one wavelength in.
        assert!(
            (eq.position_m[1] - sw.lambda).abs() < 8.0e-5
                && (eq.position_m[2] - sw.lambda).abs() < 8.0e-5,
            "equilibrium off axis: {:?}",
            eq.position_m
        );
        let k_xx = eq.stiffness[0][0];
        assert!(
            (k_xx - k_analytic).abs() / k_analytic < 0.02,
            "K_xx {k_xx:e} vs analytic {k_analytic:e}"
        );
        assert!(eq.principal_stiffness[0] > 0.0);
    }
}

#[test]
fn negative_contrast_flips_equilibrium_to_antinode() {
    // (a) sign flip: Φ < 0 traps at the antinode x = λ/2, and the
    // force at a probe point reverses sign against Φ > 0.
    let sw_neg = standing_wave(negative_particle());
    let equilibria = sw_neg.field.equilibria();
    let stable: Vec<&TrapEquilibrium> = equilibria.iter().filter(|e| e.stable).collect();
    assert!(
        stable
            .iter()
            .any(|e| (e.position_m[0] - sw_neg.lambda / 2.0).abs() < sw_neg.dx),
        "no stable antinode trap: {stable:?}"
    );
    assert!(
        !stable
            .iter()
            .any(|e| (e.position_m[0] - sw_neg.lambda / 4.0).abs() < sw_neg.dx),
        "node must not be a stable trap for Φ < 0: {stable:?}"
    );

    // Probe at x = λ/8 (sin(2kx) = +1): force signs oppose.
    let sw_pos = standing_wave(positive_particle());
    let i_probe = 25; // x = 25·dx = λ/8
    let f_pos = sw_pos.field.force()[0][[i_probe, sw_pos.centre_j, sw_pos.centre_k]];
    let f_neg = sw_neg.field.force()[0][[i_probe, sw_neg.centre_j, sw_neg.centre_k]];
    assert!(
        f_pos > 0.0 && f_neg < 0.0,
        "sign flip: {f_pos:e} vs {f_neg:e}"
    );
}

#[test]
fn stiffness_tensor_is_exact_for_a_quadratic_potential() {
    // (b) machinery check: with f₂ = 0, f₁ = 1 the potential is a
    // rescaling of ⟨p²⟩, so feed a rotated quadratic through ⟨p²⟩.
    // Central differences are exact for quadratics: the recovered
    // tensor and its eigenvalues must match to rounding.
    let particle = GorkovParticle::new(
        Length::from_base(1e-5),
        Dimensionless::from_base(1.0),
        Dimensionless::from_base(0.0),
    )
    .unwrap();
    let (s, co) = (0.5_f64, 3.0_f64.sqrt() / 2.0); // 30° about z
    let diag = [2.0e-9, 5.0e-9, 9.0e-9];
    let mut k0 = [[0.0; 3]; 3];
    // K0 = R·diag·Rᵀ with R the z-rotation.
    let r = [[co, -s, 0.0], [s, co, 0.0], [0.0, 0.0, 1.0]];
    for i in 0..3 {
        for j in 0..3 {
            k0[i][j] = (0..3).map(|m| r[i][m] * diag[m] * r[j][m]).sum();
        }
    }
    let n = 15;
    let h = 2.0e-5;
    let centre = 7.0 * h;
    // U = prefactor·⟨p²⟩/(ρc²) with prefactor = 2πa³/3, f₁ = 1.
    let prefactor = 2.0 * PI * 1e-5_f64.powi(3) / 3.0;
    let scale = RHO * C * C / prefactor;
    let mut p_sq = Array3::<f64>::zeros([n, n, n]);
    let v_sq = Array3::<f64>::zeros([n, n, n]);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let d = [
                    i as f64 * h - centre,
                    j as f64 * h - centre,
                    k as f64 * h - centre,
                ];
                let mut u = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        u += 0.5 * k0[a][b] * d[a] * d[b];
                    }
                }
                p_sq[[i, j, k]] = u * scale;
            }
        }
    }
    let field =
        GorkovField::from_mean_square_fields(particle, water(), &p_sq, &v_sq, [h; 3]).unwrap();
    let equilibria = field.equilibria();
    assert_eq!(equilibria.len(), 1, "one quadratic well: {equilibria:?}");
    let eq = equilibria[0];
    assert!(eq.stable);
    for axis in 0..3 {
        assert!(
            (eq.position_m[axis] - centre).abs() < 1e-9,
            "position axis {axis}: {} vs {centre}",
            eq.position_m[axis]
        );
        for other in 0..3 {
            let (got, want) = (eq.stiffness[axis][other], k0[axis][other]);
            assert!(
                (got - want).abs() / want.abs().max(1e-12) < 1e-6,
                "K[{axis}][{other}] {got:e} vs {want:e}"
            );
        }
        assert!(
            (eq.principal_stiffness[axis] - diag[axis]).abs() / diag[axis] < 1e-9,
            "principal[{axis}] {} vs {}",
            eq.principal_stiffness[axis],
            diag[axis]
        );
    }
}

#[test]
fn phasor_input_matches_mean_square_input() {
    // Standing wave (no envelope) as phasors: P = P₀cos(kx),
    // Vₓ = i·(P₀/ρc)·sin(kx) (peak amplitudes) must give the same
    // potential as the mean-square route.
    let lambda = C / F0;
    let k_wave = 2.0 * PI / lambda;
    let p0 = 1.0e5;
    let nx = 101;
    let dx = lambda / 100.0;
    let shape = [nx, 3, 3];
    let mut pressure = Array3::<Complex64>::zeros(shape);
    let mut vx = Array3::<Complex64>::zeros(shape);
    let vy = Array3::<Complex64>::zeros(shape);
    let vz = Array3::<Complex64>::zeros(shape);
    let mut p_sq = Array3::<f64>::zeros(shape);
    let mut v_sq = Array3::<f64>::zeros(shape);
    for i in 0..nx {
        let x = i as f64 * dx;
        for j in 0..3 {
            for k in 0..3 {
                pressure[[i, j, k]] = Complex64::new(p0 * (k_wave * x).cos(), 0.0);
                vx[[i, j, k]] = Complex64::new(0.0, p0 / (RHO * C) * (k_wave * x).sin());
                p_sq[[i, j, k]] = 0.5 * p0 * p0 * (k_wave * x).cos().powi(2);
                v_sq[[i, j, k]] = 0.5 * p0 * p0 * (k_wave * x).sin().powi(2) / (RHO * RHO * C * C);
            }
        }
    }
    let spacing = [dx, dx, dx];
    let from_phasor = GorkovField::from_phasors(
        positive_particle(),
        water(),
        &pressure,
        &[vx, vy, vz],
        spacing,
    )
    .unwrap();
    let from_ms =
        GorkovField::from_mean_square_fields(positive_particle(), water(), &p_sq, &v_sq, spacing)
            .unwrap();
    for i in 0..nx {
        let (a, b) = (
            from_phasor.potential()[[i, 1, 1]],
            from_ms.potential()[[i, 1, 1]],
        );
        assert!(
            (a - b).abs() <= 1e-12 * b.abs().max(1e-30),
            "i={i}: phasor {a:e} vs mean-square {b:e}"
        );
    }
}

#[test]
fn validation_rejects_bad_inputs() {
    let p_sq = Array3::<f64>::zeros([5, 5, 5]);
    let v_sq_bad = Array3::<f64>::zeros([5, 5, 4]);
    assert!(GorkovField::from_mean_square_fields(
        positive_particle(),
        water(),
        &p_sq,
        &v_sq_bad,
        [1e-4; 3]
    )
    .is_err());
    let v_sq = Array3::<f64>::zeros([5, 5, 5]);
    assert!(GorkovField::from_mean_square_fields(
        positive_particle(),
        water(),
        &p_sq,
        &v_sq,
        [1e-4, 0.0, 1e-4]
    )
    .is_err());
    let thin = Array3::<f64>::zeros([5, 2, 5]);
    assert!(GorkovField::from_mean_square_fields(
        positive_particle(),
        water(),
        &thin,
        &thin,
        [1e-4; 3]
    )
    .is_err());
    assert!(GorkovParticle::new(
        Length::from_base(0.0),
        Dimensionless::from_base(1.05),
        Dimensionless::from_base(0.9)
    )
    .is_err());
    assert!(GorkovParticle::new(
        Length::from_base(5e-6),
        Dimensionless::from_base(-1.0),
        Dimensionless::from_base(0.9)
    )
    .is_err());
    assert!(GorkovMedium::new(MassDensity::from_base(0.0), Velocity::from_base(C)).is_err());
}

#[path = "tests_vortex.rs"]
mod vortex;
