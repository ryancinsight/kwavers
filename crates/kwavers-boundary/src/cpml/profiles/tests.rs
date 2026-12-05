use super::*;
use crate::cpml::config::CPMLConfig;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_grid::Grid;

/// The k-Wave wall value is `sigma_max = pml_alpha * c0 / dx`.
/// # Panics
/// - Panics if `grid`.
/// - Panics if `CPMLProfiles::new should succeed`.
///
#[test]
fn test_cpml_sigma_max_formula() {
    let c0 = SOUND_SPEED_WATER_SIM;
    let dx = 1e-3_f64;
    let pml_size = 10_usize;
    let dt = 1e-7_f64;
    let pml_alpha = 2.0_f64;

    let grid = Grid::new(32, 32, 32, dx, dx, dx).expect("grid");
    let config = CPMLConfig::with_thickness(pml_size).with_alpha(pml_alpha);

    let profiles =
        CPMLProfiles::new(&config, &grid, c0, dt).expect("CPMLProfiles::new should succeed");

    let expected_sigma_max = pml_alpha * (c0 / dx);
    let actual = profiles.sigma_x[0];
    assert!(
        (actual - expected_sigma_max).abs() / expected_sigma_max < 0.01,
        "sigma_max = {actual:.1} should match k-Wave formula {expected_sigma_max:.1}"
    );
}

/// Singleton axes must remain CPML-neutral for lower-dimensional embeddings.
/// # Panics
/// - Panics if `grid`.
/// - Panics if `CPMLProfiles::new should succeed`.
///
#[test]
fn test_singleton_axis_profiles_are_neutral() {
    let c0 = SOUND_SPEED_WATER_SIM;
    let dx = 1e-3_f64;
    let dt = 1e-7_f64;

    let grid = Grid::new(32, 32, 1, dx, dx, dx).expect("grid");
    let config = CPMLConfig::with_thickness(10).with_alpha(2.0);

    let profiles =
        CPMLProfiles::new(&config, &grid, c0, dt).expect("CPMLProfiles::new should succeed");

    assert!(profiles.sigma_x.iter().any(|&v| v > 0.0));
    assert!(profiles.sigma_y.iter().any(|&v| v > 0.0));
    assert!(profiles.sigma_z.iter().all(|&v| v == 0.0));
    assert!(profiles.sigma_z_sgz.iter().all(|&v| v == 0.0));
    assert!(profiles.kappa_z.iter().all(|&v| v == 1.0));
    assert!(profiles.alpha_z.iter().all(|&v| v == 0.0));
    assert!(profiles.a_z.iter().all(|&v| v == 0.0));
    assert!(profiles.b_z.iter().all(|&v| v == 1.0));
}

/// Precomputed PML factors satisfy `pml_vel_*`i` = exp(-sigma_*_sg*`i` * dt/2)`
/// and `pml_den_*`i` = exp(-sigma_*`i` * dt/2)`.
///
/// Mathematical derivation: Treeby & Cox (2010) Eq. 17 applies the multiplicative
/// PML factor `exp(-σ·Δt/2)` twice per step.  The precomputed arrays materialise
/// each factor once at construction, enabling O(N) multiplications per step
/// instead of O(N) transcendental evaluations.
///
/// Invariants:
/// - PML wall cell: `pml_factor = exp(-sigma_max_at_wall * dt/2)` < 1
/// - Interior cell: `sigma = 0 → exp(0) = 1.0` (no attenuation)
/// - Staggered (velocity) vs collocated (density) factors differ at wall cells.
/// # Panics
/// - Panics if `CPMLProfiles::new` fails.
///
#[test]
fn test_precomputed_pml_exp_factors_match_sigma() {
    let c0 = SOUND_SPEED_WATER_SIM;
    let dx = 1e-3_f64;
    let pml_size = 10_usize;
    let dt = 1e-7_f64;
    let pml_alpha = 2.0_f64;

    let nx = 32;
    let grid = Grid::new(nx, nx, nx, dx, dx, dx).expect("grid");
    let config = CPMLConfig::with_thickness(pml_size).with_alpha(pml_alpha);
    let p = CPMLProfiles::new(&config, &grid, c0, dt).expect("CPMLProfiles::new");

    // ── Velocity factors (staggered sigma) ────────────────────────────────
    for i in 0..nx {
        let expected_vx = (-p.sigma_x_sgx[i] * dt * 0.5).exp();
        assert!(
            (p.pml_vel_x[i] - expected_vx).abs() < 1e-15,
            "pml_vel_x[{i}]: expected {expected_vx:.15e}, got {:.15e}",
            p.pml_vel_x[i]
        );
        let expected_vy = (-p.sigma_y_sgy[i] * dt * 0.5).exp();
        assert!(
            (p.pml_vel_y[i] - expected_vy).abs() < 1e-15,
            "pml_vel_y[{i}]"
        );
        let expected_vz = (-p.sigma_z_sgz[i] * dt * 0.5).exp();
        assert!(
            (p.pml_vel_z[i] - expected_vz).abs() < 1e-15,
            "pml_vel_z[{i}]"
        );

        // ── Density factors (collocated sigma) ────────────────────────────
        let expected_dx = (-p.sigma_x[i] * dt * 0.5).exp();
        assert!(
            (p.pml_den_x[i] - expected_dx).abs() < 1e-15,
            "pml_den_x[{i}]"
        );
        let expected_dy = (-p.sigma_y[i] * dt * 0.5).exp();
        assert!(
            (p.pml_den_y[i] - expected_dy).abs() < 1e-15,
            "pml_den_y[{i}]"
        );
        let expected_dz = (-p.sigma_z[i] * dt * 0.5).exp();
        assert!(
            (p.pml_den_z[i] - expected_dz).abs() < 1e-15,
            "pml_den_z[{i}]"
        );
    }

    // Interior cells must have factor = 1.0 (sigma = 0 → exp(0) = 1).
    let mid = nx / 2;
    assert!(
        (p.pml_vel_x[mid] - 1.0).abs() < 1e-14,
        "pml_vel_x at interior must be 1.0, got {}",
        p.pml_vel_x[mid]
    );
    assert!(
        (p.pml_den_x[mid] - 1.0).abs() < 1e-14,
        "pml_den_x at interior must be 1.0, got {}",
        p.pml_den_x[mid]
    );

    // PML wall cell must attenuate (factor < 1.0 since sigma_wall > 0).
    assert!(
        p.pml_vel_x[0] < 1.0,
        "pml_vel_x at PML wall must attenuate: got {}",
        p.pml_vel_x[0]
    );
    assert!(
        p.pml_den_x[0] < 1.0,
        "pml_den_x at PML wall must attenuate: got {}",
        p.pml_den_x[0]
    );

    // Staggered and collocated factors differ at wall (staggered is less absorbing).
    assert!(
        p.pml_vel_x[0] > p.pml_den_x[0],
        "staggered factor must be less absorbing than collocated at PML wall: \
         pml_vel_x[0]={:.8} pml_den_x[0]={:.8}",
        p.pml_vel_x[0],
        p.pml_den_x[0]
    );
}

/// Precomputed PML factors are consistent with `apply_velocity_pml_directional`
/// and `apply_acoustic_directional` — both must apply the same per-element attenuation.
///
/// This is the differential-equivalence test between the legacy per-step exp() path
/// and the precomputed-factor path.
/// # Panics
/// - Panics if `CPMLBoundary::new_with_time_step` fails or any assertion fails.
///
#[test]
fn test_fused_pml_matches_sequential_pml() {
    use crate::{Boundary, CPMLBoundary};
    use leto::Array3;

    let c0 = SOUND_SPEED_WATER_SIM;
    let dx = 1e-3_f64;
    let dt = 1e-7_f64;
    let pml_alpha = 2.0_f64;
    let nx = 16_usize;

    let grid = Grid::new(nx, nx, nx, dx, dx, dx).expect("grid");
    let config = CPMLConfig::with_thickness(4).with_alpha(pml_alpha);
    let mut boundary =
        CPMLBoundary::new_with_time_step(config.clone(), &grid, c0, Some(dt)).expect("boundary");

    let profiles = CPMLProfiles::new(&config, &grid, c0, dt).expect("profiles");

    // Construct a non-trivial initial field: random-ish values using deterministic formula.
    let shape = [nx, nx, nx];
    let u_init: Array3<f64> = Array3::from_shape_fn(shape, |[i, j, k]| {
        ((i + 2 * j + 3 * k) as f64 * 0.001).sin()
    });

    // ── Legacy path: apply pre-PML then post-PML with no gradient term ──────
    // pre: u *= pml; gradient = 0; post: u *= pml ↔ u *= pml^2
    let mut u_sequential = u_init.clone();
    boundary
        .apply_velocity_pml_directional(u_sequential.view_mut(), &grid, 0, 0)
        .expect("pre-PML x");
    boundary
        .apply_velocity_pml_directional(u_sequential.view_mut(), &grid, 0, 0)
        .expect("post-PML x");

    // ── Fused path: u = pml * (pml * u_old - 0) = pml^2 * u_old ────────────
    let mut u_fused = u_init.clone();
    let pml_vx = profiles.pml_vel_x.as_slice().expect("contiguous");
    for i in 0..nx {
        let p = pml_vx[i];
        for j in 0..nx {
            for k in 0..nx {
                u_fused[[i, j, k]] = p * (p * u_fused[[i, j, k]]);
            }
        }
    }

    // Both paths must produce identical results (bitwise, or within f64 rounding).
    for i in 0..nx {
        for j in 0..nx {
            for k in 0..nx {
                let seq = u_sequential[[i, j, k]];
                let fused = u_fused[[i, j, k]];
                assert!(
                    (seq - fused).abs() < 1e-15 * seq.abs().max(1e-20),
                    "mismatch at [{i},{j},{k}]: sequential={seq:.15e} fused={fused:.15e} diff={:.3e}",
                    (seq - fused).abs()
                );
            }
        }
    }
}

#[test]
fn polynomial_order_grades_sigma_and_kappa() {
    let c0 = SOUND_SPEED_WATER_SIM;
    let dx = 1e-3;
    let dt = 1e-7;
    let grid = Grid::new(32, 32, 32, dx, dx, dx).expect("grid");
    let config = CPMLConfig::with_thickness(10)
        .with_alpha(2.0)
        .with_cfs_pml(3.0, 0.0);
    let quartic = CPMLProfiles::new(&config, &grid, c0, dt).expect("quartic profile");
    let quadratic = CPMLProfiles::new(
        &CPMLConfig {
            polynomial_order: 2.0,
            ..config
        },
        &grid,
        c0,
        dt,
    )
    .expect("quadratic profile");

    // The innermost left PML cell is at q = 0.1, so q² / q⁴ = 100.
    let sigma_ratio = quadratic.sigma_x[9] / quartic.sigma_x[9];
    let kappa_ratio = (quadratic.kappa_x[9] - 1.0) / (quartic.kappa_x[9] - 1.0);
    assert!((sigma_ratio - 100.0).abs() < 1e-9);
    assert!((kappa_ratio - 100.0).abs() < 1e-9);
}

#[test]
fn default_order_preserves_legacy_quartic_grading() {
    let c0 = SOUND_SPEED_WATER_SIM;
    let dx = 1e-3;
    let grid = Grid::new(48, 48, 48, dx, dx, dx).expect("grid");
    let config = CPMLConfig::default();
    assert_eq!(config.polynomial_order, 4.0);
    let profiles = CPMLProfiles::new(&config, &grid, c0, 1e-7).expect("profiles");
    let wall_sigma = config.per_dimension_alpha.x * (c0 / dx);

    for i in 0..config.per_dimension.x {
        let q = (20.0 - i as f64) / 20.0;
        let q_staggered = (20.0 - i as f64 - 0.5) / 20.0;
        assert_eq!(
            profiles.sigma_x[i].to_bits(),
            (wall_sigma * q.powi(4)).to_bits()
        );
        assert_eq!(
            profiles.sigma_x_sgx[i].to_bits(),
            (wall_sigma * q_staggered.powi(4)).to_bits()
        );
    }
}

/// Roden-Gedney coefficients reduce to `b = exp(-sigma dt)` and `a = b - 1`.
/// # Panics
/// - Panics if `grid`.
/// - Panics if `CPMLProfiles::new should succeed`.
///
#[test]
fn test_cpml_recursive_convolution_coefficients() {
    let c0 = SOUND_SPEED_WATER_SIM;
    let dx = 1e-3_f64;
    let pml_size = 10_usize;
    let dt = 1e-7_f64;
    let pml_alpha = 2.0_f64;

    let nx = 32;
    let grid = Grid::new(nx, nx, nx, dx, dx, dx).expect("grid");
    let config = CPMLConfig::with_thickness(pml_size).with_alpha(pml_alpha);

    let profiles =
        CPMLProfiles::new(&config, &grid, c0, dt).expect("CPMLProfiles::new should succeed");

    let sigma_max = profiles.sigma_x[0];
    let expected_b = (-sigma_max * dt).exp();
    let expected_a = expected_b - 1.0;

    assert!(
        (profiles.b_x[0] - expected_b).abs() < 1e-12,
        "b_x at PML wall: expected {expected_b:.10}, got {:.10}",
        profiles.b_x[0]
    );
    assert!(
        (profiles.a_x[0] - expected_a).abs() < 1e-12,
        "a_x at PML wall: expected {expected_a:.10}, got {:.10}",
        profiles.a_x[0]
    );

    let mid = nx / 2;
    assert!(
        (profiles.b_x[mid] - 1.0).abs() < 1e-14,
        "b_x at interior must be 1.0, got {}",
        profiles.b_x[mid]
    );
    assert!(
        profiles.a_x[mid].abs() < 1e-14,
        "a_x at interior must be 0.0, got {}",
        profiles.a_x[mid]
    );
}

/// CFS-PML grading and canonical recursion coefficients (Roden & Gedney 2000).
///
/// With `with_cfs_pml(κ_max, α_max)`:
/// - `κ(q) = 1 + (κ_max−1)·q⁴` ⇒ wall cell (q=1) has κ = κ_max; κ decays toward 1
///   at the interface.
/// - `α(q) = α_max·(1−q)` ⇒ wall cell has α = 0; α grows toward α_max at the
///   interface (opposite grading to σ/κ — the load-bearing CFS detail).
/// - At the wall: `b = exp(−σ·Δt/κ_max)`, `a = (b−1)/κ_max` (since α=0 there).
#[test]
fn test_cfs_pml_grading_and_coefficients() {
    let c0 = SOUND_SPEED_WATER_SIM;
    let dx = 1e-3_f64;
    let pml_size = 10_usize;
    let dt = 1e-7_f64;
    let pml_alpha = 2.0_f64;
    let kappa_max = 7.0_f64;
    let alpha_max = 1.0e6_f64; // ≈ π·f₀ scale for a ~0.3 MHz source

    let nx = 32;
    let grid = Grid::new(nx, nx, nx, dx, dx, dx).expect("grid");
    let config = CPMLConfig::with_thickness(pml_size)
        .with_alpha(pml_alpha)
        .with_cfs_pml(kappa_max, alpha_max);
    let p = CPMLProfiles::new(&config, &grid, c0, dt).expect("CPMLProfiles::new");

    // Wall cell (index 0, q = 1): κ = κ_max exactly, α = 0 exactly.
    assert!(
        (p.kappa_x[0] - kappa_max).abs() < 1e-12,
        "κ at wall should be κ_max={kappa_max}, got {}",
        p.kappa_x[0]
    );
    assert!(
        p.alpha_x[0].abs() < 1e-12,
        "α at wall should be 0, got {}",
        p.alpha_x[0]
    );

    // Innermost PML cell (index pml_size−1, q = 1/pml_size): κ ≈ 1, α near α_max.
    let inner = pml_size - 1;
    let q_inner = 1.0 / pml_size as f64;
    let expected_kappa_inner = (kappa_max - 1.0).mul_add(q_inner.powi(4), 1.0);
    let expected_alpha_inner = alpha_max * (1.0 - q_inner);
    assert!(
        (p.kappa_x[inner] - expected_kappa_inner).abs() < 1e-9,
        "κ at interface: expected {expected_kappa_inner}, got {}",
        p.kappa_x[inner]
    );
    assert!(
        (p.alpha_x[inner] - expected_alpha_inner).abs() < 1e-6,
        "α at interface: expected {expected_alpha_inner}, got {}",
        p.alpha_x[inner]
    );

    // κ grades monotonically wall→interface (decreasing); α grades opposite.
    assert!(
        p.kappa_x[0] > p.kappa_x[inner],
        "κ must decrease wall→interface"
    );
    assert!(
        p.alpha_x[0] < p.alpha_x[inner],
        "α must increase wall→interface"
    );

    // Canonical recursion at the wall (α=0): b = exp(−σ/κ_max·dt), a = (b−1)/κ_max.
    let sigma_wall = p.sigma_x[0];
    let expected_b = (-sigma_wall / kappa_max * dt).exp();
    let expected_a = (expected_b - 1.0) / kappa_max;
    assert!(
        (p.b_x[0] - expected_b).abs() < 1e-12,
        "b at wall: expected {expected_b:.12}, got {:.12}",
        p.b_x[0]
    );
    assert!(
        (p.a_x[0] - expected_a).abs() < 1e-12,
        "a at wall: expected {expected_a:.12}, got {:.12}",
        p.a_x[0]
    );

    // The split-field σ profile (PSTD parity path) is unaffected by CFS terms.
    let sigma_only = CPMLProfiles::new(
        &CPMLConfig::with_thickness(pml_size).with_alpha(pml_alpha),
        &grid,
        c0,
        dt,
    )
    .expect("σ-only profiles");
    assert_eq!(
        p.sigma_x, sigma_only.sigma_x,
        "CFS must not change the σ damping profile (split-field parity)"
    );
    assert_eq!(
        p.pml_den_x, sigma_only.pml_den_x,
        "split-field decay factors must be unchanged"
    );
}

/// ## Theorem
/// The k-Wave profile uses the per-axis damping scale and polynomial order.
#[test]
fn target_reflection_does_not_enter_the_profile() {
    let grid = Grid::new(32, 32, 32, 1e-4, 1e-4, 1e-4).expect("grid");
    let dt = 1e-8;

    let build = |r0: f64| {
        let config = CPMLConfig {
            target_reflection: r0,
            ..CPMLConfig::default()
        };
        CPMLProfiles::new(&config, &grid, SOUND_SPEED_WATER_SIM, dt).expect("profiles")
    };

    let loose = build(1e-3);
    let tight = build(1e-12);

    for (axis, (a, b)) in [
        (0, (&loose.sigma_x, &tight.sigma_x)),
        (1, (&loose.sigma_y, &tight.sigma_y)),
        (2, (&loose.sigma_z, &tight.sigma_z)),
    ] {
        assert_eq!(
            a.as_slice(),
            b.as_slice(),
            "sigma on axis {axis} must be independent of target_reflection"
        );
    }
    assert_eq!(loose.b_x.as_slice(), tight.b_x.as_slice());
    assert_eq!(loose.a_x.as_slice(), tight.a_x.as_slice());
    assert_eq!(loose.b_x_sgx.as_slice(), tight.b_x_sgx.as_slice());
    assert_eq!(loose.a_x_sgx.as_slice(), tight.a_x_sgx.as_slice());
}

#[test]
fn reflection_uses_realized_conductivity() {
    let dx = 0.001;
    let c = SOUND_SPEED_WATER_SIM;
    let mut config = CPMLConfig::default()
        .with_pml_size(4, 9, 0)
        .with_alpha_xyz(3.0, 1.0, 8.0);
    config.polynomial_order = 2.5;
    let profiles = CPMLProfiles::new(
        &config,
        &Grid::new(32, 32, 1, dx, dx, dx).expect("valid grid"),
        c,
        1e-7,
    )
    .expect("valid profile");

    for (dim, cells, wall_sigma) in [(0, 4.0, profiles.sigma_x[0]), (1, 9.0, profiles.sigma_y[0])] {
        // Collino–Tsogka round-trip attenuation through the continuous
        // polynomial using the wall conductivity produced by the kernel.
        let normal = (-2.0 * wall_sigma * (cells * dx) / ((2.5 + 1.0) * c)).exp();
        let estimate = config
            .theoretical_reflection_for_dimension(dim, 1.0, dx, c)
            .unwrap();
        assert!(
            (estimate - normal).abs() < 1e-12,
            "axis {dim}: profile predicts {normal:e}, got {estimate:e}"
        );
        let oblique = config
            .theoretical_reflection_for_dimension(dim, 0.5, dx, c)
            .unwrap();
        assert!((oblique - normal.sqrt()).abs() < 1e-12);
    }

    let expected_y = (-2.0_f64 * 9.0 / 3.5).exp();
    assert!((config.theoretical_reflection(1.0, dx, c) - expected_y).abs() < 1e-12);
    let prior = config.theoretical_reflection(1.0, dx, c);
    config.target_reflection = 1e-3;
    assert_eq!(config.theoretical_reflection(1.0, dx, c), prior);
}

#[test]
fn reflection_is_unattenuated_at_grazing_or_without_a_layer() {
    let config = CPMLConfig::default().with_pml_size(4, 9, 0);
    assert_eq!(config.theoretical_reflection(0.0, 0.001, 1500.0), 1.0);
    assert_eq!(
        config
            .theoretical_reflection_for_dimension(2, 1.0, 0.001, 1500.0)
            .unwrap(),
        1.0
    );
}
