use super::super::config::NewtonKrylovConfig;
use super::super::coupler::MonolithicCoupler;
use super::super::residual_metric::norm;
use crate::krylov::GMRESConfig;
use kwavers_field::UnifiedFieldType;
use leto::Array3;

#[test]
fn test_compute_residual_zero_fields() {
    let coupler = MonolithicCoupler::new(NewtonKrylovConfig::default(), GMRESConfig::default());
    let field_order = vec![UnifiedFieldType::Pressure, UnifiedFieldType::Temperature];
    let dims = (4, 3, 2);
    let n = (field_order.len()) * dims.0;
    let u = Array3::zeros((n, dims.1, dims.2));
    let u_prev = Array3::zeros((n, dims.1, dims.2));

    let res = coupler
        .compute_residual(&u, &u_prev, 1e-6, dims, &field_order)
        .unwrap();
    let norm = norm(&res);
    assert!(
        norm < 1e-15,
        "Residual of zero state should be zero, got {norm}"
    );
}

#[test]
fn test_pressure_residual_scales_laplacian_by_sound_speed_squared() {
    let mut coupler = MonolithicCoupler::new(NewtonKrylovConfig::default(), GMRESConfig::default());
    coupler.physics_coefficients.sound_speed = 3.0;
    coupler.grid_spacing = (1.0, 1.0, 1.0);

    let dims = (3, 3, 3);
    let field_order = vec![UnifiedFieldType::Pressure];
    let mut u = Array3::zeros(dims);
    u[[1, 1, 1]] = 1.0;
    let u_prev = Array3::zeros(dims);

    let residual = coupler
        .compute_residual(&u, &u_prev, 1.0, dims, &field_order)
        .unwrap();

    // Centered 3-D Laplacian of a unit impulse is -6. The pressure residual is
    // p - dt * c^2 * laplacian(p), so 1 - 1 * 9 * (-6) = 55.
    assert_eq!(residual[[1, 1, 1]], 55.0);
}

/// Halving the Grüneisen parameter halves the photoacoustic source contribution
/// in the Pressure block residual.
///
/// The photoacoustic source is `R_p += Γ · μ_a · I` (Oraevsky & Karabutov
/// 2003). With zero pressure and no Laplacian contribution, the residual at a
/// lit voxel is proportional to `Γ · μ_a · I`, so halving `Γ` halves the
/// residual contribution.
#[test]
fn test_photoacoustic_source_scales_with_gruneisen() {
    let make_coupler = |gruneisen: f64| {
        let mut c = MonolithicCoupler::new(NewtonKrylovConfig::default(), GMRESConfig::default());
        c.physics_coefficients.gruneisen = gruneisen;
        c.grid_spacing = (1e-3, 1e-3, 1e-3);
        c
    };

    let dims = (4, 4, 4);
    let nx = dims.0;
    let field_order = vec![UnifiedFieldType::Pressure, UnifiedFieldType::LightFluence];
    let n_blocks = field_order.len();

    let mut u = Array3::zeros((n_blocks * nx, dims.1, dims.2));
    u[[nx + 1, 1, 1]] = 1.0;
    let mut u_prev = Array3::zeros((n_blocks * nx, dims.1, dims.2));
    u_prev[[nx + 1, 1, 1]] = 1.0;

    let c1 = make_coupler(0.12);
    let r1 = c1
        .compute_residual(&u, &u_prev, 1e-6, dims, &field_order)
        .unwrap();

    let c2 = make_coupler(0.06);
    let r2 = c2
        .compute_residual(&u, &u_prev, 1e-6, dims, &field_order)
        .unwrap();

    let v1 = r1[[1, 1, 1]];
    let v2 = r2[[1, 1, 1]];
    assert!(
        v1.abs() > 1e-20,
        "Pressure residual at lit voxel must be non-zero, got {v1}"
    );
    let ratio = v1 / v2;
    assert!(
        (ratio - 2.0).abs() < 1e-10,
        "Residual ratio (gamma=0.12)/(gamma=0.06) must be exactly 2.0, got {ratio}"
    );
}

#[test]
fn test_pressure_residual_is_second_order_wave_equation() {
    let mut coupler = MonolithicCoupler::new(NewtonKrylovConfig::default(), GMRESConfig::default());
    coupler.physics_coefficients.sound_speed = 3.0;
    coupler.grid_spacing = (1.0, 1.0, 1.0);

    let dims = (3, 3, 3);
    let field_order = vec![UnifiedFieldType::Pressure];

    // Linear-in-time uniform wave p(t) = t:
    //   p^{n-1} = 1.0, p^n = 2.0, p^{n+1} = 3.0, ∇²p = 0.
    // The second-order wave residual (p^{n+1} - 2p^n + p^{n-1}) - dt²c²∇²p
    // must be exactly 0, whereas the old first-order diffusion residual gave +1.
    let prev2 = Array3::from_elem(dims, 1.0);
    let u_prev = Array3::from_elem(dims, 2.0);
    let u = Array3::from_elem(dims, 3.0);
    coupler.pressure_prev2 = Some(prev2);

    let residual = coupler
        .compute_residual(&u, &u_prev, 1.0, dims, &field_order)
        .unwrap();
    assert!(
        residual[[1, 1, 1]].abs() < 1e-12,
        "Constant-velocity pressure field must have zero wave residual, got {}",
        residual[[1, 1, 1]]
    );
}

#[test]
fn test_monolithic_pressure_step_propagates_rather_than_pure_decay() {
    use kwavers_grid::Grid;
    use std::collections::HashMap;

    let mut newton = NewtonKrylovConfig::default();
    newton.newton_tolerance = 1e-10;
    newton.max_newton_iterations = 20;
    let mut gmres = GMRESConfig::default();
    gmres.max_iterations = 200;
    gmres.relative_tolerance = 1e-12;
    gmres.absolute_tolerance = 1e-12;

    let mut coupler = MonolithicCoupler::new(newton, gmres);
    coupler.physics_coefficients.sound_speed = 1.0;

    let nx = 8;
    let dx = 1.0;
    let grid = Grid::new(nx, 3, 3, dx, dx, dx).unwrap();

    // Spatial mode p(x) = sin(pi * x / (nx - 1)) with zero initial velocity.
    let mut p = Array3::zeros((nx, 3, 3));
    for i in 0..nx {
        let val = (std::f64::consts::PI * i as f64 / (nx - 1) as f64).sin();
        for j in 0..3 {
            for k in 0..3 {
                p[[i, j, k]] = val;
            }
        }
    }
    let mut fields = HashMap::new();
    fields.insert(UnifiedFieldType::Pressure, p);

    let dt = 1.0;
    let mut center_history = Vec::with_capacity(12);
    for _ in 0..12 {
        coupler.solve_coupled_step(&mut fields, dt, &grid).unwrap();
        center_history.push(fields[&UnifiedFieldType::Pressure][[nx / 2, 1, 1]]);
    }

    // A second-order wave equation oscillates (non-monotonic turning point:
    // decreases toward the Neumann mean and then rebounds upward); pure
    // diffusion decays monotonically toward the mean with no rebound.
    let min_idx = center_history
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    assert!(
        min_idx > 0 && min_idx + 1 < center_history.len(),
        "Expected wave oscillation with interior minimum, got {center_history:?}"
    );
    assert!(
        center_history[min_idx + 1] > center_history[min_idx],
        "Expected rebound after minimum at step {min_idx}, got {center_history:?}"
    );
}
