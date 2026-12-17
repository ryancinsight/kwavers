//! Medium variable update and source-correction tests.

use super::fixtures::{make_small_test_solver, read_buffer};

/// Regression guard: variable-only medium updates must preserve static
/// absorption/nonlinearity buffers, and source-kappa disablement must write
/// a resident unity buffer rather than a fresh allocation.
/// # Panics
/// - Panics if `non-empty c0`.
/// - Panics if `non-empty rho`.
///
#[test]
fn test_medium_variable_update_preserves_static_buffers_and_disables_source_correction() {
    let Some(mut solver) = make_small_test_solver() else {
        return;
    };

    let total = solver.nx * solver.ny * solver.nz;
    let new_c0: Vec<f32> = (0..total).map(|i| 1450.0f32 + i as f32 * 0.5).collect();
    let new_rho: Vec<f32> = (0..total).map(|i| 980.0f32 + i as f32 * 0.25).collect();
    solver.update_medium_variable(&new_c0, &new_rho);
    solver.disable_source_correction();

    let c0_sq: Vec<f32> = read_buffer(
        solver.state.device(),
        solver.state.queue(),
        &solver.state.medium_buffers.c0_sq,
        total,
    );
    let rho0: Vec<f32> = read_buffer(
        solver.state.device(),
        solver.state.queue(),
        &solver.state.medium_buffers.rho0,
        total,
    );
    let rho0_inv: Vec<f32> = read_buffer(
        solver.state.device(),
        solver.state.queue(),
        &solver.state.medium_buffers.rho0_inv,
        3 * total,
    );
    let bon_a: Vec<f32> = read_buffer(
        solver.state.device(),
        solver.state.queue(),
        &solver.state.medium_buffers.bon_a,
        total,
    );
    let source_kappa: Vec<f32> = read_buffer(
        solver.state.device(),
        solver.state.queue(),
        &solver.state.medium_buffers.source_kappa,
        total,
    );

    let first_idx = 0usize;
    let last_idx = total - 1;
    let first_c0 = new_c0[0] as f64;
    let last_c0 = *new_c0.last().expect("non-empty c0") as f64;
    let first_rho = new_rho[0] as f64;
    let last_rho = *new_rho.last().expect("non-empty rho") as f64;

    assert!((c0_sq[first_idx] as f64 - first_c0 * first_c0).abs() < 1e-3);
    assert!((c0_sq[last_idx] as f64 - last_c0 * last_c0).abs() < 1e-3);
    assert!((rho0[first_idx] as f64 - first_rho).abs() < 1e-6);
    assert!((rho0[last_idx] as f64 - last_rho).abs() < 1e-6);
    // Independent flat-index oracle, including all terminal faces.
    let [nx, ny, nz] = [solver.nx, solver.ny, solver.nz];
    for (axis, (extent, stride)) in [(nx, ny * nz), (ny, nz), (nz, 1)]
        .into_iter()
        .enumerate()
    {
        for idx in 0..total {
            let next = if (idx / stride) % extent == extent - 1 {
                idx
            } else {
                idx + stride
            };
            let expected = (2.0 / (f64::from(new_rho[idx]) + f64::from(new_rho[next]))) as f32;
            assert_eq!(rho0_inv[axis * total + idx], expected);
        }
    }
    let bon_a_expected = 0.375_f32;
    let unity_expected = 1.0_f32;
    let tol = 1e-6_f32;
    assert!(bon_a.iter().all(|&v| (v - bon_a_expected).abs() < tol));
    assert!(source_kappa
        .iter()
        .all(|&v| (v - unity_expected).abs() < tol));
}

#[test]
#[ignore = "requires a GPU device for packed resource readback"]
fn absorption_update_uploads_each_tau_eta_pair_bit_for_bit() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    );
    let (mut solver, tau, eta) = tracing::info_span!("arrange").in_scope(|| {
        let solver = make_small_test_solver().expect("PSTD device for absorption update");
        let count = solver.nx * solver.ny * solver.nz;
        let tau: Vec<_> = (0..count).map(|i| -0.125 * (i as f32 + 1.0)).collect();
        let eta: Vec<_> = (0..count).map(|i| 0.5 - 0.03125 * i as f32).collect();
        (solver, tau, eta)
    });
    let packed: Vec<[f32; 2]> = tracing::info_span!("act").in_scope(|| {
        let count = tau.len();
        solver.update_medium(
            &vec![1_490.0_f32; count],
            &vec![1_023.0_f32; count],
            &vec![0.375_f32; count],
            &tau,
            &eta,
        );
        read_buffer(
            solver.state.device(),
            solver.state.queue(),
            &solver.state.absorption_buffers.coefficients,
            count,
        )
    });
    let _assert = tracing::info_span!("assert").entered();
    let expected: Vec<_> = tau
        .iter()
        .zip(&eta)
        .map(|(&tau, &eta)| [tau, eta])
        .collect();
    assert_eq!(
        bytemuck::cast_slice::<_, u32>(&packed),
        bytemuck::cast_slice::<_, u32>(&expected)
    );
}

/// This test must acquire a device in the PR software-Vulkan job. It
/// exercises actual buffer recreation from homogeneous to heterogeneous
/// and back, including the full medium upload entry point.
#[test]
#[ignore = "requires a GPU device for dynamic density buffer readback"]
fn staggered_density_upload_transitions() {
    let mut solver = make_small_test_solver().expect("PSTD device for density update");
    let n = solver.nx * solver.ny * solver.nz;
    let c = vec![1500.0_f32; n];
    let uniform = vec![1000.0_f32; n];
    assert_eq!(solver.state.medium_buffers.rho0_inv.size(), (4 * n) as u64);
    let varying: Vec<_> = (0..n).map(|i| 1000.0 + i as f32).collect();
    solver.update_medium_variable(&c, &varying);
    assert_eq!(solver.state.medium_buffers.rho0_inv.size(), (12 * n) as u64);
    let packed: Vec<f32> = read_buffer(
        solver.state.device(),
        solver.state.queue(),
        &solver.state.medium_buffers.rho0_inv,
        3 * n,
    );
    for (axis, stride) in [solver.ny * solver.nz, solver.nz, 1].into_iter().enumerate() {
        assert_eq!(packed[axis * n], 2.0 / (varying[0] + varying[stride]));
        assert_eq!(packed[(axis + 1) * n - 1], 1.0 / varying[n - 1]);
    }
    solver.update_medium(&c, &uniform, &vec![0.0; n], &vec![0.0; n], &vec![0.0; n]);
    assert_eq!(solver.state.medium_buffers.rho0_inv.size(), (4 * n) as u64);
    let compact: Vec<f32> = read_buffer(
        solver.state.device(),
        solver.state.queue(),
        &solver.state.medium_buffers.rho0_inv,
        n,
    );
    assert_eq!(compact, vec![1.0_f32 / 1000.0; n]);
}
