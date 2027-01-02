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
    for (axis, (extent, stride)) in [(nx, ny * nz), (ny, nz), (nz, 1)].into_iter().enumerate() {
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
        eunomia::layout::cast_slice::<_, u32>(&packed),
        eunomia::layout::cast_slice::<_, u32>(&expected)
    );
}

/// This test must acquire a device in the PR software-Vulkan job. It
/// exercises actual buffer recreation from homogeneous to heterogeneous
/// and back, including the full medium upload entry point.
#[test]
#[ignore = "requires a GPU device for dynamic density buffer readback"]
fn staggered_density_upload_transitions() {
    use super::super::{PstdFinalFields, PstdOutputRequest, PstdRunInputs};
    use super::run::make_solver;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;

    // The run fixture has unity PML, unlike the readback-only fixture.
    let mut solver = make_solver([8, 8, 8], 4).expect("PSTD device for density update");
    let n = solver.nx * solver.ny * solver.nz;
    let c = vec![SOUND_SPEED_WATER_SIM as f32; n];
    let run = |solver: &mut super::super::GpuPstdSolver| -> PstdFinalFields {
        solver
            .run(PstdRunInputs {
                sensor_indices: &[219],
                source_indices: &[219],
                source_signals: &[0.0, 1.0, 0.0, 0.0],
                pressure_source_correction: true,
                vel_x_indices: &[],
                vel_x_signals: &[],
                velocity_drive: None,
                velocity_source_correction: false,
                output_request: PstdOutputRequest::with_final_fields(),
            })
            .expect("medium transition run")
            .final_fields
            .expect("requested final fields")
    };
    let initial = run(&mut solver);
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
    for (axis, stride) in [solver.ny * solver.nz, solver.nz, 1]
        .into_iter()
        .enumerate()
    {
        assert_eq!(packed[axis * n], 2.0 / (varying[0] + varying[stride]));
        assert_eq!(packed[(axis + 1) * n - 1], 1.0 / varying[n - 1]);
    }
    let varied = run(&mut solver);
    assert_eq!(initial.velocity_x.len(), varied.velocity_x.len());
    assert!(initial
        .velocity_x
        .iter()
        .chain(&varied.velocity_x)
        .all(|v| v.is_finite()));
    let peak = initial
        .velocity_x
        .iter()
        .fold(0.0_f32, |m, v| m.max(v.abs()));
    let difference = initial
        .velocity_x
        .iter()
        .zip(&varied.velocity_x)
        .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(peak > 0.0 && difference > 0.01 * peak);
    let zeros = vec![0.0; n];
    solver.update_medium(&c, &uniform, &zeros, &zeros, &zeros);
    assert_eq!(solver.state.medium_buffers.rho0_inv.size(), (4 * n) as u64);
    let compact: Vec<f32> = read_buffer(
        solver.state.device(),
        solver.state.queue(),
        &solver.state.medium_buffers.rho0_inv,
        n,
    );
    assert_eq!(compact, vec![1.0_f32 / 1000.0; n]);
    let restored = run(&mut solver);
    for (before, after) in [
        (&initial.pressure, &restored.pressure),
        (&initial.velocity_x, &restored.velocity_x),
        (&initial.velocity_y, &restored.velocity_y),
        (&initial.velocity_z, &restored.velocity_z),
    ] {
        assert_eq!(before.len(), after.len());
        assert!(before.iter().chain(after).all(|v| v.is_finite()));
        let peak = before.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        assert!(peak > 0.0);
        let error = before
            .iter()
            .zip(after)
            .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            error <= 1e-6 * peak,
            "restored homogeneous field error {error:e}"
        );
    }
}
