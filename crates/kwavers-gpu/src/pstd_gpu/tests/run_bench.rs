//! GPU PSTD benchmark: steps/second for a 256×128×128 grid.

use super::super::{
    AbsorptionArrays, GpuPstdSolver, MediumArrays, PmlArrays, PstdOutputRequest, PstdRunInputs,
    SolverParams, WgpuPstdStateProvider,
};
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;

/// Benchmark: measure GPU PSTD steps/second for a 256×128×128 grid.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn bench_gpu_pstd_bmode_grid() {
    let nx = 256usize;
    let ny = 128usize;
    let nz = 128usize;
    let dx = 1.48e-4_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let dt = 0.3 * dx / c0;
    let nt = 50;
    let total = nx * ny * nz;

    let c0v = vec![c0 as f32; total];
    let rho0v = vec![1000.0f32; total];
    let ones = vec![1.0f32; total];
    let zeros = vec![0.0f32; total];
    let solver = GpuPstdSolver::<WgpuPstdStateProvider>::with_auto_device(
        &kwavers_grid::Grid::new(nx, ny, nz, dx, dx, dx).unwrap(),
        MediumArrays {
            c0_flat: &c0v,
            rho0_flat: &rho0v,
        },
        SolverParams {
            dt,
            nt,
            c_ref: c0,
            nonlinear: false,
            absorbing: false,
        },
        PmlArrays {
            x: &ones,
            y: &ones,
            z: &ones,
            sgx: &ones,
            sgy: &ones,
            sgz: &ones,
        },
        AbsorptionArrays {
            bon_a_flat: &zeros,
            nabla1: &zeros,
            nabla2: &zeros,
            tau: &zeros,
            eta: &zeros,
        },
    );

    let Some(mut solver) = solver.ok() else {
        eprintln!("No GPU adapter — skipping benchmark");
        return;
    };

    let sns = (nx / 2) * ny * nz + (ny / 2) * nz + (nz / 2);
    let src = (nx / 4) * ny * nz + (ny / 2) * nz + (nz / 2);
    let sigs: Vec<f32> = (0..nt).map(|i| (i as f32 / nt as f32).sin()).collect();

    let t0 = std::time::Instant::now();
    let data = solver
        .run(PstdRunInputs {
            sensor_indices: &[u32::try_from(sns).unwrap()],
            source_indices: &[u32::try_from(src).unwrap()],
            source_signals: &sigs,
            pressure_source_correction: true,
            vel_x_indices: &[],
            vel_x_signals: &[],
            velocity_drive: None,
            velocity_source_correction: false,
            output_request: PstdOutputRequest::sensor_traces(),
        })
        .expect("B-mode grid GPU PSTD run")
        .sensor_data;
    let elapsed = t0.elapsed();

    let ms_per_step = elapsed.as_secs_f64() * 1000.0 / nt as f64;
    let steps_per_sec = nt as f64 / elapsed.as_secs_f64();
    eprintln!(
        "GPU PSTD 256×128×128: {nt} steps in {:.1}ms total = {:.2}ms/step = {:.1} steps/sec",
        elapsed.as_millis(),
        ms_per_step,
        steps_per_sec
    );
    let sensor_dl_ms = 45.0_f64;
    let compute_ms_per_step = (elapsed.as_secs_f64() * 1000.0 - sensor_dl_ms) / nt as f64;
    let scan_line_ms = 1586.0 * compute_ms_per_step + sensor_dl_ms;
    eprintln!(
        "Estimated B-mode scan line (1586 steps): {:.1}s",
        scan_line_ms / 1000.0
    );
    assert!(!data.is_empty());
}
