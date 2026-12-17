//! Warmed GPU PSTD benchmark for a 256×128×128 grid.

use super::super::{
    AbsorptionArrays, GpuPstdSolver, MediumArrays, PmlArrays, PstdOutputRequest, PstdRunInputs,
    SolverParams, WgpuPstdStateProvider,
};
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;

/// Measure warmed GPU PSTD time, including sensor readback, on a 256×128×128 grid.
/// # Panics
/// - Panics if a hardware adapter is unavailable or any run returns an invalid trace.
#[test]
#[ignore = "requires a hardware GPU and a dedicated timing run"]
fn bench_gpu_pstd_bmode_grid() {
    const SAMPLES: usize = 5;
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
    let mut solver = GpuPstdSolver::<WgpuPstdStateProvider>::with_auto_device(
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
    )
    .expect("PSTD timing requires an adapter that can run the 256×128×128 grid");
    let adapter = solver
        .state
        .context
        .hephaestus_device()
        .adapter_info()
        .expect("PSTD timing requires adapter metadata");
    assert!(
        matches!(
            adapter.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        ),
        "PSTD timing requires a hardware GPU, acquired {adapter:?}"
    );
    eprintln!(
        "PSTD timing adapter {:?}, {:?}, PCI {:#06x}:{:#06x}, driver {:?} {:?}",
        adapter.name,
        adapter.backend,
        adapter.vendor,
        adapter.device,
        adapter.driver,
        adapter.driver_info
    );

    let sns = (nx / 2) * ny * nz + (ny / 2) * nz + (nz / 2);
    let src = (nx / 4) * ny * nz + (ny / 2) * nz + (nz / 2);
    let sigs: Vec<f32> = (0..nt).map(|i| (i as f32 / nt as f32).sin()).collect();

    let run = |solver: &mut GpuPstdSolver| {
        let start = std::time::Instant::now();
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
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(data.len(), nt);
        assert!(data.iter().all(|value| value.is_finite()));
        let peak = data.iter().map(|value| value.abs()).fold(0.0, f32::max);
        assert!(peak > 0.0, "PSTD timing requires a nonzero sensor trace");
        (elapsed_ms, peak)
    };

    for (label, density) in [
        ("uniform", rho0v),
        (
            "heterogeneous",
            (0..total)
                .map(|i| {
                    if i / (ny * nz) < nx / 2 {
                        1000.0
                    } else {
                        1200.0
                    }
                })
                .collect(),
        ),
    ] {
        let upload_start = std::time::Instant::now();
        solver.update_medium_variable(&c0v, &density);
        let upload_ms = upload_start.elapsed().as_secs_f64() * 1000.0;
        let (warm_up_ms, warm_up_peak) = run(&mut solver);
        eprintln!(
            "{label}: upload preparation/queue {upload_ms:.3} ms, warm-up {warm_up_ms:.3} ms, peak {warm_up_peak:.6e}, inverse-density bytes {}",
            solver.state.medium_buffers.rho0_inv.size(),
        );
        let samples: [(f64, f32); SAMPLES] = std::array::from_fn(|_| run(&mut solver));
        let samples_ms = samples.map(|(elapsed_ms, _)| elapsed_ms);
        let peaks = samples.map(|(_, peak)| peak);
        let mut sorted_ms = samples_ms;
        sorted_ms.sort_by(f64::total_cmp);
        let median_ms = sorted_ms[SAMPLES / 2];
        eprintln!(
            "{label} GPU PSTD {nx}×{ny}×{nz}×{nt}, sensor readback included. Samples (ms) {samples_ms:.3?}, sensor peaks {peaks:?}, median {median_ms:.3} ms ({:.3} ms/step)",
            median_ms / nt as f64,
        );
    }
}
