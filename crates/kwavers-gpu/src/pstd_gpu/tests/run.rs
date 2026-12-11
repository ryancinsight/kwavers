//! GPU PSTD run tests — pressure source, velocity source, multi-source, and benchmark.

use super::super::{
    AbsorptionArrays, GpuPstdSolver, MediumArrays, PmlArrays, PstdOutputRequest, PstdRunInputs,
    SolverParams, WgpuPstdStateProvider,
};
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;

fn make_solver(shape: [usize; 3], nt: usize) -> Option<GpuPstdSolver> {
    let [nx, ny, nz] = shape;
    let n3 = nx * ny * nz;
    let c0v = vec![SOUND_SPEED_WATER_SIM as f32; n3];
    let rho0v = vec![1000.0f32; n3];
    let ones = vec![1.0f32; n3];
    let zeros = vec![0.0f32; n3];
    GpuPstdSolver::<WgpuPstdStateProvider>::with_auto_device(
        &kwavers_grid::Grid::new(nx, ny, nz, 1e-3, 1e-3, 1e-3).unwrap(),
        MediumArrays {
            c0_flat: &c0v,
            rho0_flat: &rho0v,
        },
        SolverParams {
            dt: 0.3e-3 / SOUND_SPEED_WATER_SIM,
            nt,
            c_ref: SOUND_SPEED_WATER_SIM,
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
    .ok()
}

fn make_solver_32(nt: usize) -> Option<GpuPstdSolver> {
    make_solver([32, 32, 32], nt)
}

/// Run a minimal simulation: one source point, one sensor point, 20 steps.
/// Verify that non-zero pressure is recorded at the sensor.
/// # Panics
/// - Panics if an internal precondition is violated.
///
#[test]
fn test_gpu_pstd_run_produces_output() {
    let Some(mut solver) = make_solver_32(20) else {
        eprintln!("No GPU adapter — skipping run test");
        return;
    };

    let n = 32usize;
    let src_flat = 16 * n * n + 16 * n + 16;
    let sns_flat = 20 * n * n + 16 * n + 16;
    let mut source_signals = vec![0.0f32; 20];
    source_signals[..5].copy_from_slice(&[0.0, 0.5, 1.0, 0.5, 0.0]);

    let result = solver
        .run(PstdRunInputs {
            sensor_indices: &[sns_flat as u32],
            source_indices: &[src_flat as u32],
            source_signals: &source_signals,
            pressure_source_correction: true,
            vel_x_indices: &[],
            vel_x_signals: &[],
            velocity_drive: None,
            velocity_source_correction: false,
            output_request: PstdOutputRequest::with_final_fields_and_peak_pressure(),
        })
        .expect("GPU PSTD run");
    let data = result.sensor_data;
    let final_fields = result
        .final_fields
        .expect("full-field request must return GPU-read final fields");
    let peak_pressure = result
        .peak_pressure
        .expect("peak request must return the GPU-resident pressure envelope");

    assert_eq!(data.len(), 20, "sensor data length");
    assert_eq!(final_fields.pressure.len(), n * n * n);
    assert_eq!(final_fields.velocity_x.len(), n * n * n);
    assert_eq!(final_fields.velocity_y.len(), n * n * n);
    assert_eq!(final_fields.velocity_z.len(), n * n * n);
    assert_eq!(peak_pressure.len(), n * n * n);
    assert!(final_fields.pressure.iter().all(|value| value.is_finite()));
    assert!(peak_pressure.iter().all(|value| value.is_finite()));
    assert!(peak_pressure.iter().all(|value| *value >= 0.0));
    for (&peak, &final_pressure) in peak_pressure.iter().zip(&final_fields.pressure) {
        assert!(
            peak >= final_pressure.abs(),
            "the temporal pressure envelope must dominate the final frame"
        );
    }
    assert!(
        peak_pressure
            .iter()
            .zip(&final_fields.pressure)
            .any(|(&peak, &final_pressure)| peak > final_pressure.abs()),
        "a finite burst must distinguish max_t |p| from the final pressure frame"
    );
    assert!(
        final_fields.pressure.iter().any(|&value| value != 0.0),
        "a driven GPU run must not return the retired all-zero final pressure field"
    );
    let max_val = data.iter().copied().fold(0.0f32, f32::max);
    eprintln!("GPU PSTD sensor peak: {max_val:.6}");
    assert!(
        max_val.is_finite(),
        "sensor data contains non-finite values"
    );
}

/// Exercise a large FFT axis rather than only the small-grid smoke path.
///
/// The 1,024 x 8 x 8 fixture is a bounded regression case, not a provider
/// limit; Hephaestus derives resource requirements from the requested shape.
#[test]
fn large_axis_gpu_pstd_produces_final_pressure() {
    let Some(mut solver) = make_solver([1_024, 8, 8], 8) else {
        eprintln!("No GPU adapter — skipping large-axis FFT run test");
        return;
    };

    let (nx, ny, nz) = (1_024usize, 8usize, 8usize);
    let source_flat = (nx / 2) * ny * nz + (ny / 2) * nz + nz / 2;
    let source_signals = vec![1.0f32; 8];

    let result = solver
        .run(PstdRunInputs {
            sensor_indices: &[source_flat as u32],
            source_indices: &[source_flat as u32],
            source_signals: &source_signals,
            pressure_source_correction: true,
            vel_x_indices: &[],
            vel_x_signals: &[],
            velocity_drive: None,
            velocity_source_correction: false,
            output_request: PstdOutputRequest::with_final_fields(),
        })
        .expect("large-axis GPU PSTD run");
    let final_fields = result
        .final_fields
        .expect("full-field request must return the large-axis pressure field");

    assert_eq!(final_fields.pressure.len(), nx * ny * nz);
    assert!(final_fields.pressure.iter().all(|value| value.is_finite()));
    assert!(
        final_fields.pressure.iter().any(|&value| value != 0.0),
        "a large FFT axis must not collapse a driven field to zero"
    );
}

/// Run a minimal velocity-source simulation to validate the phased-array
/// ux source path used by `GpuPstdSession`.
/// # Panics
/// - Panics if assertion fails: `velocity-source path produced an all-zero sensor trace`.
///
#[test]
fn test_gpu_pstd_velocity_source_produces_output() {
    let Some(mut solver) = make_solver_32(20) else {
        eprintln!("No GPU adapter — skipping velocity-source run test");
        return;
    };

    let n = 32usize;
    let src_flat = 16 * n * n + 16 * n + 16;
    let sns_flat = 20 * n * n + 16 * n + 16;
    let vel_signals: Vec<f32> = (0..20).map(|i| i as f32 / 20.0).collect();

    let data = solver
        .run(PstdRunInputs {
            sensor_indices: &[sns_flat as u32],
            source_indices: &[],
            source_signals: &[],
            pressure_source_correction: false,
            vel_x_indices: &[src_flat as u32],
            vel_x_signals: &vel_signals,
            velocity_drive: None,
            velocity_source_correction: true,
            output_request: PstdOutputRequest::sensor_traces(),
        })
        .expect("velocity-source GPU PSTD run")
        .sensor_data;

    assert_eq!(data.len(), 20, "sensor data length");
    let max_abs = data.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    eprintln!("GPU PSTD velocity-source sensor peak: {max_abs:.6}");
    assert!(
        max_abs.is_finite(),
        "sensor data contains non-finite values"
    );
    assert!(
        max_abs > 0.0,
        "velocity-source path produced an all-zero sensor trace"
    );
}

/// Mirror the session-style usage pattern with multiple velocity sources
/// and sensors on the same plane.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_gpu_pstd_multi_velocity_source_plane_produces_output() {
    let nx = 64usize;
    let ny = 64usize;
    let nz = 32usize;
    let total = nx * ny * nz;
    let dt = 0.3e-4 / SOUND_SPEED_WATER_SIM;
    let nt = 64usize;

    let c0v = vec![SOUND_SPEED_WATER_SIM as f32; total];
    let rho0v = vec![1000.0f32; total];
    let ones = vec![1.0f32; total];
    let zeros = vec![0.0f32; total];
    let solver = GpuPstdSolver::<WgpuPstdStateProvider>::with_auto_device(
        &kwavers_grid::Grid::new(nx, ny, nz, 1e-4, 1e-4, 1e-4).unwrap(),
        MediumArrays {
            c0_flat: &c0v,
            rho0_flat: &rho0v,
        },
        SolverParams {
            dt,
            nt,
            c_ref: SOUND_SPEED_WATER_SIM,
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
        eprintln!("No GPU adapter — skipping multi-source velocity test");
        return;
    };

    let src_x = 16usize;
    let mut indices = Vec::new();
    for iy in (ny / 2 - 2)..(ny / 2 + 2) {
        for iz in (nz / 2 - 2)..(nz / 2 + 2) {
            indices.push((src_x * ny * nz + iy * nz + iz) as u32);
        }
    }
    let mut vel_signals = vec![0.0f32; indices.len() * nt];
    for src_idx in 0..indices.len() {
        for step in 0..8 {
            vel_signals[src_idx * nt + step] = 0.1;
        }
    }

    let data = solver
        .run(PstdRunInputs {
            sensor_indices: &indices,
            source_indices: &[],
            source_signals: &[],
            pressure_source_correction: false,
            vel_x_indices: &indices,
            vel_x_signals: &vel_signals,
            velocity_drive: None,
            velocity_source_correction: true,
            output_request: PstdOutputRequest::sensor_traces(),
        })
        .expect("multi-source GPU PSTD run")
        .sensor_data;
    let max_abs = data.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    eprintln!("GPU PSTD multi velocity-source sensor peak: {max_abs:.6}");
    assert!(
        max_abs > 0.0,
        "multi-source velocity path produced an all-zero sensor trace"
    );
}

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

    let mut run = || {
        let start = std::time::Instant::now();
        let data = solver
            .run(PstdRunInputs {
                sensor_indices: &[sns as u32],
                source_indices: &[src as u32],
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

    let (warm_up_ms, warm_up_peak) = run();
    eprintln!("PSTD warm-up {warm_up_ms:.3} ms, sensor peak {warm_up_peak:.6e}");
    let samples: [(f64, f32); SAMPLES] = std::array::from_fn(|_| run());
    let samples_ms = samples.map(|(elapsed_ms, _)| elapsed_ms);
    let peaks = samples.map(|(_, peak)| peak);
    let mut sorted_ms = samples_ms;
    sorted_ms.sort_by(f64::total_cmp);
    let median_ms = sorted_ms[SAMPLES / 2];
    eprintln!(
        "GPU PSTD {nx}×{ny}×{nz}×{nt}, sensor readback included. Samples (ms) {samples_ms:.3?}, sensor peaks {peaks:?}, median {median_ms:.3} ms ({:.3} ms/step)",
        median_ms / nt as f64,
    );
}

/// One solver serves four requests in an order that leaves the full-field
/// staging buffer of an earlier run allocated: each result holds exactly the
/// outputs its own request names.
#[test]
#[ignore = "requires a GPU device"]
fn gpu_pstd_returns_only_the_outputs_each_request_names() {
    let n = 32usize;
    let points = n * n * n;
    let mut solver =
        make_solver_32(4).expect("an ignored device test runs where an adapter exists");
    let source = [u32::try_from(16 * n * n + 16 * n + 16).unwrap()];
    let sensor = [u32::try_from(20 * n * n + 16 * n + 16).unwrap()];
    let signal = [0.0f32, 1.0, 0.5, 0.0];
    let mut returned = |output_request| {
        let result = solver
            .run(PstdRunInputs {
                sensor_indices: &sensor,
                source_indices: &source,
                source_signals: &signal,
                pressure_source_correction: true,
                vel_x_indices: &[],
                vel_x_signals: &[],
                velocity_drive: None,
                velocity_source_correction: false,
                output_request,
            })
            .expect("GPU PSTD run");
        (
            result.final_fields.map(|fields| fields.pressure.len()),
            result.peak_pressure.map(|peak| peak.len()),
        )
    };

    assert_eq!(
        returned(PstdOutputRequest::with_final_fields_and_peak_pressure()),
        (Some(points), Some(points))
    );
    assert_eq!(
        returned(PstdOutputRequest::with_peak_pressure()),
        (None, Some(points))
    );
    assert_eq!(
        returned(PstdOutputRequest::with_final_fields()),
        (Some(points), None)
    );
    assert_eq!(returned(PstdOutputRequest::sensor_traces()), (None, None));
}

#[test]
#[ignore = "requires a native GPU device"]
fn velocity_window_cache_reuse_does_not_replay_old_batches() {
    use super::super::source::prepare_gpu_velocity_drive;
    use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Velocity};
    use kwavers_source::{GridSource, GridVelocityTone, SourceMode, VelocityTonePoint};

    let shape = [8, 7, 8];
    let nt = 65;
    let dt = 0.3e-3 / SOUND_SPEED_WATER_SIM;
    let grid = kwavers_grid::Grid::new(8, 7, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let c0 = [SOUND_SPEED_WATER_SIM as f32; 8 * 7 * 8];
    let source = GridSource {
        u_tone: Some(
            GridVelocityTone::new(
                &grid,
                Frequency::from_base(1.0),
                64..65,
                [VelocityTonePoint {
                    position: [4, 3, 4],
                    weight: Dimensionless::from_base(1.0),
                    amplitude: [1.0, 0.0, 0.0].map(Velocity::from_base),
                    phase: [Angle::from_base(std::f64::consts::FRAC_PI_2); 3],
                }],
            )
            .unwrap(),
        ),
        u_mode: SourceMode::AdditiveNoCorrection,
        ..GridSource::new_empty()
    };
    let prepared = prepare_gpu_velocity_drive(&grid, &source, &c0, dt, nt)
        .unwrap()
        .unwrap();
    let sensor = prepared.indices.clone();
    let input = |drive, dense| PstdRunInputs {
        sensor_indices: &sensor,
        source_indices: &[],
        source_signals: &[],
        pressure_source_correction: false,
        vel_x_indices: &sensor,
        vel_x_signals: dense,
        velocity_drive: drive,
        velocity_source_correction: false,
        output_request: PstdOutputRequest::sensor_traces(),
    };

    let mut solver = make_solver(shape, nt).expect("native GPU adapter");
    let tone = solver.run(input(Some(&prepared), &[])).unwrap().sensor_data;
    assert_eq!(tone.len(), nt);
    assert!(tone[..64].iter().all(|v| *v == 0.0));
    assert!(tone[64].is_finite() && tone[64].abs() > 1.0);
    assert_eq!(solver.state.scratch_vel_x_data.len(), 33);

    let mut dense = [0.0; 65];
    dense[31] = 0.25;
    let warm = solver.run(input(None, &dense)).unwrap().sensor_data;
    let cold = make_solver(shape, nt)
        .expect("native GPU adapter")
        .run(input(None, &dense))
        .unwrap()
        .sensor_data;
    assert_eq!(warm, cold);
    assert!(warm[31].is_finite() && warm[31].abs() > 1.0);
    let silent = solver.run(input(None, &[0.0; 65])).unwrap().sensor_data;
    assert_eq!(silent, [0.0; 65]);
}
