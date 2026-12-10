//! GPU PSTD versus CPU PSTD differential test: finite x-velocity burst.
//!
//! The case injects one identical finite x-velocity burst into both providers
//! and compares the same per-step sensor trace. Both providers route the
//! burst through the one shared `2·c₀·Δt/Δx` quotient, so the traces agree
//! directly, with no normalisation. The shared harness lives in
//! `parity/harness.rs`; the pressure-burst cases live in `pstd_parity.rs`.

#![cfg(feature = "gpu")]

// The velocity case exercises the trace-comparison subset of the shared
// harness; the field-comparison helpers serve the pressure target alone.
#[allow(dead_code)]
#[path = "parity/harness.rs"]
mod harness;

use harness::{max_rel_err, run_cpu_gpu_traces, LOSSLESS};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_source::{GridSource, SourceMode};
use leto::Array3;

/// Construct the shared finite x-velocity burst used by both PSTD providers.
///
/// The `[3, 1, nt]` signal carries the pulse on the ux row only: the CPU
/// injects all three rows (ux/uy/uz) while the GPU path carries ux, so a
/// uy/uz-silent signal is what both providers must agree on.
fn point_velocity_burst(shape: [usize; 3], nt: usize, source: [usize; 3]) -> GridSource {
    let mut u_mask = Array3::<f64>::zeros(shape);
    u_mask[[source[0], source[1], source[2]]] = 1.0;
    let mut u_signal = Array3::<f64>::zeros((3, 1, nt));
    u_signal[[0, 0, 1]] = 1.0;
    GridSource {
        u_mask: Some(u_mask),
        u_signal: Some(u_signal),
        u_mode: SourceMode::AdditiveNoCorrection,
        ..GridSource::new_empty()
    }
}

/// Velocity sources reach both providers through the one shared
/// `2·c₀·Δt/Δx` quotient: the sensor traces agree directly, with no
/// normalisation, at CFL 0.2 and at CFL 0.3.
#[test]
#[ignore = "requires a GPU device; run on the scheduled self-hosted GPU parity job"]
fn pstd_cpu_gpu_parity_velocity_source() {
    let shape = [8, 8, 8];
    let nt = 4;
    let dx = 1.0e-3;
    let c0 = 1_500.0;
    let rho0 = 1_000.0;
    let grid = Grid::new(shape[0], shape[1], shape[2], dx, dx, dx).expect("valid grid");
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);
    let source = [3, 4, 4];
    let grid_source = point_velocity_burst(shape, nt, source);
    for cfl in [0.2, 0.3] {
        let dt = cfl * dx / c0;
        let (cpu, gpu) = run_cpu_gpu_traces(&grid, &medium, &grid_source, source, nt, dt, LOSSLESS);
        let trace_error = max_rel_err(&cpu, &gpu);
        assert!(
            trace_error < 1e-3,
            "velocity-source GPU/CPU mismatch at CFL {cfl}: trace={trace_error:.2e}"
        );
    }
}

/// Two distinct finite drives equal the superposition of independent
/// single-point runs in a linear medium. This catches bad source-row order
/// and missing signed weights without inspecting the GPU schedule.
#[test]
#[ignore = "requires a native GPU device"]
fn weighted_velocity_source_superposes_on_both_sides_of_a_batch_boundary() {
    use harness::run_cpu_pstd;

    let shape = [8, 7, 8];
    let nt = 35;
    let dx = 1e-3;
    let c0 = 1500.0;
    let dt = 0.2 * dx / c0;
    let grid = Grid::new(shape[0], shape[1], shape[2], dx, dx, dx).unwrap();
    let mut medium = HomogeneousMedium::new(1000.0, c0, 0.0, 0.0, &grid);
    medium.set_acoustic_properties(0.0, 1.0, 0.0).unwrap();
    let a = [5, 2, 2];
    let b = [2, 2, 5];
    let mut mask = Array3::<f64>::zeros(shape);
    mask[a] = 0.25;
    mask[b] = -0.5;
    let mut rows = Array3::<f64>::zeros([3, 2, nt]);
    rows[[0, 0, 30]] = 2.0;
    rows[[0, 0, 32]] = -1.0;
    rows[[0, 1, 31]] = 3.0;
    rows[[0, 1, 33]] = 1.0;
    let combined = GridSource {
        u_mask: Some(mask),
        u_signal: Some(rows),
        u_mode: SourceMode::AdditiveNoCorrection,
        ..GridSource::new_empty()
    };
    let single = |point, samples: [(usize, f64); 2]| {
        let mut source = point_velocity_burst(shape, nt, point);
        let data = source.u_signal.as_mut().unwrap();
        data[[0, 0, 1]] = 0.0;
        for (step, value) in samples {
            data[[0, 0, step]] = value;
        }
        source
    };
    let at_a = single(a, [(30, 0.5), (32, -0.25)]);
    let at_b = single(b, [(31, -1.5), (33, -0.5)]);
    for sensor in [a, b] {
        let trace_a = run_cpu_pstd(&grid, &medium, &at_a, sensor, nt, dt, LOSSLESS).trace;
        let trace_b = run_cpu_pstd(&grid, &medium, &at_b, sensor, nt, dt, LOSSLESS).trace;
        assert_eq!((trace_a.len(), trace_b.len()), (nt, nt));
        let expected: Vec<_> = trace_a.iter().zip(trace_b).map(|(a, b)| a + b).collect();
        assert!(expected.iter().all(|v| v.is_finite()));
        assert!(expected[30..].iter().any(|v| v.abs() > 100.0));
        let (cpu, gpu) = run_cpu_gpu_traces(&grid, &medium, &combined, sensor, nt, dt, LOSSLESS);
        assert_eq!((cpu.len(), gpu.len()), (nt, nt));
        assert!(cpu.iter().chain(&gpu).all(|v| v.is_finite()));
        assert!(max_rel_err(&expected, &cpu) < 1e-12);
        assert!(max_rel_err(&expected, &gpu) < 1e-3);
    }
}

/// A procedural tone and a separately sampled dense reference produce the
/// same received wave even when a nonzero sample begins or ends in a batch.
#[test]
#[ignore = "requires a native GPU device"]
fn coordinate_keyed_tone_streams_across_a_native_gpu_batch() {
    use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Velocity};
    use kwavers_source::{GridVelocityTone, VelocityTonePoint};
    use std::f64::consts::TAU;

    let shape = [8, 7, 8];
    let nt = 67;
    let dx = 0.001;
    let dt = 0.2 * dx / 1500.0;
    let frequency = 250_000.0;
    let grid = Grid::new(shape[0], shape[1], shape[2], dx, dx, dx).unwrap();
    let mut medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    medium.set_acoustic_properties(0.0, 1.0, 0.0).unwrap();
    let position = [[5, 2, 2], [2, 2, 5]];
    let weight = [0.25, -0.5];
    let amplitude = [0.75, 0.3];
    let phase = [-0.2, 1.5];
    let active = 29..65;
    let data = [1, 0].map(|row| VelocityTonePoint {
        position: position[row],
        weight: Dimensionless::from_base(weight[row]),
        amplitude: [amplitude[row], 0.0, 0.0].map(Velocity::from_base),
        phase: [Angle::from_base(phase[row]); 3],
    });
    let tone = GridSource {
        u_tone: Some(
            GridVelocityTone::new(&grid, Frequency::from_base(frequency), active.clone(), data)
                .unwrap(),
        ),
        u_mode: SourceMode::AdditiveNoCorrection,
        ..GridSource::new_empty()
    };
    let mut mask = Array3::<f64>::zeros(shape);
    let mut signal = Array3::<f64>::zeros([3, 2, nt]);
    for row in 0..2 {
        mask[position[row]] = weight[row];
        for step in active.clone() {
            signal[[0, row, step]] =
                amplitude[row] * (TAU * frequency * (step as f64 * dt) + phase[row]).sin();
        }
    }
    let dense = GridSource {
        u_mask: Some(mask),
        u_signal: Some(signal),
        u_mode: SourceMode::AdditiveNoCorrection,
        ..GridSource::new_empty()
    };
    for sensor in position {
        let expected =
            harness::run_cpu_pstd(&grid, &medium, &dense, sensor, nt, dt, LOSSLESS).trace;
        let (cpu, gpu) = run_cpu_gpu_traces(&grid, &medium, &tone, sensor, nt, dt, LOSSLESS);
        assert_eq!([expected.len(), cpu.len(), gpu.len()], [nt; 3]);
        assert!(expected
            .iter()
            .chain(&cpu)
            .chain(&gpu)
            .all(|v| v.is_finite()));
        assert!(expected[..29].iter().all(|v| *v == 0.0));
        assert!(expected[64..].iter().any(|v| v.abs() > 100.0));
        let cpu_error = max_rel_err(&expected, &cpu);
        let gpu_error = max_rel_err(&expected, &gpu);
        assert!(
            cpu_error < 1e-12,
            "CPU tone error {cpu_error:e} at {sensor:?}"
        );
        assert!(
            gpu_error < 1e-3,
            "GPU tone error {gpu_error:e} at {sensor:?}"
        );
    }
}
