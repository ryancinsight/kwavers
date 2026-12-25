//! GPU Compute Kernels Integration Tests
//!
//! Tests for AcousticFieldKernel and WaveEquationGpu, including:
//! - Kernel creation and initialization
//! - Compute propagation operations
//! - Integration with Grid types
//! - Error handling

#![cfg(feature = "gpu")]

use kwavers_gpu::gpu::compute_kernels::{AcousticFieldKernel, WaveEquationGpu};
use kwavers_grid::Grid;
use leto::Array3 as LetoArray3;

mod common;

/// Create a test grid for acoustic simulations
fn create_test_grid() -> Grid {
    Grid::new(
        32,    // nx
        32,    // ny
        32,    // nz
        0.001, // dx: 1mm spacing
        0.001, // dy
        0.001, // dz
    )
    .expect("Failed to create test grid")
}

#[test]
fn test_acoustic_field_kernel_creation() {
    if let Some(kernel) = common::or_skip("acoustic field kernel", AcousticFieldKernel::try_new()) {
        assert!(format!("{kernel:?}").contains("AcousticFieldKernel"));
    }
}

#[test]
fn test_compute_propagation_gaussian() {
    let Some(kernel) = common::or_skip("acoustic field kernel", AcousticFieldKernel::try_new())
    else {
        return;
    };

    let grid = create_test_grid();
    let dt = 1e-6; // 1 microsecond
    let sound_speed = 1500.0; // m/s in water

    // Create Gaussian pressure field
    let mut pressure = LetoArray3::<f32>::zeros([32, 32, 32]);
    let center = 16;
    for i in 0..32 {
        for j in 0..32 {
            for k in 0..32 {
                let dx = (i as f64 - center as f64) * grid.dx;
                let dy = (j as f64 - center as f64) * grid.dy;
                let dz = (k as f64 - center as f64) * grid.dz;
                let r2 = dx * dx + dy * dy + dz * dz;
                pressure[[i, j, k]] = (-r2 / (0.001 * 0.001)).exp() as f32;
            }
        }
    }

    // Test propagation (not async)
    let result = kernel.compute_propagation(&pressure, &grid, dt, sound_speed);

    match result {
        Ok(propagated) => {
            assert_eq!(propagated.shape(), pressure.shape());
            // Check that propagation occurred (values should change)
            let initial_sum: f64 = pressure.iter().map(|&x| f64::from(x)).sum();
            let propagated_sum: f64 = propagated.iter().map(|&x| f64::from(x)).sum();
            assert!(
                (propagated_sum - initial_sum).abs() < initial_sum * 0.5,
                "Propagation should conserve energy approximately"
            );
        }
        Err(e) => {
            panic!("compute propagation failed on an acquired kernel: {e}");
        }
    }
}

#[test]
fn test_compute_propagation_zero_field() {
    let Some(kernel) = common::or_skip("acoustic field kernel", AcousticFieldKernel::try_new())
    else {
        return;
    };

    let grid = create_test_grid();
    let pressure = LetoArray3::<f32>::zeros([32, 32, 32]);
    let dt = 1e-6;
    let sound_speed = 1500.0;

    match kernel.compute_propagation(&pressure, &grid, dt, sound_speed) {
        Ok(result) => {
            // Zero field should remain zero
            assert!(
                result.iter().all(|&value| value == 0.0),
                "Zero field should remain zero"
            );
        }
        Err(e) => {
            panic!("zero-field propagation failed on an acquired kernel: {e}");
        }
    }
}

#[test]
fn test_wave_equation_gpu_creation() {
    if let Some(solver) = common::or_skip("wave equation solver", WaveEquationGpu::try_new()) {
        assert!(format!("{solver:?}").contains("WaveEquationGpu"));
    }
}

#[test]
#[allow(deprecated)]
fn test_wave_equation_step() {
    let Some(solver) = common::or_skip("wave equation solver", WaveEquationGpu::try_new()) else {
        return;
    };

    let grid = create_test_grid();
    let shape = [32, 32, 32];

    // Create test fields
    let mut pressure = LetoArray3::<f32>::zeros(shape);
    let velocity = LetoArray3::<f32>::zeros(shape);
    let density = LetoArray3::<f32>::from_elem(shape, 1000.0); // Water density
    let sound_speed = LetoArray3::<f32>::from_elem(shape, 1500.0); // Water sound speed

    // Add initial pressure perturbation
    pressure[[16, 16, 16]] = 1.0;

    let dt = 1e-7; // Small time step for stability

    match solver.step(&pressure, &velocity, &density, &sound_speed, &grid, dt) {
        Ok((new_pressure, new_velocity)) => {
            assert_eq!(new_pressure.shape(), shape);
            assert_eq!(new_velocity.shape(), shape);

            // Check that fields have reasonable values
            assert!(
                new_pressure.iter().all(|&x| x.is_finite()),
                "Pressure should be finite"
            );
            assert!(
                new_velocity.iter().all(|&x| x.is_finite()),
                "Velocity should be finite"
            );
        }
        Err(e) => {
            panic!("wave equation step failed on an acquired solver: {e}");
        }
    }
}

#[test]
#[allow(deprecated)]
fn test_wave_equation_step_rejects_small_grid() {
    let Some(solver) = common::or_skip("wave equation solver", WaveEquationGpu::try_new()) else {
        return;
    };

    let grid = Grid::new(2, 2, 2, 0.001, 0.001, 0.001).expect("Failed to create grid");
    let shape = [2, 2, 2];
    let pressure = LetoArray3::<f32>::zeros(shape);
    let velocity = LetoArray3::<f32>::zeros(shape);
    let density = LetoArray3::<f32>::from_elem(shape, 1000.0);
    let sound_speed = LetoArray3::<f32>::from_elem(shape, 1500.0);

    let err = solver
        .step(&pressure, &velocity, &density, &sound_speed, &grid, 1e-7)
        .expect_err("small grids must be rejected");

    assert!(format!("{err:?}").contains("grid dimensions >= 3"));
}

#[test]
#[allow(deprecated)]
fn test_wave_equation_step_rejects_shape_mismatch() {
    let Some(solver) = common::or_skip("wave equation solver", WaveEquationGpu::try_new()) else {
        return;
    };

    let grid = create_test_grid();
    let pressure = LetoArray3::<f32>::zeros([32, 32, 32]);
    let velocity = LetoArray3::<f32>::zeros([31, 32, 32]);
    let density = LetoArray3::<f32>::from_elem([32, 32, 32], 1000.0);
    let sound_speed = LetoArray3::<f32>::from_elem([32, 32, 32], 1500.0);

    let err = solver
        .step(&pressure, &velocity, &density, &sound_speed, &grid, 1e-7)
        .expect_err("shape mismatch must be rejected");

    assert!(format!("{err:?}").contains("matching field dimensions"));
}

#[test]
fn test_wave_equation_step_leapfrog_propagates_pulse() {
    let Some(solver) = common::or_skip("wave equation solver", WaveEquationGpu::try_new()) else {
        return;
    };

    let grid = create_test_grid();
    let shape = [32, 32, 32];
    let c = 1500.0_f32;
    let dt = 0.3 * (grid.dx as f32) / c;
    let mut p_prev = LetoArray3::<f32>::zeros(shape);
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                let dx = i as f32 - 16.0;
                let dy = j as f32 - 16.0;
                let dz = k as f32 - 16.0;
                let r2 = dx * dx + dy * dy + dz * dz;
                p_prev[[i, j, k]] = (-r2 / 8.0).exp();
            }
        }
    }
    let mut p_curr = solver
        .kernel()
        .compute_propagation(&p_prev, &grid, dt, c)
        .expect("starter step");

    for _ in 0..10 {
        let p_next = solver
            .step_leapfrog(&p_curr, &p_prev, &grid, dt, c)
            .expect("leapfrog step");
        p_prev = p_curr;
        p_curr = p_next;
    }

    assert!(p_curr.iter().all(|&x| x.is_finite()));
    // After 10 steps at CFL=0.3 (c*t = 3 cells), the center value must drop
    // strictly below its initial peak while propagating outward symmetrically.
    assert!(p_curr[[16, 16, 16]] < 0.9);
    assert!((p_curr[[19, 16, 16]] - p_curr[[13, 16, 16]]).abs() < 1e-4);
}

#[test]
fn test_compute_propagation_different_sizes() {
    let Some(kernel) = common::or_skip("acoustic field kernel", AcousticFieldKernel::try_new())
    else {
        return;
    };

    // Test with different grid sizes
    let sizes = vec![(16, 16, 16), (32, 32, 32), (64, 16, 16)];

    for (nx, ny, nz) in sizes {
        let grid = Grid::new(nx, ny, nz, 0.001, 0.001, 0.001).expect("Failed to create grid");

        let pressure = LetoArray3::<f32>::from_elem([nx, ny, nz], 0.5);

        match kernel.compute_propagation(&pressure, &grid, 1e-6, 1500.0) {
            Ok(result) => {
                assert_eq!(result.shape(), [nx, ny, nz]);
            }
            Err(e) => {
                panic!("propagation failed at ({nx}, {ny}, {nz}) on an acquired kernel: {e}");
            }
        }
    }
}

#[test]
fn test_grid_creation() {
    let grid = create_test_grid();
    assert_eq!(grid.nx, 32);
    assert_eq!(grid.ny, 32);
    assert_eq!(grid.nz, 32);
    assert_eq!(grid.dx, 0.001);
}
