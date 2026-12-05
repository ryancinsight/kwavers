use crate::forward::fdtd::config::FdtdConfig;
use crate::forward::fdtd::solver::FdtdSolver;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_source::GridSource;
use leto::Array3;
use leto_ops::Axis;

#[test]
fn nonlinear_fdtd_preserves_nonzero_static_initial_pressure() {
    let grid = Grid::new(8, 1, 1, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
    let initial = 1e6;
    let source = GridSource {
        p0: Some(Array3::from_elem([8, 1, 1], initial)),
        ..GridSource::new_empty()
    };
    let config = FdtdConfig {
        enable_nonlinear: true,
        spatial_order: 2,
        dt: 1e-7,
        nt: 3,
        ..FdtdConfig::default()
    };
    let mut solver = FdtdSolver::new(config, &grid, &medium, source).unwrap();

    for _ in 0..3 {
        solver.step_forward().unwrap();
        assert!(solver.fields.p.iter().all(|&p| p == initial));
    }
}

#[test]
fn nonlinear_fdtd_second_harmonic_converges_to_fubini() {
    use kwavers_physics::analytical::wave::{
        fubini_harmonic_amplitude, hann_windowed_harmonic_amplitudes,
    };
    use kwavers_source::SourceMode;
    use leto::Array2;
    use std::f64::consts::TAU;

    const NX: usize = 1280;
    const RECEIVER: usize = 800;
    const DISTANCE: f64 = 0.03;
    const DX: f64 = DISTANCE / 800.0;
    const C0: f64 = 1500.0;
    const RHO: f64 = 1000.0;
    const B_OVER_A: f64 = 5.0;
    const DRIVE: f64 = 1e6;
    const AMPLITUDE: f64 = 1e6;

    let grid = Grid::new(NX, 1, 1, DX, DX, DX).unwrap();
    let mut medium = HomogeneousMedium::new(RHO, C0, 0.0, 0.0, &grid);
    medium.set_nonlinearity(B_OVER_A);
    let sigma = DISTANCE * (1.0 + B_OVER_A / 2.0) * TAU * DRIVE * AMPLITUDE / (RHO * C0.powi(3));
    let expected = fubini_harmonic_amplitude(2, sigma);
    let mut measured = [0.0_f64; 3];

    for (result, samples_per_period) in measured.iter_mut().zip([80_u32, 160, 320]) {
        let dt = 1.0 / (DRIVE * f64::from(samples_per_period));
        // Record four steady cycles after the drive reaches the receiver.
        // The reflection from the far boundary arrives after 44 cycles.
        let total_samples = 33 * samples_per_period;
        let nt = usize::try_from(total_samples).unwrap();
        let signal: Vec<f64> = (0..total_samples)
            .map(|sample| {
                let cycles = f64::from(sample) / f64::from(samples_per_period);
                let ramp = (cycles / 3.0).min(1.0);
                AMPLITUDE * (TAU * cycles).sin() * (TAU * 0.25 * ramp).sin().powi(2)
            })
            .collect();
        let mut mask = Array3::zeros([NX, 1, 1]);
        mask[[0, 0, 0]] = 1.0;
        let source = GridSource {
            p_mask: Some(mask),
            p_signal: Some(Array2::from_shape_vec([1, nt], signal).unwrap()),
            p_mode: SourceMode::Dirichlet,
            ..GridSource::new_empty()
        };
        let config = FdtdConfig {
            enable_nonlinear: true,
            spatial_order: 2,
            cfl_factor: C0 * dt / DX,
            dt,
            nt,
            ..FdtdConfig::default()
        };
        let mut solver = FdtdSolver::new(config, &grid, &medium, source).unwrap();
        let window_len = usize::try_from(4 * samples_per_period).unwrap();
        let mut trace = Vec::with_capacity(window_len);
        for t in 0..nt {
            solver.step_forward().unwrap();
            if t >= nt - window_len {
                trace.push(solver.fields.p[[RECEIVER, 0, 0]]);
            }
        }
        let harmonics =
            hann_windowed_harmonic_amplitudes(&trace, 1, window_len, dt, DRIVE, 2).unwrap();
        *result = harmonics[1] / AMPLITUDE;
    }

    for actual in measured {
        assert!(
            (actual - expected).abs() < 0.005,
            "second harmonic ratios at CFL 0.5, 0.25, 0.125: {measured:?}; Fubini {expected}"
        );
    }
    assert!(
        (measured[0] - measured[2]).abs() < 0.003,
        "halving timestep twice changed the harmonic: {measured:?}"
    );
}

/// Scratch-buffer divergence matches analytical reference for a linear velocity field.
///
/// ## Theorem (2nd-order central-difference exactness for linear functions)
///
/// For `ux[i,j,k] = i·Δx`, `uy[i,j,k] = j·Δx`, `uz[i,j,k] = k·Δx`, the 2nd-order
/// centered stencil applied at any interior node satisfies:
/// ```text
///   ∂ux/∂x = (ux[i+1] − ux[i−1]) / (2Δx) = (Δx) / (Δx) = 1.0   (exact for degree-1)
/// ```
/// and identically for `∂uy/∂y` and `∂uz/∂z`. Hence `div(u)|interior = 3.0` exactly.
///
/// Justification: the 2nd-order central-difference stencil has a Taylor truncation
/// error proportional to the 3rd derivative; linear fields have zero 3rd derivative,
/// so the stencil is exact regardless of grid spacing.
///
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_fdtd_pressure_numerical_identity() {
    let n = 16usize;
    let dx = 1e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let dt = 0.3 * dx / c0;

    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);

    let config = FdtdConfig {
        enable_nonlinear: false,
        staggered_grid: false,
        spatial_order: 2,
        dt,
        nt: 10,
        cfl_factor: 0.3,
        ..Default::default()
    };

    let mut solver = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty()).unwrap();

    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                solver.fields.ux[[i, j, k]] = (i as f64) * dx;
                solver.fields.uy[[i, j, k]] = (j as f64) * dx;
                solver.fields.uz[[i, j, k]] = (k as f64) * dx;
            }
        }
    }

    // Compute divergence via pre-allocated scratch buffers.
    let mut dvx_s = Array3::<f64>::zeros((n, n, n));
    let mut dvy_s = Array3::<f64>::zeros((n, n, n));
    let mut dvz_s = Array3::<f64>::zeros((n, n, n));
    // The operator the collocated path actually uses. Its interior is the
    // standard central stencil, so a linear field still differentiates to its
    // slope there; only the boundary closure differs (KW-SOL-081, KW-SOL-086).
    solver
        .conservative_operator
        .apply_into(Axis::X, solver.fields.ux.view(), &mut dvx_s);
    solver
        .conservative_operator
        .apply_into(Axis::Y, solver.fields.uy.view(), &mut dvy_s);
    solver
        .conservative_operator
        .apply_into(Axis::Z, solver.fields.uz.view(), &mut dvz_s);

    // Verify analytical reference: interior divergence = 3.0 exactly (linear field, O2 stencil).
    for i in 1..n - 1 {
        for j in 1..n - 1 {
            for k in 1..n - 1 {
                let div = dvx_s[[i, j, k]] + dvy_s[[i, j, k]] + dvz_s[[i, j, k]];
                assert!(
                    (div - 3.0).abs() < 1e-10,
                    "Interior divergence must equal 3.0 at [{i},{j},{k}]: got {div}"
                );
            }
        }
    }

    // Pressure update must produce non-zero output after 10 steps.
    for _ in 0..10 {
        solver.update_pressure_cpu(dt).unwrap();
    }
    let p_max = solver
        .fields
        .p
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max)
        .abs();
    assert!(p_max > 0.0, "Pressure must be non-zero after 10 steps");
}

/// Staggered-grid divergence must match explicit linear sum in scratch buffer.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_staggered_divergence_uses_scratch_buffer() {
    let n = 12usize;
    let dx = 1e-3_f64;
    let c0 = SOUND_SPEED_WATER_SIM;
    let rho0 = DENSITY_WATER_NOMINAL;
    let dt = 0.3 * dx / c0;

    let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
    let medium = HomogeneousMedium::new(rho0, c0, 0.0, 0.0, &grid);

    let config = FdtdConfig {
        enable_nonlinear: false,
        staggered_grid: true,
        spatial_order: 2,
        dt,
        nt: 4,
        cfl_factor: 0.3,
        ..Default::default()
    };

    let mut solver = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty()).unwrap();

    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                solver.fields.ux[[i, j, k]] = (i as f64) * 1e-3;
                solver.fields.uy[[i, j, k]] = (j as f64) * 2e-3;
                solver.fields.uz[[i, j, k]] = (k as f64) * 3e-3;
            }
        }
    }

    solver.compute_divergence_components_staggered().unwrap();

    // The staggered operator's divergence -- the adjoint of the gradient the
    // velocity update applies -- not a general backward difference. They differ
    // at the low face, and that row is what makes the leapfrog symplectic
    // (KW-SOL-081).
    use leto_ops::Axis;
    let shape = solver.fields.ux.shape();
    let mut dvx = leto::Array3::<f64>::zeros(shape);
    let mut dvy = leto::Array3::<f64>::zeros(shape);
    let mut dvz = leto::Array3::<f64>::zeros(shape);
    solver
        .leapfrog_operator
        .divergence_into(Axis::X, solver.fields.ux.view(), &mut dvx.view_mut())
        .expect("divergence shapes match the solver grid");
    solver
        .leapfrog_operator
        .divergence_into(Axis::Y, solver.fields.uy.view(), &mut dvy.view_mut())
        .expect("divergence shapes match the solver grid");
    solver
        .leapfrog_operator
        .divergence_into(Axis::Z, solver.fields.uz.view(), &mut dvz.view_mut())
        .expect("divergence shapes match the solver grid");

    assert_eq!(solver.dvx_scratch, dvx);
    assert_eq!(solver.dvy_scratch, dvy);
    assert_eq!(solver.divergence_scratch, dvz);
}

/// One volume below the lane walker's parallel floor and one above it.
const KERNEL_SHAPES: [[usize; 3]; 2] = [[5, 3, 7], [37, 29, 31]];

fn kernel_field(shape: [usize; 3], seed: f64) -> leto::Array3<f64> {
    let values = (0..shape.iter().product::<usize>())
        .map(|index| (index as f64).mul_add(0.754_8, seed).sin())
        .collect();
    leto::Array3::from_shape_vec(shape, values).expect("values match the shape")
}

fn kernel_at(field: &leto::Array3<f64>, index: usize) -> f64 {
    field.as_slice().expect("owned arrays are contiguous")[index]
}

// Each lane kernel computes the expression of the per-element loop it
// replaced, in the same order, so the results agree to the bit.

#[test]
fn two_field_accumulation_is_the_per_element_sum_to_the_bit() {
    for shape in KERNEL_SHAPES {
        let (x, y) = (kernel_field(shape, 1.0), kernel_field(shape, 2.0));
        let initial = kernel_field(shape, 3.0);
        let mut target = initial.clone();
        super::accumulate_two_fields(&mut target, &x, &y);
        let same = (0..target.len()).all(|i| {
            let expected = kernel_at(&initial, i) + (kernel_at(&x, i) + kernel_at(&y, i));
            kernel_at(&target, i).to_bits() == expected.to_bits()
        });
        assert!(same, "two-field accumulation diverges at {shape:?}");
    }
}

#[test]
fn pressure_update_is_the_per_element_formula_to_the_bit() {
    const DT: f64 = 3.1e-8;
    for shape in KERNEL_SHAPES {
        let (divergence, rho_c_squared) = (kernel_field(shape, 1.0), kernel_field(shape, 2.0));
        let initial = kernel_field(shape, 3.0);
        let mut pressure = initial.clone();
        super::apply_pressure_update(&mut pressure, divergence.view(), &rho_c_squared, DT);
        let same = (0..pressure.len()).all(|i| {
            let expected = kernel_at(&initial, i)
                - DT * kernel_at(&rho_c_squared, i) * kernel_at(&divergence, i);
            kernel_at(&pressure, i).to_bits() == expected.to_bits()
        });
        assert!(same, "pressure update diverges at {shape:?}");
    }
}

/// The components summed and applied in one pass are the two passes -- the
/// accumulation, then the update from the sum -- to the bit.
#[test]
fn pressure_update_from_components_is_the_sum_then_the_update_to_the_bit() {
    const DT: f64 = 3.1e-8;
    for shape in KERNEL_SHAPES {
        let (x, y, z) = (
            kernel_field(shape, 1.0),
            kernel_field(shape, 2.0),
            kernel_field(shape, 4.0),
        );
        let rho_c_squared = kernel_field(shape, 5.0);
        let initial = kernel_field(shape, 3.0);
        let mut summed = z.clone();
        super::accumulate_two_fields(&mut summed, &x, &y);
        let mut expected = initial.clone();
        super::apply_pressure_update(&mut expected, summed.view(), &rho_c_squared, DT);
        let mut pressure = initial.clone();
        super::apply_pressure_update_from_components(
            &mut pressure,
            [&x, &y, &z],
            &rho_c_squared,
            DT,
        );
        let same = (0..pressure.len())
            .all(|i| kernel_at(&pressure, i).to_bits() == kernel_at(&expected, i).to_bits());
        assert!(same, "fused pressure update diverges at {shape:?}");
    }
}

#[test]
fn absorbing_pressure_update_is_the_per_element_formula_to_the_bit() {
    const DT: f64 = 3.1e-8;
    for shape in KERNEL_SHAPES {
        let divergence = kernel_field(shape, 1.0);
        let (modulus, relaxation) = (kernel_field(shape, 2.0), kernel_field(shape, 4.0));
        let initial = kernel_field(shape, 3.0);
        let mut pressure = initial.clone();
        super::apply_absorbing_pressure_update(
            &mut pressure,
            divergence.view(),
            &modulus,
            &relaxation,
            DT,
        );
        let same = (0..pressure.len()).all(|i| {
            let expected = kernel_at(&initial, i)
                - DT * kernel_at(&modulus, i)
                    .mul_add(kernel_at(&divergence, i), kernel_at(&relaxation, i));
            kernel_at(&pressure, i).to_bits() == expected.to_bits()
        });
        assert!(same, "absorbing pressure update diverges at {shape:?}");
    }
}

#[test]
fn nonlinear_pressure_delta_is_the_per_element_sum_to_the_bit() {
    for shape in KERNEL_SHAPES {
        let delta = kernel_field(shape, 1.0);
        let initial = kernel_field(shape, 3.0);
        let mut pressure = initial.clone();
        super::add_nonlinear_pressure_delta(&mut pressure, &delta);
        let same = (0..pressure.len()).all(|i| {
            let expected = kernel_at(&initial, i) + kernel_at(&delta, i);
            kernel_at(&pressure, i).to_bits() == expected.to_bits()
        });
        assert!(same, "nonlinear pressure delta diverges at {shape:?}");
    }
}
