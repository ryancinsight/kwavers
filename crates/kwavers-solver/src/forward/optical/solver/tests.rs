use super::*;
use kwavers_math::fft::Fft3dInOutExt;

fn periodic_negative_laplacian(grid: &Grid, fluence: &Array3<f64>) -> Array3<f64> {
    let shape = [grid.nx, grid.ny, grid.nz];
    let spacing = [grid.dx, grid.dy, grid.dz];
    let fft = get_fft_for_grid(grid.nx, grid.ny, grid.nz);
    let mut spectrum = fft.forward(fluence);
    for (indices, mode) in spectrum.indexed_iter_mut().unwrap() {
        let wave_number_squared = indices
            .into_iter()
            .zip(shape)
            .zip(spacing)
            .map(|((index, length), step)| {
                let bin = f64::from(u32::try_from(index.min(length - index)).unwrap());
                let samples = f64::from(u32::try_from(length).unwrap());
                (std::f64::consts::TAU * bin / (samples * step)).powi(2)
            })
            .sum::<f64>();
        *mode *= wave_number_squared;
    }
    fft.inverse(&spectrum)
}

#[test]
fn homogeneous_point_source_keeps_the_periodic_spectral_solution() {
    const N: usize = 32;
    const DX: f64 = 0.001;
    const MU_A: f64 = 10.0;
    const MU_S_PRIME: f64 = 1000.0;
    const SHAPE: [usize; 3] = [N; 3];

    let grid = Grid::new(N, N, N, DX, DX, DX).unwrap();
    let mut solver = OpticalDiffusionSolver::new(
        grid.clone(),
        Array3::from_elem(SHAPE, MU_A),
        Array3::from_elem(SHAPE, MU_S_PRIME),
    )
    .unwrap();
    let center = [N / 2; 3];
    let mut source = Array3::zeros(SHAPE);
    source[center] = 1.0;

    let mu_squared = 3.0 * MU_A * (MU_A + MU_S_PRIME);
    let fluence = solver.solve(&source).unwrap();
    let max_residual = periodic_negative_laplacian(&grid, fluence)
        .iter()
        .zip(fluence.iter())
        .zip(source.iter())
        .map(|((&negative_laplacian, &phi), &rhs)| {
            (rhs - (negative_laplacian + mu_squared * phi)).abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(max_residual < 1e-10, "maximum residual {max_residual:e}");
    assert!(fluence[center] > 0.0);
    let expected_absorbed = MU_A * fluence[center];
    assert!((solver.absorbed_energy_density()[center] - expected_absorbed).abs() < 1e-14);
}

#[test]
fn heterogeneous_diffusion_recovers_positive_manufactured_fluence() {
    let shape = [16, 12, 8];
    let grid = Grid::new(16, 12, 8, 0.008, 0.01, 0.014).unwrap();
    let mu_a = Array3::from_shape_fn(shape, |[i, j, _]| if i + j < 10 { 2.0 } else { 35.0 });
    let mu_s_prime = Array3::from_shape_fn(
        shape,
        |[_, j, k]| {
            if (j + k) % 2 == 0 {
                300.0
            } else {
                800.0
            }
        },
    );
    let periods = [16.0 * grid.dx, 12.0 * grid.dy, 8.0 * grid.dz];
    let wave_numbers = periods.map(|period| std::f64::consts::TAU / period);
    let modes = |[i, j, k]: [usize; 3]| {
        std::iter::zip([i, j, k], [16.0, 12.0, 8.0]).map(|(index, length)| {
            (std::f64::consts::TAU * f64::from(u32::try_from(index).unwrap()) / length).cos()
        })
    };
    let expected = Array3::from_shape_fn(shape, |index| 1.0 + 0.02 * modes(index).sum::<f64>());
    let source = Array3::from_shape_fn(shape, |index| {
        let negative_laplacian = 0.02
            * std::iter::zip(wave_numbers, modes(index))
                .map(|(wave_number, mode)| wave_number.powi(2) * mode)
                .sum::<f64>();
        let absorption = mu_a[index];
        let reaction = 3.0 * absorption * (absorption + mu_s_prime[index]);
        negative_laplacian + reaction * expected[index]
    });
    assert!(source.iter().all(|&value| value > 0.0));
    let absorption = mu_a.clone();
    let scattering = mu_s_prime.clone();
    let mut solver = OpticalDiffusionSolver::new(grid.clone(), mu_a, mu_s_prime).unwrap();
    let fluence = solver.solve(&source).unwrap();
    let max_error = fluence
        .iter()
        .zip(expected.iter())
        .map(|(&actual, &expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);

    assert!(max_error < 1e-8, "maximum fluence error {max_error:e}");
    let max_residual = periodic_negative_laplacian(&grid, fluence)
        .iter()
        .zip(fluence.iter())
        .zip(absorption.iter().zip(scattering.iter()))
        .zip(source.iter())
        .map(
            |(((&negative_laplacian, &phi), (&mu_a, &mu_s_prime)), &rhs)| {
                (rhs - (negative_laplacian + 3.0 * mu_a * (mu_a + mu_s_prime) * phi)).abs()
            },
        )
        .fold(0.0_f64, f64::max);
    let source_peak = source.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        max_residual / source_peak < 5e-10,
        "maximum residual {max_residual:e}"
    );

    for ((&actual, &mu_a), &expected_fluence) in solver
        .absorbed_energy_density()
        .iter()
        .zip(absorption.iter())
        .zip(expected.iter())
    {
        assert!((actual - mu_a * expected_fluence).abs() < 4e-7);
    }
}

#[test]
fn unconverged_refinement_leaves_the_last_successful_outputs() {
    let shape = [12, 8, 4];
    let grid = Grid::new(12, 8, 4, 0.01, 0.01, 0.01).unwrap();
    let mu_a = Array3::from_shape_fn(shape, |[i, j, _]| if i + j < 10 { 2.0 } else { 35.0 });
    let prior_source = mu_a.mapv(|absorption| 3.0 * absorption * (absorption + 300.0));
    let mut solver =
        OpticalDiffusionSolver::new(grid, mu_a, Array3::from_elem(shape, 300.0)).unwrap();
    let prior_fluence = solver.solve(&prior_source).unwrap().clone();
    let prior_absorbed = solver.absorbed_energy_density().to_contiguous();

    let mut source = Array3::zeros(shape);
    source[[4, 3, 2]] = 1.0;
    assert!(matches!(
        solver.solve_with_budget(&source, 1),
        Err(KwaversError::Numerical(
            NumericalError::ConvergenceFailed { .. }
        ))
    ));
    assert!(solver.fluence().iter().eq(prior_fluence.iter()));
    assert!(solver
        .absorbed_energy_density()
        .iter()
        .eq(prior_absorbed.iter()));
}

#[test]
fn nonabsorbing_periodic_domain_rejects_nonzero_mean_source() {
    let shape = [8, 1, 1];
    let dx = 0.01;
    let grid = Grid::new(8, 1, 1, dx, dx, dx).unwrap();
    let mut solver =
        OpticalDiffusionSolver::new(grid, Array3::zeros(shape), Array3::from_elem(shape, 300.0))
            .unwrap();
    let expected = Array3::from_shape_fn(shape, |[i, _, _]| {
        (std::f64::consts::TAU * f64::from(u32::try_from(i).unwrap()) / 8.0).cos()
    });
    let eigenvalue = (std::f64::consts::TAU / (8.0 * dx)).powi(2);
    let balanced = expected.mapv(|phi| phi * eigenvalue);
    assert!(solver
        .solve(&balanced)
        .unwrap()
        .iter()
        .zip(expected.iter())
        .all(|(&actual, &expected)| (actual - expected).abs() < 1e-12));

    let unbalanced = Array3::from_elem(shape, 1.0);
    assert!(matches!(
        solver.solve(&unbalanced),
        Err(KwaversError::InvalidInput(_))
    ));
}
