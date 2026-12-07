use super::types::ElectromagneticFdtdSolver;
use kwavers_field::{ArrayD, EMFields, VecStorage};
use kwavers_grid::Grid;
use kwavers_physics::electromagnetic::equations::{
    EMDimension, EMMaterialDistribution, ElectromagneticWaveEquation,
};

fn seeded_solver() -> ElectromagneticFdtdSolver {
    let grid = Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).unwrap();
    let materials = EMMaterialDistribution::vacuum(&[4, 4, 4]);
    let mut solver = ElectromagneticFdtdSolver::new(grid, materials, 1e-12, 4).unwrap();

    solver.ex.fill(4.0);
    solver.ey.fill(8.0);
    solver.ez.fill(12.0);
    solver.hx.fill(3.0);
    solver.hy.fill(5.0);
    solver.hz.fill(7.0);

    solver
}

fn output_fields(shape: &[usize]) -> EMFields {
    EMFields::new(
        ArrayD::<f64, VecStorage<f64>>::from_elem(shape, -1.0).unwrap(),
        ArrayD::<f64, VecStorage<f64>>::from_elem(shape, -2.0).unwrap(),
    )
}

#[test]
fn test_em_fdtd_creation() {
    let grid = Grid::new(10, 10, 10, 1e-3, 1e-3, 1e-3).unwrap();

    // Use canonical domain composition pattern
    let materials = EMMaterialDistribution::vacuum(&[10, 10, 10]);

    let solver = ElectromagneticFdtdSolver::new(grid, materials, 1e-12, 4).unwrap();
    assert_eq!(solver.em_dimension(), EMDimension::Three);
}

#[test]
fn test_maxwell_time_step() {
    let grid = Grid::new(32, 32, 32, 1e-3, 1e-3, 1e-3).unwrap();

    // Use canonical domain composition pattern
    let materials = EMMaterialDistribution::vacuum(&[32, 32, 32]);

    let solver = ElectromagneticFdtdSolver::new(grid, materials, 1e-12, 4).unwrap();

    // Speed of light in vacuum (normalized units)
    let c = 1.0;
    let dt = solver.max_stable_dt(c);

    // Check that time step is reasonable
    assert!(dt > 0.0);
    assert!(dt < 1e-3); // Should be smaller than spatial step
}

#[test]
fn boundary_conditions_reuse_shape_compatible_output_storage() {
    let mut solver = seeded_solver();
    let mut fields = EMFields::new(
        ArrayD::<f64, VecStorage<f64>>::from_elem(&[4, 4, 4, 3], -1.0).unwrap(),
        ArrayD::<f64, VecStorage<f64>>::from_elem(&[4, 4, 4, 3], -2.0).unwrap(),
    );
    fields.displacement =
        Some(ArrayD::<f64, VecStorage<f64>>::from_elem(&[4, 4, 4, 3], 1.0).unwrap());
    fields.flux_density =
        Some(ArrayD::<f64, VecStorage<f64>>::from_elem(&[4, 4, 4, 3], 2.0).unwrap());

    let electric_ptr = fields.electric.iter().next().map(std::ptr::from_ref::<f64>);
    let magnetic_ptr = fields.magnetic.iter().next().map(std::ptr::from_ref::<f64>);

    solver.apply_em_boundary_conditions(&mut fields);

    // Verify no reallocation occurred (pointer to first element is unchanged).
    assert_eq!(
        fields.electric.iter().next().map(std::ptr::from_ref::<f64>),
        electric_ptr
    );
    assert_eq!(
        fields.magnetic.iter().next().map(std::ptr::from_ref::<f64>),
        magnetic_ptr
    );
    assert!(fields.displacement.is_none());
    assert!(fields.flux_density.is_none());
    assert_eq!(*fields.electric.get(&[1, 1, 1, 0]).unwrap(), 4.0);
    assert_eq!(*fields.electric.get(&[1, 1, 1, 1]).unwrap(), 8.0);
    assert_eq!(*fields.electric.get(&[1, 1, 1, 2]).unwrap(), 12.0);
    assert_eq!(*fields.magnetic.get(&[1, 1, 1, 0]).unwrap(), 3.0);
    assert_eq!(*fields.magnetic.get(&[1, 1, 1, 1]).unwrap(), 5.0);
    assert_eq!(*fields.magnetic.get(&[1, 1, 1, 2]).unwrap(), 7.0);
    // Check fields match the cache in the solver
    let e_match = fields
        .electric
        .iter()
        .zip(solver.em_fields().electric.iter())
        .all(|(a, b)| a == b);
    assert!(e_match, "electric fields must match solver cache");
    let m_match = fields
        .magnetic
        .iter()
        .zip(solver.em_fields().magnetic.iter())
        .all(|(a, b)| a == b);
    assert!(m_match, "magnetic fields must match solver cache");
}

#[test]
fn boundary_conditions_repair_mismatched_output_shape() {
    let mut solver = seeded_solver();
    let mut fields = output_fields(&[1, 1, 1, 3]);

    solver.apply_em_boundary_conditions(&mut fields);

    assert_eq!(fields.electric.shape(), &[4, 4, 4, 3]);
    assert_eq!(fields.magnetic.shape(), &[4, 4, 4, 3]);
    assert_eq!(*fields.electric.get(&[1, 1, 1, 2]).unwrap(), 12.0);
    assert_eq!(*fields.magnetic.get(&[1, 1, 1, 2]).unwrap(), 7.0);
    fields.validate_shapes().unwrap();
}

#[test]
fn em_pulse_travels_at_si_wave_speed() {
    use kwavers_core::constants::fundamental::SPEED_OF_LIGHT;

    let shape = [100, 52, 2];
    let center = shape[0] / 2;
    let dt = 1e-12;
    let dx = 1e-3;
    let steps = 64;
    for (eps_r, mu_r) in [(1.0_f64, 1.0), (4.0, 2.0)] {
        let grid = Grid::new(shape[0], shape[1], shape[2], dx, dx, dx).unwrap();
        let mut materials = EMMaterialDistribution::vacuum(&shape);
        materials.permittivity.fill(eps_r);
        materials.permeability.fill(mu_r);
        let mut solver = ElectromagneticFdtdSolver::new(grid, materials, dt, 2).unwrap();

        // A broadside Gaussian electric pulse splits into two traveling pulses.
        let [nx, ny, nz] = solver.ez.shape();
        for i in 0..nx {
            let offset = (i as f64 - center as f64) / 2.0;
            let value = (-0.5 * offset * offset).exp();
            for j in 0..ny {
                for k in 0..nz {
                    solver.ez[[i, j, k]] = value;
                }
            }
        }
        for _ in 0..steps {
            solver.step_maxwell(dt).unwrap();
        }

        let expected_cells = SPEED_OF_LIGHT * f64::from(steps) * dt / ((eps_r * mu_r).sqrt() * dx);
        for half in [0..center, center..shape[0]] {
            let peak = half
                .max_by(|&a, &b| {
                    let value = |i| solver.ez[[i, shape[1] / 2, 0]].abs();
                    value(a).total_cmp(&value(b))
                })
                .unwrap();
            let measured_cells = peak.abs_diff(center) as f64;
            assert!(
                (measured_cells - expected_cells).abs() <= 1.0,
                "eps_r={eps_r}, mu_r={mu_r}: peak moved {measured_cells} cells, expected {expected_cells}"
            );
        }
    }
}

#[test]
fn em_conduction_attenuates_using_si_permittivity() {
    use kwavers_core::constants::fundamental::VACUUM_PERMITTIVITY;

    let shape = [4, 4, 4];
    let dt = 1e-12;
    let eps_r = 4.0;
    let conductivity = 1.0;
    let grid = Grid::new(shape[0], shape[1], shape[2], 1e-3, 1e-3, 1e-3).unwrap();
    let mut materials = EMMaterialDistribution::vacuum(&shape);
    materials.permittivity.fill(eps_r);
    materials.conductivity.fill(conductivity);
    let mut solver = ElectromagneticFdtdSolver::new(grid, materials, dt, 2).unwrap();
    solver.ex.fill(1.0);
    solver.ey.fill(1.0);
    solver.ez.fill(1.0);

    solver.step_maxwell(dt).unwrap();

    // With zero initial magnetic curl, the first update is pure conduction.
    let loss = conductivity * dt / (2.0 * eps_r * VACUUM_PERMITTIVITY);
    let expected = (1.0 - loss) / (1.0 + loss);
    for value in [
        solver.ex[[2, 2, 2]],
        solver.ey[[2, 2, 2]],
        solver.ez[[2, 2, 2]],
    ] {
        assert!((value - expected).abs() < 1e-14, "{value} != {expected}");
    }
}
