use super::*;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use leto::Array3;

/// Build an owned f-contiguous (column-major) `Array3`, the leto-native
/// analogue of ndarray's `from_shape_fn(shape.f(), …)`: logical element
/// `[i, j, k]` holds `f([i, j, k])`, but the physical layout is non-C-contiguous,
/// so `as_slice()` returns `None`, exercising the logical-iterator path.
fn from_shape_fn_fortran<F>(shape: [usize; 3], mut f: F) -> Array3<f64>
where
    F: FnMut([usize; 3]) -> f64,
{
    let layout = leto::Layout::f_contiguous(shape).expect("f-contiguous layout");
    let [d0, d1, d2] = shape;
    let mut data = vec![0.0_f64; d0 * d1 * d2];
    for i in 0..d0 {
        for j in 0..d1 {
            for k in 0..d2 {
                data[i + j * d0 + k * d0 * d1] = f([i, j, k]);
            }
        }
    }
    leto::Array::new(layout, leto::VecStorage::new(data)).expect("valid f-contiguous array")
}

fn assert_relative_roundoff_eq(actual: f64, expected: f64, operations: usize) {
    let tolerance = f64::EPSILON * operations as f64 * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected:.17e}, got {actual:.17e}, tolerance {tolerance:.17e}"
    );
}

#[test]
fn test_conservation_monitoring() {
    let grid = Grid::new(10, 10, 10, 0.1, 0.1, 0.1).unwrap();
    let mut monitor = ConservationMonitor::new(&grid);

    // Create initial conserved quantities
    let initial = ConservedQuantities {
        mass: 1000.0,
        momentum: (0.0, 0.0, 0.0),
        energy: 1e6,
        angular_momentum: (0.0, 0.0, 0.0),
    };

    monitor.set_initial(initial.clone());

    // Test conservation check with no change
    let error = monitor.check_conservation(0.1, initial.clone()).unwrap();
    assert!(error.max_error() < 1e-10);

    // Test conservation check with small change
    let mut changed = initial.clone();
    changed.mass *= 1.001; // 0.1% change
    let error = monitor.check_conservation(0.2, changed).unwrap();
    assert!(error.mass_error > 0.0);
    assert!(error.mass_error < 0.002);
}

#[test]
fn test_energy_computation() {
    let grid = Grid::new(10, 10, 10, 0.1, 0.1, 0.1).unwrap();
    let monitor = ConservationMonitor::new(&grid);
    let medium =
        HomogeneousMedium::from_minimal(DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM, &grid);

    // Create test fields
    let pressure = Array3::from_elem([10, 10, 10], 1e5); // Pa
    let velocity_x = Array3::zeros((10, 10, 10));
    let velocity_y = Array3::zeros((10, 10, 10));
    let velocity_z = Array3::zeros((10, 10, 10));

    // Compute total energy
    let energy =
        monitor.compute_total_energy(&pressure, &velocity_x, &velocity_y, &velocity_z, &medium);

    let dv = grid.dx * grid.dy * grid.dz;
    // Water here has γ = Cp/Cv = 1 (liquid Cv ≈ Cp), so the monitor's
    // isothermal branch counts kinetic energy only; velocities are zero.
    let expected_energy = 0.0;
    assert_relative_roundoff_eq(energy, expected_energy, pressure.len());

    // Compute acoustic energy
    let acoustic_energy = monitor.compute_acoustic_energy(&pressure, &medium);
    let expected_acoustic_energy =
        1000.0 * 1e10 / (2.0 * DENSITY_WATER_NOMINAL * SOUND_SPEED_WATER_SIM.powi(2)) * dv;
    assert_relative_roundoff_eq(acoustic_energy, expected_acoustic_energy, pressure.len());
}

#[test]
fn energy_computation_preserves_logical_order_for_nonstandard_layouts() {
    let shape = (2, 3, 2);
    let grid = Grid::new(shape.0, shape.1, shape.2, 0.5, 0.25, 0.125).unwrap();
    let monitor = ConservationMonitor::new(&grid);
    let medium = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);

    let pressure = from_shape_fn_fortran([shape.0, shape.1, shape.2], |[i, j, k]| {
        10.0 * (1 + i) as f64 + 2.0 * j as f64 + k as f64
    });
    let velocity_x = Array3::from_shape_fn(shape, |[i, j, k]| 0.1 * (1 + i + j + k) as f64);
    let velocity_y = from_shape_fn_fortran([shape.0, shape.1, shape.2], |[i, j, k]| {
        0.2 * (1 + 2 * i + j + k) as f64
    });
    let velocity_z = Array3::from_shape_fn(shape, |[i, j, k]| 0.3 * (1 + i + 2 * j + k) as f64);

    assert!(pressure.as_slice().is_none());
    assert!(velocity_y.as_slice().is_none());

    let mut expected_total = 0.0;
    let mut expected_acoustic = 0.0;
    let mut expected_potential = 0.0;
    let dv = grid.dx * grid.dy * grid.dz;
    for i in 0..shape.0 {
        for j in 0..shape.1 {
            for k in 0..shape.2 {
                let p = pressure[[i, j, k]];
                let vx = velocity_x[[i, j, k]];
                let vy = velocity_y[[i, j, k]];
                let vz = velocity_z[[i, j, k]];
                let kinetic = 0.5 * 1000.0 * vz.mul_add(vz, vx.mul_add(vx, vy * vy));
                // γ = 1 liquid branch: total energy is kinetic only.
                expected_total += kinetic * dv;

                let potential = p * p / (2.0 * 1000.0 * 1500.0_f64.powi(2));
                expected_acoustic += (potential + kinetic) * dv;
                expected_potential += potential * dv;
            }
        }
    }

    assert_eq!(
        monitor.compute_total_energy(&pressure, &velocity_x, &velocity_y, &velocity_z, &medium),
        expected_total
    );
    assert_eq!(
        monitor.compute_acoustic_energy_with_velocity(
            &pressure,
            Some(&velocity_x),
            Some(&velocity_y),
            Some(&velocity_z),
            &medium
        ),
        expected_acoustic
    );
    assert_eq!(
        monitor.compute_acoustic_energy(&pressure, &medium),
        expected_potential
    );
}

/// Energy integrals take ρ and c from each cell's own voxel on a grid with a
/// nonzero origin (kwavers#1729). Before the fix the cell position was built
/// as `i·dx` (origin-blind) and then looked up through the origin-aware
/// `density_at`, so voxel `i − origin/dx` (clamped) was used instead.
#[test]
fn acoustic_energy_uses_each_cells_own_density_on_shifted_grid() {
    use kwavers_medium::heterogeneous::HeterogeneousMedium;
    let mut grid = Grid::new(4, 1, 1, 1e-3, 1e-3, 1e-3).unwrap();
    grid.origin = [2e-3, 0.0, 0.0];
    let background = HomogeneousMedium::from_minimal(1000.0, 1500.0, &grid);
    let mut medium = HeterogeneousMedium::from_homogeneous(&background, &grid).unwrap();
    for i in 0..grid.nx {
        medium.density[[i, 0, 0]] = 1000.0 * (i + 1) as f64;
    }
    let mut pressure = Array3::<f64>::zeros((4, 1, 1));
    pressure[[3, 0, 0]] = 1e3;
    let monitor = ConservationMonitor::new(&grid);
    let energy = monitor.compute_acoustic_energy(&pressure, &medium);
    // Reference: p²/(2ρc²)·ΔV with ρ of voxel 3 (Kinsler et al. 2000, Fundamentals of Acoustics, §5.8).
    let dv = grid.dx * grid.dy * grid.dz;
    let expected = 1e6 / (2.0 * 4000.0 * 1500.0_f64.powi(2)) * dv;
    assert_relative_roundoff_eq(energy, expected, 8);
}

/// Regression test for kwavers#1812: for a gas medium (γ ≠ 1),
/// `compute_total_energy` must treat `pressure` as gauge acoustic pressure
/// (`p² / (2ρc²)`), not absolute ideal-gas pressure (`p / (γ - 1)`), so
/// rarefaction (`p < 0`) stays positive and symmetric under `p → -p`.
#[test]
fn total_energy_for_gas_uses_acoustic_potential_energy_not_gauge_ideal_gas() {
    let rho = 1.225_f64;
    let c = 343.0_f64;
    let gamma = 1.4_f64;
    let p = 100.0_f64;

    let e_pos = super::monitor::cell_total_energy_density(p, 0.0, 0.0, 0.0, rho, c, gamma);
    let e_neg = super::monitor::cell_total_energy_density(-p, 0.0, 0.0, 0.0, rho, c, gamma);
    let expected = p * p / (2.0 * rho * c * c);

    assert!(e_pos > 0.0, "positive pressure energy must be positive");
    assert_eq!(e_pos, e_neg);
    assert!((e_pos - expected).abs() <= 1e-15 * expected);

    // Kinetic energy is added cleanly.
    let e_kin = super::monitor::cell_total_energy_density(p, 2.0, 0.0, 0.0, rho, c, gamma);
    assert!((e_kin - (expected + 0.5 * rho * 4.0)).abs() <= 1e-14 * e_kin);

    // Isothermal branch (γ = 1) remains kinetic-only.
    assert_eq!(
        super::monitor::cell_total_energy_density(p, 0.0, 0.0, 0.0, rho, c, 1.0),
        0.0
    );
}
