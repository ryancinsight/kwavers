//! Solver Convergence Validation Tests
//!
//! Validates numerical properties of FDTD and PSTD solvers
//! following literature-based standards.
//!
//! ## References
//! - Taflove & Hagness (2005) "Computational Electrodynamics: The Finite-Difference Time-Domain Method"
//! - Treeby & Cox (2010) "MATLAB toolbox for the simulation and reconstruction of photoacoustic wave fields"
//! - Finkelstein & Kastner (2007) "Finite difference time domain dispersion reduction schemes"
//!
//! ## Sprint 150: Solver Property Validation
//! - Validates CFL stability conditions
//! - Validates energy conservation (within numerical precision)
//! - Validates wave propagation without instabilities
//! - Validates solver doesn't produce NaN or Inf values

use kwavers_boundary::{DomainPMLBoundary, DomainPmlConfig};
use kwavers_grid::Grid;
use kwavers_medium::homogeneous::HomogeneousMedium;
use kwavers_solver::fdtd::{FdtdConfig, FdtdPlugin};
use kwavers_solver::plugin::PluginManager;
use leto::{Array4, SliceArg};

/// Test CFL stability condition
///
/// Validates that solver is stable for CFL ≤ 1 and remains bounded
/// Reference: Courant et al. (1928), "Über die partiellen Differenzengleichungen der mathematischen Physik"
#[test]
fn test_cfl_stability_condition() {
    let nx = 16; // Small grid for fast test
    let dx = 1e-3;
    let grid = Grid::new(nx, nx, nx, dx, dx, dx).expect("Failed to create grid");
    let medium = HomogeneousMedium::water(&grid);

    // Test stable CFL (should remain bounded)
    let mut fields: Array4<f64> = Array4::zeros((17, nx, nx, nx));
    fields[[0, nx / 2, nx / 2, nx / 2]] = 1e6;

    let c = 1500.0;
    let dt = 0.5 * dx / (c * (3.0_f64).sqrt());
    let config = FdtdConfig {
        spatial_order: 2,
        dt,
        staggered_grid: true,
        cfl_factor: 0.5,
        subgridding: false,
        subgrid_factor: 2,
        enable_gpu_acceleration: false,
        ..Default::default()
    };

    let plugin = FdtdPlugin::new(config, &grid).expect("Failed to create FDTD plugin");
    let mut plugin_manager = PluginManager::new();
    plugin_manager
        .add_plugin(Box::new(plugin))
        .expect("Failed to add plugin");
    plugin_manager
        .initialize(&grid, &medium)
        .expect("Failed to initialize plugins");

    let mut boundary = DomainPMLBoundary::new(DomainPmlConfig::default().with_thickness(2))
        .expect("Failed to create PML boundary");
    let sources = vec![];

    for step in 0..100 {
        let t = step as f64 * dt;
        plugin_manager
            .execute(&mut fields, &grid, &medium, &sources, &mut boundary, dt, t)
            .expect("Failed to execute plugins");

        // Check stability
        let max_pressure = fields
            .slice_with::<3>(&[
                SliceArg::Index(0),
                SliceArg::All,
                SliceArg::All,
                SliceArg::All,
            ])
            .expect("slice_with")
            .iter()
            .fold(0.0f64, |a, &b| a.max(b.abs()));

        assert!(
            max_pressure.is_finite(),
            "Solver became unstable at step {}",
            step
        );
        assert!(
            max_pressure < 1e8,
            "Solver grew unbounded at step {}: {:.2e}",
            step,
            max_pressure
        );
    }
}

/// Test energy conservation for linear waves
///
/// Validates that total energy remains approximately constant
/// Reference: Virieux (1986), "P-SV wave propagation in heterogeneous media"
#[test]
fn test_energy_conservation() {
    let nx = 32;
    let dx: f64 = 1e-3;
    let grid = Grid::new(nx, nx, nx, dx, dx, dx).expect("Failed to create grid");
    let medium = HomogeneousMedium::water(&grid);

    let mut fields: Array4<f64> = Array4::zeros((17, nx, nx, nx));

    // Initialize Gaussian pulse
    let center = nx / 2;
    let sigma = 3.0_f64 * dx;
    for i in 0..nx {
        for j in 0..nx {
            for k in 0..nx {
                let r2 = ((i as f64 - center as f64).powi(2)
                    + (j as f64 - center as f64).powi(2)
                    + (k as f64 - center as f64).powi(2))
                    * dx.powi(2);
                fields[[0, i, j, k]] = 1e6 * (-r2 / (2.0 * sigma.powi(2))).exp();
            }
        }
    }

    let c = 1500.0;
    let dt = 0.3 * dx / (c * (3.0_f64).sqrt());
    let config = FdtdConfig {
        spatial_order: 2,
        dt,
        staggered_grid: true,
        cfl_factor: 0.5,
        subgridding: false,
        subgrid_factor: 2,
        enable_gpu_acceleration: false,
        ..Default::default()
    };

    let plugin = FdtdPlugin::new(config, &grid).expect("Failed to create FDTD plugin");
    let mut plugin_manager = PluginManager::new();
    plugin_manager
        .add_plugin(Box::new(plugin))
        .expect("Failed to add plugin");
    plugin_manager
        .initialize(&grid, &medium)
        .expect("Failed to initialize plugins");

    let rho = 1000.0;
    let rho_c2 = rho * c * c;

    let energy = |f: &Array4<f64>| -> f64 {
        let p = f
            .slice_with::<3>(&[
                SliceArg::Index(0),
                SliceArg::All,
                SliceArg::All,
                SliceArg::All,
            ])
            .expect("slice_with");
        let vx = f
            .slice_with::<3>(&[
                SliceArg::Index(6),
                SliceArg::All,
                SliceArg::All,
                SliceArg::All,
            ])
            .expect("slice_with");
        let vy = f
            .slice_with::<3>(&[
                SliceArg::Index(7),
                SliceArg::All,
                SliceArg::All,
                SliceArg::All,
            ])
            .expect("slice_with");
        let vz = f
            .slice_with::<3>(&[
                SliceArg::Index(8),
                SliceArg::All,
                SliceArg::All,
                SliceArg::All,
            ])
            .expect("slice_with");

        let potential = p.iter().map(|&x| (x * x) / rho_c2).sum::<f64>();
        let kinetic = vx
            .iter()
            .zip(vy.iter())
            .zip(vz.iter())
            .map(|((&x, &y), &z)| rho * (x * x + y * y + z * z))
            .sum::<f64>();

        0.5 * (potential + kinetic)
    };

    let initial_energy = energy(&fields);

    let mut boundary = DomainPMLBoundary::new(DomainPmlConfig::default().with_thickness(4))
        .expect("Failed to create PML boundary");
    let sources = vec![];

    // Run for 50 steps. With CFL=0.3 and sigma=3 cells, the dominant pulse support
    // remains in the lossless interior before significant PML interaction.
    for step in 0..50 {
        let t = step as f64 * dt;
        plugin_manager
            .execute(&mut fields, &grid, &medium, &sources, &mut boundary, dt, t)
            .expect("Failed to execute plugins");
    }

    // Compute final energy
    let final_energy = energy(&fields);

    let energy_change = (final_energy - initial_energy).abs() / initial_energy;

    // Energy must be conserved within 5% before significant PML interaction.
    // CFL=0.3*dx/(c*sqrt(3)) keeps the leapfrog update inside the stable regime.
    assert!(
        energy_change < 0.05,
        "Energy not conserved inside lossless interior: {:.2}% change",
        energy_change * 100.0
    );
}
