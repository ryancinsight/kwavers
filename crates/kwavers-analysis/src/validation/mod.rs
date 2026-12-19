//! Rigorous validation against literature benchmarks

use kwavers_core::constants::numerical::TWO_PI;
pub mod clinical;
pub mod theorem_validation;

/// Validation result struct (legacy compatibility)
#[derive(Debug, Clone)]
pub struct AnalysisValidationResult {
    pub is_valid: bool,
    pub errors: Vec<String>,
}

impl AnalysisValidationResult {
    #[must_use]
    pub fn success() -> Self {
        Self {
            is_valid: true,
            errors: Vec::new(),
        }
    }

    #[must_use]
    pub fn failure(error: String) -> Self {
        Self {
            is_valid: false,
            errors: vec![error],
        }
    }

    #[must_use]
    pub fn from_errors(errors: Vec<String>) -> Self {
        Self {
            is_valid: errors.is_empty(),
            errors,
        }
    }

    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.is_valid
    }
}

/// Trait for validatable components
pub trait Validatable {
    fn validate(&self) -> AnalysisValidationResult;
}

// Rigorous validation against literature benchmarks
//
// This module validates implementations against:
// - Taflove & Hagness (2005) for FDTD
// - Roden & Gedney (2000) for CPML
// - Szabo (1994) for fractional absorption
// - published benchmarks for accuracy

use aequitas::systems::si::quantities::Frequency as SiFrequency;
use aequitas::systems::si::units::Megahertz;
use kwavers_grid::Grid;
use log::info;

/// Physical constants for validation
pub mod constants {
    /// CFL limit for 3D FDTD - Taflove & Hagness (2005) Eq. 4.92
    pub const CFL_LIMIT_3D: f64 = 0.577350269; // 1/sqrt(3)
}

/// Physics validation results (extends `ValidationReport`)
#[derive(Debug)]
pub struct PhysicsValidation {
    pub test_name: String,
    pub passed: bool,
    pub error_l2: f64,
    pub error_linf: f64,
    pub reference: String,
}

/// Validate CFL condition implementation
pub fn validate_cfl_condition(grid: &Grid, dt: f64, c_max: f64) -> PhysicsValidation {
    let dx_min = grid.dx.min(grid.dy).min(grid.dz);
    let cfl_number = c_max * dt / dx_min;
    let theoretical_limit = constants::CFL_LIMIT_3D;

    PhysicsValidation {
        test_name: "CFL Stability Condition".to_owned(),
        passed: cfl_number <= theoretical_limit,
        error_l2: (cfl_number - theoretical_limit).abs(),
        error_linf: cfl_number / theoretical_limit,
        reference: "Taflove & Hagness (2005) Eq. 4.92".to_owned(),
    }
}

/// Validate dispersion relation for FDTD
pub fn validate_fdtd_dispersion(grid: &Grid, dt: f64, frequency: f64, c: f64) -> PhysicsValidation {
    // Numerical wavenumber from FDTD dispersion relation
    // Taflove & Hagness (2005) Eq. 4.110
    let k_exact = TWO_PI * frequency / c;
    let dx = grid.dx;

    // Simplified 1D dispersion relation for validation testing
    // Uses basic 1D approximation ω = ck for initial validation.
    // Full 3D dispersion analysis is performed in validation test suite.
    let omega = TWO_PI * frequency;
    let k_num = (2.0 / dx) * ((omega * dt / 2.0).sin() / (c * dt / dx)).asin();

    let error = (k_num - k_exact).abs() / k_exact;

    PhysicsValidation {
        test_name: "FDTD Dispersion Relation".to_owned(),
        passed: error < 0.01, // 1% error threshold
        error_l2: error,
        error_linf: error,
        reference: "Taflove & Hagness (2005) Eq. 4.110".to_owned(),
    }
}

/// Validate absorption implementation against Szabo model
pub fn validate_absorption_model(
    frequency: f64,
    measured_alpha: f64,
    medium: &dyn kwavers_medium::Medium,
    grid: &Grid,
) -> PhysicsValidation {
    // Szabo's power law: α = α₀|ω|^y
    // For water: y = 2, α₀ = 0.0022 dB/(cm·MHz²)

    let alpha_theory = kwavers_core::constants::acoustic_parameters::WATER_ABSORPTION_ALPHA_0
        * (SiFrequency::from_base(frequency).in_unit::<Megahertz>()).powi(2);
    let alpha_np_m = alpha_theory * kwavers_core::constants::DB_TO_NP * 100.0; // dB/cm -> Np/m: x DB_TO_NP [Np/dB] x 100 [cm/m]

    // Get implementation's absorption
    use kwavers_medium::AcousticProperties;
    let alpha_impl =
        AcousticProperties::absorption_coefficient(medium, 0.0, 0.0, 0.0, grid, frequency)
            .into_base();

    // Compare with measured value if provided
    let measurement_error = if measured_alpha > 0.0 {
        (alpha_impl - measured_alpha).abs() / measured_alpha
    } else {
        0.0
    };

    let theory_error = (alpha_impl - alpha_np_m).abs() / alpha_np_m;
    let total_error = theory_error.max(measurement_error);

    PhysicsValidation {
        test_name: "Power Law Absorption (Szabo)".to_owned(),
        passed: total_error < 0.05, // 5% error threshold
        error_l2: theory_error,
        error_linf: total_error,
        reference: "Szabo (1994) J. Acoust. Soc. Am. 96(1)".to_owned(),
    }
}

/// Validate CPML boundary implementation
#[must_use]
pub fn validate_cpml_reflection(reflection_coefficient: f64) -> PhysicsValidation {
    // Roden & Gedney (2000) achieved R < 10^-5 for normal incidence
    let target_reflection = 1e-5;

    PhysicsValidation {
        test_name: "CPML Reflection Coefficient".to_owned(),
        passed: reflection_coefficient < target_reflection,
        error_l2: reflection_coefficient,
        error_linf: reflection_coefficient / target_reflection,
        reference: "Roden & Gedney (2000) Microwave Opt. Tech. Lett. 27(5)".to_owned(),
    }
}

/// Run all validations
pub fn validate_all(
    grid: &Grid,
    dt: f64,
    medium: &dyn kwavers_medium::Medium,
) -> Vec<PhysicsValidation> {
    let mut reports = Vec::new();

    let c_max = match kwavers_medium::reference_sound_speed(medium, grid) {
        Ok(speed) => speed,
        Err(error) => {
            // No physical benchmark is meaningful with an invalid medium or
            // an incompatible grid. Keep this infallible reporting API while
            // explicitly returning a failed validation, never a passing CFL.
            log::warn!("Sound-speed validation failed: {error}");
            return vec![PhysicsValidation {
                test_name: "Sound Speed Validation".to_owned(),
                passed: false,
                error_l2: f64::INFINITY,
                error_linf: f64::INFINITY,
                reference: error.to_string(),
            }];
        }
    };
    reports.push(validate_cfl_condition(grid, dt, c_max));

    // Dispersion validation
    reports.push(validate_fdtd_dispersion(
        grid,
        dt,
        SiFrequency::from_unit::<Megahertz>(1.0).into_base(),
        c_max,
    ));

    // Absorption validation
    reports.push(validate_absorption_model(
        SiFrequency::from_unit::<Megahertz>(1.0).into_base(),
        0.0,
        medium,
        grid,
    ));

    // Print summary
    info!("=== VALIDATION REPORT ===");
    for report in &reports {
        info!(
            "{}: {}",
            report.test_name,
            if report.passed {
                "PASSED \u{2713}"
            } else {
                "FAILED \u{2717}"
            }
        );
        if !report.passed {
            info!("  L2 Error: {:.2e}", report.error_l2);
            info!("  Reference: {}", report.reference);
        }
    }

    reports
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;

    #[test]
    fn test_cfl_validation() {
        let grid = Grid::new(64, 64, 64, 1e-3, 1e-3, 1e-3).unwrap();
        let dt = 1e-7;
        let c = SOUND_SPEED_WATER_SIM;

        let report = validate_cfl_condition(&grid, dt, c);
        assert!(
            report.passed,
            "CFL condition should pass for conservative timestep"
        );
    }

    #[test]
    fn invalid_sound_speed_cannot_pass_validation() {
        use kwavers_medium::heterogeneous::HeterogeneousMedium;

        let grid = Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).unwrap();
        let mut medium = HeterogeneousMedium::new(4, 4, 4, false);
        medium.sound_speed.fill(1500.0);
        medium.density.fill(1000.0);
        medium.sound_speed[[1, 1, 1]] = 3000.0;
        let reports = validate_all(&grid, 3e-7, &medium);
        assert_eq!(reports[0].test_name, "CFL Stability Condition");
        assert!(!reports[0].passed);
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.0, -1.0] {
            medium.sound_speed[[1, 1, 1]] = invalid;
            let reports = validate_all(&grid, 1e-7, &medium);
            assert_eq!(reports.len(), 1);
            assert!(!reports[0].passed);
            assert!(reports[0].error_l2.is_infinite());
            assert!(reports[0].error_linf.is_infinite());
        }
    }

    /// ADR 135: the water absorption boundary is Np/m. Theory leg proves the
    /// getter matches the Szabo water power law; skew leg proves a dB-valued
    /// measurement (the historical unconverted magnitude) fails.
    #[test]
    fn water_absorption_boundary_is_np_per_m() {
        use kwavers_core::constants::acoustic_parameters::{DB_TO_NP, WATER_ABSORPTION_ALPHA_0};
        use kwavers_medium::HomogeneousMedium;

        let grid = Grid::new(64, 64, 64, 1e-3, 1e-3, 1e-3).unwrap();
        let medium = HomogeneousMedium::water(&grid);
        let frequency = 1.0e6;

        let report = validate_absorption_model(frequency, 0.0, &medium, &grid);
        assert!(
            report.passed,
            "water getter must match Szabo theory: {report:?}"
        );
        assert!(report.error_l2 < 0.05);

        // Independent pin of the boundary value: 0.0022 dB/(cm·MHz²) at
        // 1 MHz is 0.0253 Np/m.
        let expected_np_m = WATER_ABSORPTION_ALPHA_0 * DB_TO_NP * 100.0;
        assert!((expected_np_m - 0.0253).abs() < 1e-3);

        // A measurement carrying the raw dB number must fail by an order of
        // magnitude, not squeak through the threshold.
        let db_valued = WATER_ABSORPTION_ALPHA_0 * (frequency / 1.0e6).powi(2);
        let skewed = validate_absorption_model(frequency, db_valued, &medium, &grid);
        assert!(
            !skewed.passed,
            "dB-valued measurement must fail the Np/m boundary"
        );
        assert!(skewed.error_linf > 1.0);
    }
}
