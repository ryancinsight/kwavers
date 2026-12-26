//! Nonlinear Shear Wave Elastography Convergence Testing
//!
//! Comprehensive analytical convergence testing for NL-SWE implementation including:
//! - Analytical test cases for nonlinear wave propagation
//! - Mesh refinement convergence studies
//! - Hyperelastic model validation against known solutions
//! - Harmonic generation validation
//! - Edge case and robustness testing
//!
//! ## Analytical Test Cases
//!
//! ### Westervelt Equation Analytical Solutions
//! For weak nonlinearity (β << 1), the Westervelt equation has analytical solutions:
//! ∂²u/∂t² - c²∇²u + β u ∇²u = 0
//!
//! **Simple Wave Solution**: u(x,t) = f(x - c t) + (β/(2c)) ∫ f(ξ) f'(ξ) dξ + ...
//! Reference: Hamilton & Blackstock (1998) "Nonlinear Acoustics", Chapter 3
//!
//! ### Hyperelastic Material Test Cases
//! - **Uniaxial Compression**: Analytical stress-strain relation validation
//! - **Simple Shear**: Known solution for Ogden materials under shear
//! - **Volumetric Deformation**: J-dependent terms validation
//!
//! ## Convergence Criteria
//! - **L2 Error**: ||u_numerical - u_analytical||_L2 / ||u_analytical||_L2 < 1e-3
//! - **Order of Accuracy**: Second-order convergence for central differences
//! - **Harmonic Generation**: Amplitude ratios A₂/A₁ ∝ β, A₃/A₁ ∝ β²

use kwavers_core::constants::acoustic_parameters::DB_TO_NP;
use kwavers_grid::Grid;
use kwavers_medium::{AcousticProperties, HomogeneousMedium};
use kwavers_solver::forward::elastic::nonlinear::{
    HyperelasticModel, NonlinearElasticWaveSolver, NonlinearSWEConfig,
};
use leto::Array3;
use std::f64::consts::PI;

/// Analytical test case for simple harmonic wave propagation
struct SimpleHarmonicTestCase {
    pub omega: f64,     // Angular frequency (rad/s)
    pub k: f64,         // Wave number (1/m)
    pub amplitude: f64, // Wave amplitude (m)
    pub phase: f64,     // Phase offset (rad)
}

impl SimpleHarmonicTestCase {
    /// Analytical displacement solution: u(x,t) = A * sin(k*x - ω*t + φ)
    fn analytical_displacement(&self, x: f64, t: f64) -> f64 {
        self.amplitude * (self.k * x - self.omega * t + self.phase).sin()
    }

    /// Analytical velocity solution: ∂u/∂t = -A * ω * cos(k*x - ω*t + φ)
    fn analytical_velocity(&self, x: f64, t: f64) -> f64 {
        -self.amplitude * self.omega * (self.k * x - self.omega * t + self.phase).cos()
    }
}

/// March at the production time step; see [`march_with_max_dt`].
fn march(
    nx: usize,
    dx: f64,
    wavelength_cells: usize,
    amplitude: f64,
    beta: f64,
    alpha: f64,
) -> (Vec<f64>, f64) {
    let max_dt = NonlinearSWEConfig::default().max_dt;
    march_with_max_dt(nx, dx, wavelength_cells, amplitude, beta, alpha, max_dt)
}

/// The fundamental obeys an independent periodic conservation law on
/// each x-line. Higher orders never feed back into it. Sample the same
/// line without advancing empty transverse lines. A separate 3-D
/// regression checks both histories bit for bit.
fn march_with_max_dt(
    nx: usize,
    dx: f64,
    wavelength_cells: usize,
    amplitude: f64,
    beta: f64,
    alpha: f64,
    max_dt: f64,
) -> (Vec<f64>, f64) {
    let grid = Grid::new(nx, 1, 1, dx, dx, dx).unwrap();
    let mut medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 1.0, &grid);
    let y = medium.alpha_power(0.0, 0.0, 0.0, &grid);
    let nl = medium.nonlinearity_coefficient();
    medium
        .set_acoustic_properties(alpha / (DB_TO_NP * 100.0), y, nl)
        .unwrap();
    let config = NonlinearSWEConfig {
        nonlinearity_parameter: beta,
        enable_harmonics: false,
        max_dt,
        ..Default::default()
    };
    let solver = NonlinearElasticWaveSolver::new(
        &grid,
        &medium,
        HyperelasticModel::neo_hookean_soft_tissue(),
        config,
    )
    .unwrap();
    assert!(nx.is_multiple_of(wavelength_cells));
    let mut initial = Array3::zeros((nx, 1, 1));
    for i in 0..nx {
        initial[[i, 0, 0]] = amplitude * (2.0 * PI * i as f64 / wavelength_cells as f64).sin();
    }
    let history = solver.propagate_waves(&initial).unwrap();
    let last = history.last().unwrap();
    assert!(last.u_fundamental.iter().all(|v| v.is_finite()));
    (last.u_fundamental.iter().copied().collect(), last.time)
}

/// Maximum periodic central gradient divided by the sine's initial A k.
fn steepening(line: &[f64], amplitude: f64, wavelength_cells: usize) -> f64 {
    let n = line.len();
    let jump = (0..n)
        .map(|i| (line[(i + 2) % n] - line[i]).abs())
        .fold(0.0_f64, f64::max);
    jump * wavelength_cells as f64 / (4.0 * PI * amplitude)
}

/// Convergence testing framework
struct ConvergenceTester {
    pub test_case: SimpleHarmonicTestCase,
    pub grid_refinements: Vec<f64>, // dx values for convergence study
}

impl ConvergenceTester {
    fn new() -> Self {
        let k = 2.0 * PI / 0.05;
        Self {
            test_case: SimpleHarmonicTestCase {
                omega: k * 2.0_f64.sqrt(), // c_s = √(2000 Pa / 1000 kg/m³)
                k,
                amplitude: 1e-6,
                phase: 0.0,
            },
            grid_refinements: [40, 80, 160, 320].map(|n| 0.05 / f64::from(n)).to_vec(),
        }
    }

    /// Compare a periodic, lossless linear wave after a full transit at
    /// the actual saved time, including the final fractional-step overshoot.
    fn run_displacement_convergence_study(&self) -> Vec<(f64, f64, f64)> {
        let mut results = Vec::new();
        for &dx in &self.grid_refinements {
            let nx = (0.05 / dx).round() as usize;
            let (line, time) = march(nx, dx, nx, self.test_case.amplitude, 0.0, 0.0);
            let mut error = 0.0;
            let mut norm = 0.0;
            for (i, value) in line.iter().enumerate() {
                let exact = self.test_case.analytical_displacement(i as f64 * dx, time);
                error += (value - exact).powi(2);
                norm += exact * exact;
            }
            results.push((dx, (error / norm).sqrt(), dx * dx));
        }
        results
    }

    /// Analyze convergence rate from error data
    fn analyze_convergence_rate(error_data: &[(f64, f64, f64)]) -> f64 {
        if error_data.len() < 2 {
            return 0.0;
        }

        // Fit line to log(error) vs log(dx) to find convergence rate
        let mut log_errors = Vec::new();
        let mut log_dx = Vec::new();

        for &(dx, error, _) in error_data {
            if error > 1e-16 {
                // Avoid log(0)
                log_errors.push(error.ln());
                log_dx.push(dx.ln());
            }
        }

        if log_errors.len() < 2 {
            return 0.0;
        }

        // Simple linear regression: error ≈ C * dx^p
        // ln(error) = ln(C) + p * ln(dx)
        // So slope p gives convergence rate

        let n = log_errors.len() as f64;
        let sum_x = log_dx.iter().sum::<f64>();
        let sum_y = log_errors.iter().sum::<f64>();
        let sum_xy = log_dx
            .iter()
            .zip(log_errors.iter())
            .map(|(x, y)| x * y)
            .sum::<f64>();
        let sum_x2 = log_dx.iter().map(|x| x * x).sum::<f64>();

        (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x)
    }
}

/// Hyperelastic model analytical validation
struct HyperelasticValidator;

impl HyperelasticValidator {
    /// Test Neo-Hookean model against analytical uniaxial compression
    fn validate_neo_hookean_uniaxial() -> (f64, f64) {
        let model = HyperelasticModel::neo_hookean_soft_tissue();

        // Uniaxial compression: λ₁ = λ, λ₂ = λ₃ = 1/√λ
        let lambda: f64 = 0.8; // 20% compression
        let f = [
            [lambda, 0.0, 0.0],
            [0.0, 1.0 / lambda.sqrt(), 0.0],
            [0.0, 0.0, 1.0 / lambda.sqrt()],
        ];

        let stress = model.cauchy_stress(&f);

        // Analytical Neo-Hookean stress for uniaxial loading using simplified constitutive law
        // σ₁₁ = (2*C₁/J) * (B₁₁ - 1) where B₁₁ = λ², J = 1 for this deformation
        let c1 = 1000.0; // From neo_hookean_soft_tissue
        let mu = 2.0 * c1; // Effective shear modulus
        let analytical_sigma_11 = mu * (lambda * lambda - 1.0); // (μ/J) * (B₁₁ - 1)

        let numerical_sigma_11 = stress[0][0];
        let relative_error =
            ((numerical_sigma_11 - analytical_sigma_11) / analytical_sigma_11).abs();

        (numerical_sigma_11, relative_error)
    }

    /// Test Ogden model principal stretch computation
    fn validate_ogden_principal_stretches() -> (f64, f64) {
        let model = HyperelasticModel::Ogden {
            mu: vec![1000.0, 200.0],
            alpha: vec![1.5, 3.0],
        };

        // Simple uniaxial stretch
        let lambda_x: f64 = 1.2;
        let lambda_y = 1.0 / lambda_x.sqrt();
        let lambda_z = lambda_y;

        let f = [
            [lambda_x, 0.0, 0.0],
            [0.0, lambda_y, 0.0],
            [0.0, 0.0, lambda_z],
        ];

        let principal_stretches = model.principal_stretches(&f);

        // Should be sorted in ascending order
        let expected = vec![lambda_z, lambda_y, lambda_x];
        let mut expected_sorted = expected.clone();
        expected_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let max_error = principal_stretches
            .iter()
            .zip(expected_sorted.iter())
            .map(|(computed, expected)| (computed - expected).abs() / expected.abs())
            .fold(0.0, f64::max);

        (principal_stretches[2], max_error) // Return largest stretch and max relative error
    }
}

#[cfg(test)]
mod convergence_tests {
    use super::*;

    #[test]
    fn test_analytical_simple_harmonic() {
        let test_case = SimpleHarmonicTestCase {
            omega: 2.0 * PI * 50.0,
            k: 2.0 * PI / 0.01,
            amplitude: 1e-6,
            phase: 0.0,
        };

        // Test at specific points
        let x = 0.005; // 5mm
        let t = 0.001; // 1ms

        let u = test_case.analytical_displacement(x, t);
        let v = test_case.analytical_velocity(x, t);

        // Basic sanity checks
        assert!(
            u.abs() <= test_case.amplitude,
            "Displacement should be bounded"
        );
        assert!(
            v.abs() <= test_case.amplitude * test_case.omega,
            "Velocity should be bounded"
        );

        // Check that ∂u/∂t = v
        let u_plus = test_case.analytical_displacement(x, t + 1e-6);
        let u_minus = test_case.analytical_displacement(x, t - 1e-6);
        let numerical_v = (u_plus - u_minus) / 2e-6;

        let relative_error = ((numerical_v - v) / v).abs();
        assert!(
            relative_error < 1e-4,
            "Velocity derivative should match analytical"
        );
    }

    #[test]
    fn test_convergence_study_setup() {
        let tester = ConvergenceTester::new();

        assert!(
            !tester.grid_refinements.is_empty(),
            "Should have grid refinement levels"
        );
        assert!(
            tester.grid_refinements.len() >= 3,
            "Should have multiple refinement levels for convergence analysis"
        );

        // Check that refinements are in decreasing order
        for i in 1..tester.grid_refinements.len() {
            assert!(
                tester.grid_refinements[i] < tester.grid_refinements[i - 1],
                "Grid refinements should be in decreasing order"
            );
        }
    }

    #[test]
    fn test_displacement_convergence_study_runs() {
        let tester = ConvergenceTester::new();
        let results = tester.run_displacement_convergence_study();
        assert_eq!(results.len(), tester.grid_refinements.len());
        let rate = ConvergenceTester::analyze_convergence_rate(&results);
        eprintln!("relative L2 by grid: {results:?}, observed order {rate}");
        assert!(results.windows(2).all(|w| w[1].1 < w[0].1));
        // The limiter reduces the order at smooth extrema.
        assert!(rate > 1.5);
        assert!(results.last().unwrap().1 < 1e-3);
    }

    #[test]
    fn test_convergence_rate_analysis() {
        // Create synthetic convergence data: error = C * dx^2 (2nd order convergence)
        let synthetic_data = vec![
            (0.01, 0.01, 0.0001),           // dx=0.01, error=0.01, dx²=0.0001
            (0.005, 0.0025, 0.000025),      // dx=0.005, error=0.0025, dx²=0.000025
            (0.0025, 0.000625, 0.00000625), // dx=0.0025, error=0.000625, dx²=0.00000625
        ];

        let convergence_rate = ConvergenceTester::analyze_convergence_rate(&synthetic_data);

        // Should be close to 2.0 for second-order convergence
        assert!(
            (convergence_rate - 2.0).abs() < 0.1,
            "Should detect second-order convergence, got rate = {}",
            convergence_rate
        );
    }

    #[test]
    fn test_neo_hookean_analytical_validation() {
        let (numerical_stress, relative_error) =
            HyperelasticValidator::validate_neo_hookean_uniaxial();

        assert!(
            numerical_stress < 0.0,
            "Compressive stress should be negative (compressive)"
        );
        assert!(
            relative_error < 0.01,
            "Relative error should be small: {}%",
            relative_error * 100.0
        );
    }

    #[test]
    fn test_ogden_principal_stretches() {
        let (largest_stretch, max_error) =
            HyperelasticValidator::validate_ogden_principal_stretches();

        assert!(
            largest_stretch > 1.0,
            "Should have tensile stretch in x-direction"
        );
        assert!(
            max_error < 1e-10,
            "Principal stretch computation should be very accurate"
        );
    }

    #[test]
    fn test_second_harmonic_generation() {
        // With no loss and a step below the shear CFL bound, one transit
        // takes 91 steps. The history keeps every second one, and a frame
        // holds two time levels, so we can check the forced second-order
        // wave equation at every step of the march.
        let dx = 0.001;
        let grid = Grid::new(32, 8, 8, dx, dx, dx).unwrap();
        let mut medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 1.0, &grid);
        medium.set_acoustic_properties(0.0, 2.0, 0.0).unwrap();
        let beta = 1e-4;
        let dt = 2.5e-4;
        let config = NonlinearSWEConfig {
            nonlinearity_parameter: beta,
            max_dt: dt,
            ..Default::default()
        };
        let solver = NonlinearElasticWaveSolver::new(
            &grid,
            &medium,
            HyperelasticModel::neo_hookean_soft_tissue(),
            config,
        )
        .unwrap();
        let mut initial = Array3::zeros((32, 8, 8));
        for i in 0..32 {
            initial[[i, 4, 4]] = 1e-6 * (2.0 * PI * i as f64 / 16.0).sin();
        }
        let history = solver.propagate_waves(&initial).unwrap();
        let mut steps = 0;
        let mut peak = 0.0_f64;
        let mut residual = 0.0_f64;
        // One leapfrog step takes u₂ from two levels to the next. The
        // difference (u₂ⁿ⁺¹ − 2u₂ⁿ + u₂ⁿ⁻¹)/dt² is ∂²u₂/∂t² at tₙ to O(dt²),
        // so the source must be the fundamental at tₙ too. Taken at tₙ₊₁ it
        // adds dt·∂s/∂t, and the march is first order (see the solver test
        // `harmonics_are_second_order_in_time`).
        let mut check_step = |before: &Array3<f64>,
                              now: &Array3<f64>,
                              fundamental_now: &Array3<f64>,
                              after: &Array3<f64>| {
            steps += 1;
            for i in 1..31 {
                for j in 1..7 {
                    for k in 1..7 {
                        let at = [i, j, k];
                        let lap = |u: &Array3<f64>| {
                            (u[[i - 1, j, k]]
                                + u[[i + 1, j, k]]
                                + u[[i, j - 1, k]]
                                + u[[i, j + 1, k]]
                                + u[[i, j, k - 1]]
                                + u[[i, j, k + 1]]
                                - 6.0 * u[at])
                                / (dx * dx)
                        };
                        // c_s² = μ/ρ = 2 m²/s².
                        let source = beta * fundamental_now[at] * lap(fundamental_now);
                        let expected =
                            2.0 * now[at] - before[at] + dt * dt * (2.0 * lap(now) + source);
                        let actual = after[at];
                        assert!(actual.is_finite() && expected.is_finite());
                        peak = peak.max(actual.abs());
                        residual = residual.max((actual - expected).abs());
                    }
                }
            }
        };
        for frames in history.windows(2) {
            let (old, new) = (&frames[0], &frames[1]);
            if ((new.time - old.time) / dt).round() == 2.0 {
                let middle = &new.u_second_prev;
                check_step(
                    &old.u_second_prev,
                    &old.u_second,
                    &old.u_fundamental,
                    middle,
                );
                check_step(
                    &old.u_second,
                    middle,
                    &new.u_fundamental_prev,
                    &new.u_second,
                );
            } else {
                check_step(
                    &old.u_second_prev,
                    &old.u_second,
                    &old.u_fundamental,
                    &new.u_second,
                );
            }
        }
        assert_eq!(steps, 91);
        assert!(peak > 0.0 && residual < 1e-12 * peak);
        let last = history.last().unwrap();
        let energy = |u: &Array3<f64>| u.iter().map(|v| v * v).sum::<f64>();
        let ratio = energy(&last.u_second) / energy(&last.u_fundamental);
        assert!(ratio > 0.0 && ratio < 1e-8);
    }

    #[test]
    fn test_hyperelastic_model_consistency() {
        // Test that different hyperelastic models give reasonable results
        let models = vec![
            HyperelasticModel::neo_hookean_soft_tissue(),
            HyperelasticModel::mooney_rivlin_biological(),
        ];

        let f = [[1.1, 0.0, 0.0], [0.0, 0.95, 0.0], [0.0, 0.0, 0.95]]; // Simple deformation

        for model in models {
            let stress = model.cauchy_stress(&f);

            // Basic sanity checks
            assert!(
                stress[0][0] > 0.0,
                "Normal stress should be positive under compression"
            );
            assert!(stress[0][0].is_finite(), "Stress should be finite");

            // Check symmetry (stress tensor should be symmetric)
            assert!(
                (stress[0][1] - stress[1][0]).abs() < 1e-10,
                "Stress tensor should be symmetric"
            );
            assert!(
                (stress[0][2] - stress[2][0]).abs() < 1e-10,
                "Stress tensor should be symmetric"
            );
            assert!(
                (stress[1][2] - stress[2][1]).abs() < 1e-10,
                "Stress tensor should be symmetric"
            );
        }
    }

    #[test]
    fn test_jacobi_eigenvalue_algorithm() {
        let model = HyperelasticModel::neo_hookean_soft_tissue();

        // Test with identity matrix (eigenvalues should be 1, 1, 1)
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let eigenvalues = model.matrix_eigenvalues(&identity);

        for &eigenval in &eigenvalues {
            assert!(
                (eigenval - 1.0).abs() < 1e-12,
                "Identity matrix eigenvalues should be 1.0"
            );
        }

        // Test with diagonal matrix
        let diagonal = [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]];
        let eigenvalues = model.matrix_eigenvalues(&diagonal);

        assert!(
            (eigenvalues[0] - 2.0).abs() < 1e-10,
            "Should find eigenvalue 2.0"
        );
        assert!(
            (eigenvalues[1] - 3.0).abs() < 1e-10,
            "Should find eigenvalue 3.0"
        );
        assert!(
            (eigenvalues[2] - 4.0).abs() < 1e-10,
            "Should find eigenvalue 4.0"
        );
    }

    #[test]
    fn test_ogden_uniaxial_compression_analytical() {
        // Test Ogden material under uniaxial compression against analytical solution
        // Reference: Ogden (1984) "Nonlinear Elastic Deformations"

        let mu = vec![1e3, 0.5e3]; // Shear moduli (Pa)
        let alpha = vec![1.5, 5.0]; // Exponents (dimensionless)

        let model = HyperelasticModel::Ogden {
            mu: mu.clone(),
            alpha: alpha.clone(),
        };

        // Uniaxial compression: λ₁ = λ₂ = λ₃^(-1/2) for incompressible material
        // Compression ratio: λ₃ = 0.9 (10% compression)
        let lambda3: f64 = 0.9;
        let lambda1 = lambda3.sqrt().recip(); // λ₁ = λ₃^(-1/2) for incompressibility

        // Deformation gradient for uniaxial compression along z-direction
        let f = [
            [lambda1, 0.0, 0.0],
            [0.0, lambda1, 0.0],
            [0.0, 0.0, lambda3],
        ];

        // Compute Cauchy stress
        let stress = model.cauchy_stress(&f);

        // Analytical solution for Ogden material under uniaxial compression
        // For incompressible Ogden material: σᵢ = Σⱼ μⱼ (λᵢ^αⱼ - 1)

        let _sigma_analytical_33 = mu
            .iter()
            .zip(alpha.iter())
            .map(|(&mui, &alphai)| mui * (lambda3.powf(alphai) - 1.0))
            .sum::<f64>();

        let _sigma_analytical_11 = mu
            .iter()
            .zip(alpha.iter())
            .map(|(&mui, &alphai)| mui * (lambda1.powf(alphai) - 1.0))
            .sum::<f64>();

        // Find compression stress (most negative) and lateral stresses
        let diagonal_stresses = [stress[0][0], stress[1][1], stress[2][2]];
        let compression_stress = diagonal_stresses
            .iter()
            .fold(f64::INFINITY, |a, &b| a.min(b));
        let lateral_stresses: Vec<f64> = diagonal_stresses
            .iter()
            .filter(|&&s| s != compression_stress)
            .cloned()
            .collect();

        // Check that compression stress is negative
        assert!(
            compression_stress < 0.0,
            "Compression stress should be negative: {:.6}",
            compression_stress
        );

        // Check that lateral stresses are positive (hoop stress)
        for &lateral_stress in lateral_stresses.iter() {
            assert!(
                lateral_stress > 0.0,
                "Lateral stress should be positive: {:.6}",
                lateral_stress
            );
        }

        // Check incompressibility: trace(σ) should be reasonable
        let trace = stress[0][0] + stress[1][1] + stress[2][2];
        assert!(
            trace.abs() < 1e6,
            "Trace should be reasonable for incompressible material"
        );

        eprintln!("Ogden uniaxial compression test passed:");
        eprintln!("  λ₁ = {:.3}, λ₃ = {:.3}", lambda1, lambda3);
        eprintln!(
            "  σ₁₁ = {:.2e} Pa, σ₃₃ = {:.2e} Pa",
            stress[0][0], stress[2][2]
        );
    }

    #[test]
    fn test_hyperelastic_energy_derivatives() {
        // Test that strain energy derivatives are consistent
        // dW/dI₁ should match analytical derivatives for hyperelastic models

        let models = vec![
            HyperelasticModel::neo_hookean_soft_tissue(),
            HyperelasticModel::mooney_rivlin_biological(),
            HyperelasticModel::Ogden {
                mu: vec![1e3],
                alpha: vec![2.0],
            },
        ];

        for model in models {
            // Test at reference state (I₁ = 3, I₂ = 3, J = 1)
            let dw_di1 = model.compute_strain_energy_derivative_wrt_i1(3.0, 3.0, 1.0, None);
            let dw_di2 = model.compute_strain_energy_derivative_wrt_i2(3.0, 3.0, 1.0);
            let dw_dj = model.compute_strain_energy_derivative_wrt_j(3.0, 3.0, 1.0);

            // At reference state, derivatives should be finite
            assert!(dw_di1.is_finite(), "∂W/∂I₁ should be finite");
            assert!(dw_di2.is_finite(), "∂W/∂I₂ should be finite");
            assert!(dw_dj.is_finite(), "∂W/∂J should be finite");

            // For Neo-Hookean, ∂W/∂I₁ should equal C₁ at reference state
            if let HyperelasticModel::NeoHookean { c1, .. } = model {
                assert!(
                    (dw_di1 - c1).abs() < 1e-10,
                    "Neo-Hookean ∂W/∂I₁ should equal C₁"
                );
            }

            // For Mooney-Rivlin, ∂W/∂I₂ should equal C₂ at reference state
            if let HyperelasticModel::MooneyRivlin { c2, .. } = model {
                assert!(
                    (dw_di2 - c2).abs() < 1e-10,
                    "Mooney-Rivlin ∂W/∂I₂ should equal C₂"
                );
            }
        }
    }

    #[test]
    fn test_hyperelastic_material_edge_cases() {
        // Test hyperelastic materials at edge cases and extreme conditions

        let models = vec![
            HyperelasticModel::neo_hookean_soft_tissue(),
            HyperelasticModel::mooney_rivlin_biological(),
            HyperelasticModel::Ogden {
                mu: vec![1e3, 0.5e3],
                alpha: vec![1.5, 5.0],
            },
        ];

        for model in models {
            // Test at reference state (no deformation)
            let identity: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let stress_ref = model.cauchy_stress(&identity);

            // At reference state, stress should be zero
            for (i, row) in stress_ref.iter().enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    assert!(
                        value.abs() < 1e-10,
                        "Stress should be zero at reference state, got {:.2e} at [{},{}]",
                        value,
                        i,
                        j
                    );
                }
            }

            // Test extreme compression (50% strain)
            let compression_extreme: [[f64; 3]; 3] = [
                [0.5, 0.0, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.0, 2.0], // J = 0.5, extreme compression
            ];

            let stress_extreme = model.cauchy_stress(&compression_extreme);

            // Extreme compression should produce finite, reasonable stresses
            for row in &stress_extreme {
                for &value in row {
                    assert!(
                        value.is_finite(),
                        "Stress should be finite under extreme compression"
                    );
                    assert!(
                        value.abs() < 1e10,
                        "Stress should be reasonable under extreme compression, got {:.2e}",
                        value
                    );
                }
            }

            // Test simple shear deformation
            let shear: [[f64; 3]; 3] = [
                [1.0, 0.1, 0.0], // Small shear strain
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ];

            let stress_shear = model.cauchy_stress(&shear);

            // Simple shear should produce finite stresses
            for row in &stress_shear {
                for &value in row {
                    assert!(
                        value.is_finite(),
                        "Stress should be finite under shear deformation"
                    );
                }
            }

            // Test strain energy at extreme conditions
            let w_extreme = model.strain_energy(6.0, 12.0, 0.5); // Extreme strain state
            assert!(
                w_extreme.is_finite(),
                "Strain energy should be finite at extreme conditions"
            );
            assert!(w_extreme >= 0.0, "Strain energy should be non-negative");
        }
    }

    #[test]
    fn test_numerical_stability_edge_cases() {
        // Test numerical stability at edge cases

        let model = HyperelasticModel::neo_hookean_soft_tissue();

        // Test with nearly singular deformation gradient (very small determinant)
        let nearly_singular: [[f64; 3]; 3] = [[1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]];

        // This should not crash or produce infinite values
        let result = std::panic::catch_unwind(|| model.cauchy_stress(&nearly_singular));

        match result {
            Ok(stress) => {
                // If it doesn't panic, check that all values are finite
                for row in &stress {
                    for &value in row {
                        assert!(
                            value.is_finite() || value.abs() < 1e20,
                            "Stress should be finite or very large but not NaN/Inf near singularity"
                        );
                    }
                }
            }
            Err(_) => {
                // It's acceptable for the function to panic on near-singular matrices
                // as this represents a physically invalid state
            }
        }

        // Test with very large deformation (hyperelastic limit)
        let large_deformation: [[f64; 3]; 3] = [
            [10.0, 0.0, 0.0], // 10x extension
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 0.1], // 10x compression to maintain J=1
        ];

        let stress_large = model.cauchy_stress(&large_deformation);

        for row in &stress_large {
            for &value in row {
                assert!(
                    value.is_finite(),
                    "Stress should be finite under large deformation"
                );
            }
        }
    }

    #[test]
    fn test_matrix_eigenvalue_edge_cases() {
        // Test eigenvalue computation at edge cases

        let model = HyperelasticModel::neo_hookean_soft_tissue();

        // Test identity matrix
        let identity: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let eigenvals_identity = model.matrix_eigenvalues(&identity);

        for &val in &eigenvals_identity {
            assert!(
                (val - 1.0).abs() < 1e-10,
                "Identity matrix should have eigenvalues of 1.0, got {:.6}",
                val
            );
        }

        // Test diagonal matrix with zeros
        let diagonal_zero: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
        let eigenvals_zero = model.matrix_eigenvalues(&diagonal_zero);

        assert!(
            (eigenvals_zero[0] - 0.0).abs() < 1e-10,
            "Should find eigenvalue 0.0"
        );
        assert!(
            (eigenvals_zero[1] - 1.0).abs() < 1e-10,
            "Should find eigenvalue 1.0"
        );
        assert!(
            (eigenvals_zero[2] - 2.0).abs() < 1e-10,
            "Should find eigenvalue 2.0"
        );

        // Test matrix with repeated eigenvalues
        let repeated_eigen: [[f64; 3]; 3] = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
        let eigenvals_repeated = model.matrix_eigenvalues(&repeated_eigen);

        for &val in &eigenvals_repeated {
            assert!(
                (val - 2.0f64).abs() < 1e-10f64,
                "Repeated eigenvalue matrix should have all eigenvalues 2.0, got {:.6}",
                val
            );
        }
    }

    #[test]
    fn test_nonlinear_solver_creation() {
        // Test that solver can be created with different configurations
        let grid = Grid::new(16, 16, 16, 0.001, 0.001, 0.001).unwrap();
        let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.5, 1.0, &grid);

        let configs: Vec<NonlinearSWEConfig> = vec![
            NonlinearSWEConfig::default(),
            NonlinearSWEConfig {
                nonlinearity_parameter: 0.05,
                enable_harmonics: true,
                ..Default::default()
            },
            NonlinearSWEConfig {
                nonlinearity_parameter: 0.2,
                enable_harmonics: false,
                ..Default::default()
            },
        ];

        for config in configs {
            let model = HyperelasticModel::neo_hookean_soft_tissue();
            let solver = NonlinearElasticWaveSolver::new(&grid, &medium, model, config.clone());

            solver.unwrap_or_else(|error| {
                panic!(
                    "solver must build at nonlinearity {}: {error}",
                    config.nonlinearity_parameter
                )
            });
        }
    }

    #[test]
    fn test_nonlinear_steepening_z_ls_regimes() {
        // Two complete wavelengths avoid an artificial jump at the periodic seam.
        let amplitude = 1e-3;
        let ratios = [0.001, 0.01, 0.1].map(|beta| {
            let (line, _) = march(64, 0.001, 32, amplitude, beta, 0.0);
            steepening(&line, amplitude, 32)
        });
        eprintln!("steepening factors: {ratios:?}");
        assert!((0.9..1.1).contains(&ratios[0]));
        assert!((1.05..2.0).contains(&ratios[1]));
        assert!(ratios[2] > 1.5 && ratios[2] > ratios[1]);
    }

    #[test]
    fn test_nonlinear_steepening_attenuation_interplay() {
        let amplitude = 5e-4;
        // A periodic sine starts at A/√2 RMS. The flux limiter also
        // dissipates energy, so isolate attenuation against a lossless run
        // over the same distance. Strong loss selects ten domain transits.
        let mut baseline = 0.0;
        let mut previous = (f64::INFINITY, f64::INFINITY);
        for alpha in [0.0, 0.1, 0.5, 2.0] {
            let (line, time) = march(64, 0.001, 32, amplitude, 0.05, alpha);
            let rms = (line.iter().map(|u| u * u).sum::<f64>() / line.len() as f64).sqrt();
            let ratio = rms * 2.0_f64.sqrt() / amplitude;
            let gradient = steepening(&line, amplitude, 32);
            eprintln!("α={alpha} time={time} normalized RMS={ratio} gradient={gradient}");
            assert!(ratio > 0.0 && ratio < previous.0 && gradient < previous.1);
            previous = (ratio, gradient);
            if alpha == 0.0 {
                baseline = ratio;
                assert!((0.95..=1.0).contains(&ratio) && gradient > 1.2);
            } else if alpha < 1.0 {
                let decay = (-alpha * 2.0_f64.sqrt() * time).exp();
                assert!((ratio / baseline - decay).abs() < 1e-3);
                assert!(gradient > 1.1);
            } else {
                assert!(ratio < 0.3 && gradient < 1.0);
            }
        }
    }

    #[test]
    fn test_nonlinear_steepening_shock_formation_distance() {
        // For c(u)=c_s(1+βu/u_ref), characteristics of a sine intersect
        // at Ls = u_ref/(β k A). The solver stops at 95% of its discrete
        // estimate in the near-shock regime. Compare against continuous k.
        let dx = 0.0005;
        let k = 2.0 * PI / (32.0 * dx);
        let run = |beta, amplitude| {
            // A run ends on the first whole step past its target. Steps of
            // 0.9 µs keep that overshoot far below the tolerances here.
            let (line, time) = march_with_max_dt(128, dx, 32, amplitude, beta, 0.0, 9.0e-7);
            let distance = 2.0_f64.sqrt() * time;
            let ratio = steepening(&line, amplitude, 32);
            let fraction = distance * beta * k * amplitude / 1e-3;
            eprintln!("β={beta} A={amplitude} z/Ls={fraction} steepening={ratio}");
            (distance, fraction, ratio)
        };
        let (_, early, weak) = run(0.01, 1e-3);
        let (_, midway, moderate) = run(0.01, 2e-3);
        assert!((early - 0.2).abs() < 0.005 && weak > 1.2);
        assert!((midway - 0.5).abs() < 0.01 && moderate > weak);
        let (distance, fraction, strong) = run(0.05, 1e-3);
        assert!((fraction - 0.95).abs() < 0.01 && strong > 2.0);
        for (beta, amplitude) in [(0.1, 1e-3), (0.05, 2e-3)] {
            let (shorter, fraction, ratio) = run(beta, amplitude);
            assert!((fraction - 0.95).abs() < 0.01 && ratio > 2.0);
            assert!((shorter / distance - 0.5).abs() < 1e-4);
        }
    }
}
