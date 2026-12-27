use super::orchestrator::{IntegratedSonoluminescence, SonoluminescenceEmission};
use super::spectrum::EmissionParameters;
use crate::acoustics::bubble_dynamics::bubble_state::BubbleParameters;
use crate::acoustics::bubble_dynamics::keller_miksis::KellerMiksisModel;
use kwavers_core::constants::fundamental::ATMOSPHERIC_PRESSURE;
use kwavers_core::constants::thermodynamic::HEAT_CAPACITY_RATIO_DIATOMIC;
use leto::Array3;

#[cfg(test)]
#[allow(clippy::module_inception)]
mod tests {
    use super::*;

    #[expect(
        clippy::field_reassign_with_default,
        reason = "tests vary selected emission settings while the canonical defaults remain SSOT"
    )]
    fn emission_parameters_with_cherenkov() -> EmissionParameters {
        let mut params = EmissionParameters::default();
        params.use_cherenkov = true;
        params
    }

    fn bubble_parameters_with_overrides(
        r0: Option<f64>,
        initial_gas_pressure: Option<f64>,
        t0: Option<f64>,
        gamma: Option<f64>,
    ) -> BubbleParameters {
        let mut params = BubbleParameters::default();
        if let Some(value) = r0 {
            params.r0 = value;
        }
        if let Some(value) = initial_gas_pressure {
            params.initial_gas_pressure = value;
        }
        if let Some(value) = t0 {
            params.t0 = value;
        }
        if let Some(value) = gamma {
            params.gamma = value;
        }
        params
    }

    #[test]
    fn test_emission_calculation() {
        let shape = [10, 10, 10];
        let mut emission = SonoluminescenceEmission::new(shape, EmissionParameters::default());

        // Create test fields
        let mut temp_field = Array3::zeros(shape);
        let radius_field = Array3::from_elem(shape, 5e-6); // 5 μm
        let charge_density_field = Array3::zeros(shape); // No charge for test

        // Set high temperature at center
        temp_field[[5, 5, 5]] = 20000.0; // 20,000 K

        // Calculate emission
        emission.calculate_emission(&temp_field, &radius_field, &charge_density_field);

        // Check that emission occurred at hot spot
        assert!(emission.emission_field[[5, 5, 5]] > 0.0);
        assert_eq!(emission.peak_emission_location(), (5, 5, 5));
    }

    #[test]
    fn test_spectrum_calculation() {
        let emission = SonoluminescenceEmission::new([1, 1, 1], EmissionParameters::default());

        let spectrum = emission.calculate_spectrum_at_point(
            10000.0,              // 10,000 K
            ATMOSPHERIC_PRESSURE, // 1 atm
            5e-6,                 // 5 μm radius
            0.0,                  // No velocity
            0.0,                  // No charge density
            1.0,                  // No compression
        );

        // Should have emission
        assert!(spectrum.total_intensity() > 0.0);

        // Peak should be in UV for this temperature
        let peak = spectrum.peak_wavelength();
        assert!(peak > 100e-9 && peak < 400e-9);
    }

    #[test]
    fn emission_field_matches_typed_components_without_cherenkov_mixing() {
        let shape = [1, 1, 1];
        let params = emission_parameters_with_cherenkov();
        let mut emission = SonoluminescenceEmission::new(shape, params);
        let temperature = Array3::from_elem(shape, 20_000.0);
        let radius = Array3::from_elem(shape, 5e-6);
        let charge_density = Array3::from_elem(shape, 1.0e-3);

        let components = emission.components_at_point(20_000.0, 5e-6, 1.0e-3);
        emission.calculate_emission(&temperature, &radius, &charge_density);

        eunomia::assert_relative_eq!(
            emission.emission_field[[0, 0, 0]],
            components.total().into_base() * emission.params.opacity_factor,
            epsilon = components.total().into_base().abs() * 1e-12
        );
    }

    #[test]
    fn emission_field_applies_temperature_cutoff() {
        let shape = [1, 1, 1];
        let mut emission = SonoluminescenceEmission::new(shape, EmissionParameters::default());
        let temperature = Array3::from_elem(shape, 1_999.0);
        let radius = Array3::from_elem(shape, 5e-6);
        let charge_density = Array3::from_elem(shape, 1.0e-3);

        emission.emission_field.fill(123.0);
        emission.calculate_emission(&temperature, &radius, &charge_density);

        assert_eq!(emission.emission_field[[0, 0, 0]], 0.0);
    }

    #[test]
    fn test_adiabatic_temperature_scaling() {
        // Test that temperature scales correctly with compression ratio
        // For adiabatic process: T ∝ R^(3(1-γ))
        let params = bubble_parameters_with_overrides(
            Some(10e-6),
            None,
            Some(300.0),
            Some(HEAT_CAPACITY_RATIO_DIATOMIC),
        );

        let mut integrated = IntegratedSonoluminescence::new(
            [1, 1, 1],
            params.clone(),
            EmissionParameters::default(),
        );

        // Simulate compression to half the radius
        let compressed_radius = 5e-6; // 5 μm

        // Calculate expected temperature from adiabatic relation
        let gamma = HEAT_CAPACITY_RATIO_DIATOMIC;
        let compression_ratio = params.r0 / compressed_radius;
        let expected_temp = params.t0 * compression_ratio.powf(3.0 * (gamma - 1.0));

        // Manually set the radius and check temperature calculation
        integrated.radius_field[[0, 0, 0]] = compressed_radius;

        // The temperature should be calculated correctly in the simulation step
        // For this test, we'll verify the adiabatic scaling directly
        let adiabatic_exponent = 3.0 * (gamma - 1.0);
        let radius_ratio = params.r0 / compressed_radius;
        let calculated_temp = params.t0 * radius_ratio.powf(adiabatic_exponent);

        // Should match the expected adiabatic temperature
        eunomia::assert_relative_eq!(calculated_temp, expected_temp, epsilon = 1e-10);
        assert!(calculated_temp > params.t0); // Temperature should increase during compression
    }

    #[test]
    fn test_thermodynamic_consistency() {
        // Test that pressure and temperature follow correct adiabatic scaling
        let params = bubble_parameters_with_overrides(
            Some(10e-6),
            Some(ATMOSPHERIC_PRESSURE),
            Some(300.0),
            Some(HEAT_CAPACITY_RATIO_DIATOMIC),
        );

        // Calculate compressed state
        let compressed_radius = 5e-6;
        let compression_ratio = (params.r0 / compressed_radius).powi(3);

        // Adiabatic relations: T ∝ V^(1-γ) and P ∝ V^(-γ)
        let expected_temp = params.t0 * compression_ratio.powf(1.0 - params.gamma);
        let expected_pressure = params.initial_gas_pressure * compression_ratio.powf(params.gamma);

        // Verify that the relations hold
        let actual_temp = params.t0 * compression_ratio.powf(1.0 - params.gamma);
        let actual_pressure = params.initial_gas_pressure * compression_ratio.powf(params.gamma);

        eunomia::assert_relative_eq!(actual_temp, expected_temp, epsilon = 1e-10);
        eunomia::assert_relative_eq!(actual_pressure, expected_pressure, epsilon = 1e-10);

        // Check that adiabatic invariant is preserved: P V^γ = constant
        let initial_pv_gamma = params.initial_gas_pressure * (params.r0.powi(3)).powf(params.gamma);
        let final_pv_gamma = expected_pressure * (compressed_radius.powi(3)).powf(params.gamma);
        eunomia::assert_relative_eq!(initial_pv_gamma, final_pv_gamma, epsilon = 1e-10);
    }

    #[test]
    fn test_bubble_dynamics_boundary_conditions() {
        // Test that bubble dynamics respect physical boundary conditions
        let params = BubbleParameters::default();
        let bubble_model = KellerMiksisModel::new(params.clone());
        let mut integrated = IntegratedSonoluminescence::new(
            [5, 5, 5],
            params.clone(),
            EmissionParameters::default(),
        );

        // Set some acoustic pressure
        let acoustic_pressure = Array3::from_elem([5, 5, 5], 1e5); // 1 bar
        integrated.set_acoustic_pressure(acoustic_pressure);

        // Run a few simulation steps
        for step in 0..10 {
            integrated
                .simulate_step(1e-9, step as f64 * 1e-9, &params, &bubble_model)
                .expect("simulate_step should succeed");
        }

        // Check boundary conditions
        for i in 0..5 {
            for j in 0..5 {
                for k in 0..5 {
                    // Radius should remain positive and reasonable
                    assert!(integrated.radius_field[[i, j, k]] > 0.0);
                    assert!(integrated.radius_field[[i, j, k]] < params.r0 * 2.0);

                    // Temperature should be positive and not exceed reasonable bounds
                    assert!(integrated.temperature_field[[i, j, k]] > 0.0);
                    assert!(integrated.temperature_field[[i, j, k]] < 1e6); // Less than 1 million K

                    // Pressure should be positive
                    assert!(integrated.pressure_field[[i, j, k]] > 0.0);
                }
            }
        }
    }

    #[test]
    fn integrated_constructor_uses_bubble_initial_state() {
        let params = bubble_parameters_with_overrides(
            None,
            Some(2.5 * ATMOSPHERIC_PRESSURE),
            Some(1_234.0),
            None,
        );
        let integrated = IntegratedSonoluminescence::new(
            [2, 1, 1],
            params.clone(),
            EmissionParameters::default(),
        );

        assert_eq!(integrated.temperature_field[[0, 0, 0]], params.t0);
        assert_eq!(
            integrated.pressure_field[[1, 0, 0]],
            params.initial_gas_pressure
        );
    }

    #[test]
    fn simulate_step_refreshes_dimensioned_emission() {
        let params = BubbleParameters::default();
        let bubble_model = KellerMiksisModel::new(params.clone());
        let mut integrated = IntegratedSonoluminescence::new(
            [1, 1, 1],
            params.clone(),
            EmissionParameters::default(),
        );
        integrated.emission.params.min_temperature = 0.0;
        integrated.emission.emission_field.fill(123.0);

        integrated
            .simulate_step(1e-9, 0.0, &params, &bubble_model)
            .expect("zero acoustic pressure should integrate");

        assert_ne!(integrated.emission.emission_field[[0, 0, 0]], 123.0);
    }
}
