//! Therapy calculator orchestration

use kwavers_core::constants::fundamental::DENSITY_TISSUE;
use kwavers_core::constants::medical::{BLOOD_SPECIFIC_HEAT, TISSUE_PERFUSION_RATE};
use kwavers_core::constants::numerical::{MHZ_TO_HZ, MPA_TO_PA};
use kwavers_core::constants::thermodynamic::BODY_TEMPERATURE_C;
use kwavers_core::constants::tissue_thermal::SPECIFIC_HEAT_TISSUE;
use kwavers_core::error::KwaversResult;
use kwavers_core::traversal::zip_mut_indexed;
use kwavers_grid::Grid;
use kwavers_medium::properties::ThermalPropertyData;
use kwavers_medium::Medium;
use kwavers_physics::therapy::types::{
    DomainTherapyModality, DomainTherapyParameters, DomainTreatmentMetrics,
};
use kwavers_solver::forward::thermal::PennesSolver;
use leto::Array3;
use std::sync::Arc;

/// Main therapy calculator
#[derive(Debug)]
pub struct TherapyCalculator {
    /// Treatment modality
    pub modality: DomainTherapyModality,
    /// Treatment parameters
    pub parameters: DomainTherapyParameters,
    /// Thermal calculator (optional)
    pub thermal: Option<PennesSolver>,
    /// Treatment metrics
    pub metrics: DomainTreatmentMetrics,
    /// Grid reference
    grid_shape: (usize, usize, usize),
}

impl TherapyCalculator {
    /// Create a new therapy calculator
    /// # Panics
    /// - Panics if `Valid thermal properties`.
    ///
    pub fn new(
        modality: DomainTherapyModality,
        parameters: DomainTherapyParameters,
        grid: &Grid,
    ) -> Self {
        // Initialize components based on modality
        let thermal = if modality.has_thermal_effects() {
            let properties = ThermalPropertyData::new(
                0.5,                         // conductivity (W/m/K)
                SPECIFIC_HEAT_TISSUE,        // specific_heat (J/kg/K)
                DENSITY_TISSUE,              // density (kg/m³)
                Some(TISSUE_PERFUSION_RATE), // blood_perfusion (1/s)
                Some(BLOOD_SPECIFIC_HEAT),   // blood_specific_heat (J/kg/K)
            )
            .expect("Valid thermal properties");
            let arterial_temperature = BODY_TEMPERATURE_C;
            let metabolic_heat = 420.0; // W/m³
            PennesSolver::new(
                grid.nx,
                grid.ny,
                grid.nz,
                grid.dx,
                grid.dy,
                grid.dz,
                0.001, // dt = 1ms
                properties,
                arterial_temperature,
                metabolic_heat,
            )
            .ok()
        } else {
            None
        };

        Self {
            modality,
            parameters,
            thermal,
            metrics: DomainTreatmentMetrics::default(),
            grid_shape: (grid.nx, grid.ny, grid.nz),
        }
    }

    /// Calculate therapy effects
    ///
    /// The thermal solver owns the temperature state: on return, the solved
    /// field is written back into `temperature`, so the thermal dose, peak
    /// temperature, and the caller's field all describe the temperature the
    /// solver actually computed over the full `dt`. The solver is sub-stepped
    /// at its own (stability-validated) internal time step until the caller's
    /// `dt` is covered, so one call advances the thermal state by `dt`, not
    /// by a single solver step.
    /// # Errors
    /// - Propagates errors returned by called functions.
    ///
    pub fn calculate(
        &mut self,
        pressure: &Array3<f64>,
        temperature: &mut Array3<f64>,
        dt: f64,
        medium: &Arc<dyn Medium>,
        grid: &Grid,
    ) -> KwaversResult<()> {
        // Calculate thermal effects if applicable
        if self.thermal.is_some() {
            // Calculate heat source from acoustic absorption
            let heat_source = self.calculate_heat_source(pressure, medium, grid)?;

            // Update temperature, then write the solved field back to the
            // caller before dose/peak metrics are evaluated on it.
            if let Some(ref mut thermal_calc) = self.thermal {
                Self::advance_thermal(thermal_calc, &heat_source, dt)?;
                temperature.assign(thermal_calc.get_temperature());
            }

            // Update thermal dose
            self.metrics.thermal_dose +=
                DomainTreatmentMetrics::calculate_thermal_dose(temperature, dt)?;
            self.metrics.update_peak_temperature(temperature);
        }

        // Update safety and efficiency metrics
        self.metrics.calculate_safety_index();
        self.metrics.calculate_efficiency(self.get_target_dose());

        Ok(())
    }

    /// Advance the thermal solver by the caller's `dt`, sub-stepping at the
    /// solver's internal time step (the final sub-step is shortened to land
    /// exactly on `dt`, and the internal step is restored afterwards).
    /// # Errors
    /// - Returns [`Err`] if `dt` is negative or non-finite, or if a shortened
    ///   sub-step fails the solver's stability validation.
    ///
    fn advance_thermal(
        thermal_calc: &mut PennesSolver,
        heat_source: &Array3<f64>,
        dt: f64,
    ) -> KwaversResult<()> {
        if dt == 0.0 {
            return Ok(());
        }
        if !dt.is_finite() || dt < 0.0 {
            return Err(kwavers_core::error::KwaversError::InvalidInput(format!(
                "TherapyCalculator::calculate requires a finite, non-negative dt, got {dt}"
            )));
        }

        let internal_dt = thermal_calc.dt();
        let mut remaining = dt;
        while remaining > 0.0 {
            let step_dt = remaining.min(internal_dt);
            if step_dt != thermal_calc.dt() {
                thermal_calc
                    .set_dt(step_dt)
                    .map_err(kwavers_core::error::KwaversError::InvalidInput)?;
            }
            thermal_calc.step(heat_source);
            remaining -= step_dt;
        }
        if thermal_calc.dt() != internal_dt {
            thermal_calc
                .set_dt(internal_dt)
                .map_err(kwavers_core::error::KwaversError::InvalidInput)?;
        }
        Ok(())
    }

    /// Calculate heat source from acoustic absorption
    ///
    /// `pressure` is the **peak acoustic pressure amplitude** (Pa), not an
    /// instantaneous pressure sample: the intensity is formed as
    /// `I = p²/(2ρc)`, the cycle-averaged intensity of a sinusoid whose peak
    /// amplitude is `p`. Passing an instantaneous pressure field would bias
    /// the heat source by the waveform's crest statistics.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn calculate_heat_source(
        &self,
        pressure: &Array3<f64>,
        medium: &Arc<dyn Medium>,
        grid: &Grid,
    ) -> KwaversResult<Array3<f64>> {
        let mut heat_source = Array3::zeros(self.grid_shape);

        // Q = 2 * α * I, where I = p²/(2*ρ*c)
        zip_mut_indexed(
            heat_source.view_mut(),
            pressure.view(),
            |[i, j, k], q, &p| {
                let (x, y, z) = grid.coords(i, j, k);

                let rho = kwavers_medium::density_at(medium.as_ref(), x, y, z, grid).into_base();
                let c = kwavers_medium::sound_speed_at(medium.as_ref(), x, y, z, grid).into_base();
                let alpha = kwavers_medium::AcousticProperties::absorption_coefficient(
                    medium.as_ref(),
                    x,
                    y,
                    z,
                    grid,
                    self.parameters.frequency,
                )
                .into_base();

                // Acoustic intensity
                let intensity = p * p / (2.0 * rho * c);

                // Heat generation rate [W/m³]
                *q = 2.0 * alpha * intensity;
            },
        );

        Ok(heat_source)
    }

    /// Get target dose based on modality
    fn get_target_dose(&self) -> f64 {
        match self.modality {
            DomainTherapyModality::HIFU => 240.0, // 240 CEM43 for ablation
            DomainTherapyModality::LIFU => 0.0,   // No thermal goal
            DomainTherapyModality::Histotripsy => 0.0, // Mechanical disruption
            DomainTherapyModality::BBBOpening => 0.0, // Mechanical opening
            _ => 10.0,                            // Default mild hyperthermia
        }
    }

    /// Check if treatment is complete
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.metrics.is_successful(self.get_target_dose(), 0.8)
    }

    /// Get treatment summary
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "Therapy: {:?}\n\
             Frequency: {:.1} MHz\n\
             Pressure: {:.1} MPa\n\
             Duration: {:.1} s\n\
             {}",
            self.modality,
            self.parameters.frequency / MHZ_TO_HZ,
            self.parameters.peak_negative_pressure / MPA_TO_PA,
            self.parameters.treatment_duration,
            self.metrics.summary()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_medium::HomogeneousMedium;

    #[test]
    fn heat_source_matches_absorbed_intensity_formula() {
        let grid = Grid::new(2, 2, 1, 1.0e-3, 1.0e-3, 1.0e-3).unwrap();
        let density = 1_000.0;
        let sound_speed = 1_500.0;
        let absorption = 3.0;
        let mut medium = HomogeneousMedium::new(density, sound_speed, 0.0, 0.0, &grid);
        medium
            .set_acoustic_properties(absorption, 0.0, 5.0)
            .unwrap();
        let medium: Arc<dyn Medium> = Arc::new(medium);
        let parameters = DomainTherapyParameters::new(1.0e6, 1.0e6, 1.0);
        let calculator = TherapyCalculator::new(DomainTherapyModality::HIFU, parameters, &grid);
        let pressure =
            Array3::from_shape_vec((grid.nx, grid.ny, grid.nz), vec![0.0, 10.0, 20.0, 30.0])
                .unwrap();

        let heat_source = calculator
            .calculate_heat_source(&pressure, &medium, &grid)
            .unwrap();
        // Q = 2αI with I = p²/(2ρc), i.e. Q = α·p²/(ρc), where α is the
        // typed Np/m value: the stored 3.0 dB/(cm·MHz^y) prefactor converted
        // × DB_TO_NP [Np/dB] × 100 [cm/m] (Szabo 1994; y = 0 here).
        use kwavers_core::constants::acoustic_parameters::DB_TO_NP;
        let alpha_np_m = absorption * DB_TO_NP * 100.0;
        let expected = pressure.mapv(|p| alpha_np_m * p * p / (density * sound_speed));

        // Exact equality is not expected: the calculator forms Q = 2αI with
        // I = p²/(2ρc), a different operation order from the α·p²/(ρc) closed
        // form below. Agreement must hold to 1e-12 relative.
        for (got, want) in heat_source.iter().zip(expected.iter()) {
            assert!(
                (got / want - 1.0).abs() <= 1e-12 || (got == want),
                "Q mismatch: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn calculate_writes_back_solved_temperature_and_advances_full_dt() {
        let grid = Grid::new(4, 4, 4, 1.0e-3, 1.0e-3, 1.0e-3).unwrap();
        let density = 1_000.0;
        let sound_speed = 1_500.0;
        let absorption = 3.0;
        let mut medium = HomogeneousMedium::new(density, sound_speed, 0.0, 0.0, &grid);
        medium
            .set_acoustic_properties(absorption, 0.0, 5.0)
            .unwrap();
        let medium: Arc<dyn Medium> = Arc::new(medium);
        let parameters = DomainTherapyParameters::new(1.0e6, 1.0e6, 1.0);
        let mut calculator = TherapyCalculator::new(DomainTherapyModality::HIFU, parameters, &grid);

        // Uniform peak-amplitude pressure → uniform heat source
        // Q = α·p²/(ρc), α the typed Np/m value (see the heat-source test).
        use kwavers_core::constants::acoustic_parameters::DB_TO_NP;
        let alpha_np_m = absorption * DB_TO_NP * 100.0;
        // Peak pressure chosen so Q = α·p²/(ρc) ≈ 1e8 W/m³.
        let peak_pressure = 2_084_000.0;
        let pressure = Array3::from_elem((4, 4, 4), peak_pressure);
        let heat_source_q = alpha_np_m * peak_pressure * peak_pressure / (density * sound_speed);

        let mut temperature = Array3::from_elem((4, 4, 4), BODY_TEMPERATURE_C);
        let dt = 0.1;
        for _ in 0..10 {
            calculator
                .calculate(&pressure, &mut temperature, dt, &medium, &grid)
                .unwrap();
        }

        // Over the full 10 × 0.1 s the caller-visible field must rise by
        // ≈ Q/(ρ·c_p) × 1 s (≈ 26.5 K for Q ≈ 1e8 W/m³). Perfusion,
        // metabolic heat, and diffusion of a uniform field perturb this by
        // < 0.1%. Before the fix the field never changed (the solved
        // temperature was never written back) and each call advanced the
        // solver by only its 1 ms internal step.
        let expected_rise = heat_source_q / (DENSITY_TISSUE * SPECIFIC_HEAT_TISSUE) * (10.0 * dt);
        let centre_rise = temperature[[2, 2, 2]] - BODY_TEMPERATURE_C;
        assert!(
            centre_rise > 0.9 * expected_rise && centre_rise < 1.1 * expected_rise,
            "caller field rise {centre_rise} K, expected ≈ {expected_rise} K"
        );
        assert!(
            calculator.metrics.peak_temperature > BODY_TEMPERATURE_C + 0.9 * expected_rise,
            "peak temperature {} °C does not reflect the solved field",
            calculator.metrics.peak_temperature
        );
        assert!(
            calculator.metrics.thermal_dose > 100.0,
            "thermal dose {} CEM43 does not reflect the solved field",
            calculator.metrics.thermal_dose
        );
    }
}
