//! Therapy calculator orchestration

use eunomia::convert::IntegerTarget;
use eunomia::F64;
use kwavers_core::constants::fundamental::DENSITY_TISSUE;
use kwavers_core::constants::medical::{BLOOD_SPECIFIC_HEAT, TISSUE_PERFUSION_RATE};
use kwavers_core::constants::numerical::{MHZ_TO_HZ, MPA_TO_PA};
use kwavers_core::constants::thermodynamic::BODY_TEMPERATURE_C;
use kwavers_core::constants::tissue_thermal::SPECIFIC_HEAT_TISSUE;
use kwavers_core::error::{KwaversError, KwaversResult};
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

// Bound work per call; longer histories must be partitioned by the caller.
const MAX_THERMAL_SUBSTEPS: usize = 1_000_000;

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
    grid_spacing: [f64; 3],
}

impl TherapyCalculator {
    /// Create a new therapy calculator
    /// # Errors
    /// Rejects an unsupported thermal grid or unrepresentable stability bound.
    ///
    pub fn new(
        modality: DomainTherapyModality,
        parameters: DomainTherapyParameters,
        grid: &Grid,
    ) -> KwaversResult<Self> {
        // Initialize components based on modality
        let thermal = if modality.has_thermal_effects() {
            if [grid.nx, grid.ny, grid.nz].iter().any(|&n| n < 3)
                || [grid.dx, grid.dy, grid.dz]
                    .iter()
                    .any(|h| !h.is_finite() || *h <= 0.0)
            {
                return Err(KwaversError::InvalidInput(
                    "Therapy Pennes grid requires at least three points per axis and positive finite spacing".to_owned(),
                ));
            }
            let properties = ThermalPropertyData::new(
                0.5,                         // conductivity (W/m/K)
                SPECIFIC_HEAT_TISSUE,        // specific_heat (J/kg/K)
                DENSITY_TISSUE,              // density (kg/m³)
                Some(TISSUE_PERFUSION_RATE), // blood_perfusion (1/s)
                Some(BLOOD_SPECIFIC_HEAT),   // blood_specific_heat (J/kg/K)
            )
            .map_err(|error| KwaversError::InvalidInput(format!("Thermal properties: {error}")))?;
            let inverse_spacing_sq = [grid.dx, grid.dy, grid.dz]
                .into_iter()
                .map(|h| 1.0 / (h * h))
                .sum::<f64>();
            let diffusion_rate = properties.thermal_diffusivity() * inverse_spacing_sq;
            let stable_dt = (0.49 / diffusion_rate).min(0.001);
            if !diffusion_rate.is_finite() || diffusion_rate <= 0.0 || stable_dt <= 0.0 {
                return Err(KwaversError::InvalidInput(
                    "Therapy Pennes stability bound is not representable".to_owned(),
                ));
            }
            let arterial_temperature = BODY_TEMPERATURE_C;
            let metabolic_heat = 420.0; // W/m³
            Some(
                PennesSolver::new(
                    grid.nx,
                    grid.ny,
                    grid.nz,
                    grid.dx,
                    grid.dy,
                    grid.dz,
                    stable_dt,
                    properties,
                    arterial_temperature,
                    metabolic_heat,
                )
                .map_err(|error| {
                    KwaversError::InvalidInput(format!("Therapy Pennes initialization: {error}"))
                })?,
            )
        } else {
            None
        };

        Ok(Self {
            modality,
            parameters,
            thermal,
            metrics: DomainTreatmentMetrics::default(),
            grid_shape: (grid.nx, grid.ny, grid.nz),
            grid_spacing: [grid.dx, grid.dy, grid.dz],
        })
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
        if !dt.is_finite() || dt < 0.0 {
            return Err(KwaversError::InvalidInput(
                "Therapy duration must be finite and nonnegative".to_owned(),
            ));
        }
        if dt == 0.0 {
            return Ok(());
        }
        if self.modality.has_thermal_effects() {
            let thermal = self.thermal.as_ref().ok_or_else(|| {
                KwaversError::InvalidInput("Therapy thermal solver is unavailable".to_owned())
            })?;
            let [nx, ny, nz] = pressure.shape();
            if (nx, ny, nz) != self.grid_shape
                || temperature.shape() != pressure.shape()
                || (grid.nx, grid.ny, grid.nz) != self.grid_shape
                || [grid.dx, grid.dy, grid.dz] != self.grid_spacing
                || thermal.get_temperature().shape() != pressure.shape()
            {
                return Err(KwaversError::InvalidInput(
                    "Therapy grid and field shapes or spacing do not match".to_owned(),
                ));
            }
            let schedule = Self::thermal_schedule(thermal.dt(), dt)?;
            let heat_source = self.calculate_heat_source(pressure, medium, grid)?;
            if heat_source.iter().any(|q| !q.is_finite() || *q < 0.0) {
                return Err(KwaversError::InvalidInput(
                    "Therapy heat source must be finite and nonnegative".to_owned(),
                ));
            }

            // Commit the temperature and dose together, only after successful
            // validation of every accepted step.
            let mut candidate = thermal.clone();
            let mut metrics = self.metrics.clone();
            Self::advance_thermal(&mut candidate, &heat_source, schedule, &mut metrics)?;
            temperature.assign(candidate.get_temperature());
            self.thermal = Some(candidate);
            self.metrics = metrics;
        }

        self.metrics.calculate_safety_index();
        self.metrics.calculate_efficiency(self.get_target_dose());
        Ok(())
    }

    fn thermal_schedule(internal_dt: f64, dt: f64) -> KwaversResult<(usize, f64)> {
        let quotient = dt / internal_dt;
        if !internal_dt.is_finite()
            || internal_dt <= 0.0
            || !quotient.is_finite()
            || quotient.ceil() > F64::from_count(MAX_THERMAL_SUBSTEPS).0
            || (dt >= internal_dt && dt - internal_dt == dt)
        {
            return Err(KwaversError::InvalidInput(format!(
                "Therapy duration requires a representable schedule of at most {MAX_THERMAL_SUBSTEPS} thermal substeps"
            )));
        }
        // Avoid a roundoff-sized spurious tail for exact multiples.
        let nearest = quotient.round();
        if nearest >= 1.0 && (quotient - nearest).abs() <= 2.0 * f64::EPSILON * nearest {
            return Ok((usize::from_truncated(nearest), 0.0));
        }
        let full = usize::from_truncated(quotient.floor());
        let tail = (-F64::from_count(full).0).mul_add(internal_dt, dt);
        if !tail.is_finite() || tail < 0.0 || tail > internal_dt {
            return Err(KwaversError::InvalidInput(
                "Therapy shortened thermal step is not representable".to_owned(),
            ));
        }
        Ok((full, tail))
    }

    /// Integrate the historical maximum per-step CEM43 increment over the
    /// accepted right endpoints, not maximum cumulative dose at a fixed voxel.
    fn advance_thermal(
        thermal_calc: &mut PennesSolver,
        heat_source: &Array3<f64>,
        (full, tail): (usize, f64),
        metrics: &mut DomainTreatmentMetrics,
    ) -> KwaversResult<()> {
        let internal_dt = thermal_calc.dt();
        for step_dt in std::iter::repeat_n(internal_dt, full).chain((tail > 0.0).then_some(tail)) {
            if step_dt != thermal_calc.dt() {
                thermal_calc
                    .set_dt(step_dt)
                    .map_err(KwaversError::InvalidInput)?;
            }
            thermal_calc.step(heat_source);
            let temperature = thermal_calc.get_temperature();
            metrics.thermal_dose +=
                DomainTreatmentMetrics::calculate_thermal_dose(temperature, step_dt)?;
            if !metrics.thermal_dose.is_finite() {
                return Err(KwaversError::InvalidInput(
                    "Therapy cumulative dose is not representable".to_owned(),
                ));
            }
            metrics.update_peak_temperature(temperature);
        }
        if thermal_calc.dt() != internal_dt {
            thermal_calc
                .set_dt(internal_dt)
                .map_err(KwaversError::InvalidInput)?;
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
mod tests;
