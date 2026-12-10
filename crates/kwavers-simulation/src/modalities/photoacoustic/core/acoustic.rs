//! Acoustic propagation and reconstruction methods for PhotoacousticSimulator.

use aequitas::systems::si::{
    quantities::{Dimensionless, EnergyPerArea, Length, Pressure},
    units::Nanometer,
};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_imaging::photoacoustic::{
    InitialPressure, PhotoacousticResult, PressureFieldSeries, TypedInitialPressure,
};
use kwavers_solver::inverse::reconstruction::photoacoustic::{
    PhotoacousticAlgorithm, PhotoacousticReconstructor, ReconstructionPhotoacousticConfig,
};
use leto::Array2;
use leto::Array3;
use moirai_parallel::{map_collect_with, Adaptive};

use super::super::acoustics::pressure::{compute_owned_pressure, compute_pressure_with_gamma};
use super::super::acoustics::propagation::propagate_acoustic_wave_typed;
use super::super::optics;
use super::super::reconstruction;
use super::simulator::PhotoacousticSimulator;

impl PhotoacousticSimulator {
    /// Compute initial pressure distribution from optical absorption
    ///
    /// Uses p₀(r) = Γ · μₐ(r) · Φ(r) at the primary wavelength.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn compute_initial_pressure(
        &self,
        fluence: &Array3<f64>,
    ) -> KwaversResult<InitialPressure> {
        compute_pressure_with_gamma(
            &self.grid,
            &self.optical_properties,
            EnergyPerArea::from_base(fluence),
            self.parameters.gruneisen,
        )
    }

    /// Generate owning typed pressure from an owned fluence field without cloning it.
    ///
    /// # Errors
    /// Rejects invalid fields and propagates pressure computation errors.
    pub fn compute_initial_pressure_typed(
        &self,
        fluence: EnergyPerArea<Array3<f64>>,
    ) -> KwaversResult<TypedInitialPressure> {
        compute_owned_pressure(
            &self.grid,
            &self.optical_properties,
            fluence,
            self.parameters.gruneisen,
        )
    }

    /// Compute initial pressure from supplied fluence fields.
    ///
    /// Each field uses its spectral optical map and the same medium coefficient.
    /// Missing wavelength entries use the reference wavelength.
    ///
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn compute_multi_wavelength_pressure(
        &self,
        fluence_fields: &[Array3<f64>],
    ) -> KwaversResult<Vec<InitialPressure>> {
        fluence_fields
            .iter()
            .enumerate()
            .map(|(index, fluence)| {
                let wavelength = self
                    .parameters
                    .wavelengths
                    .get(index)
                    .copied()
                    .unwrap_or_else(|| {
                        Length::from_unit::<Nanometer>(optics::DEFAULT_OPTICAL_WAVELENGTH_NM)
                    });
                let optical_properties = self.optical_properties_at_wavelength(wavelength)?;
                compute_pressure_with_gamma(
                    &self.grid,
                    &optical_properties,
                    EnergyPerArea::from_base(fluence),
                    self.parameters.gruneisen,
                )
            })
            .collect()
    }

    /// Transfer ownership of one fluence field per configured wavelength.
    ///
    /// # Errors
    /// Rejects a field-count mismatch or invalid optical/fluence fields.
    pub fn compute_multi_wavelength_pressure_typed(
        &self,
        fluence_fields: Vec<EnergyPerArea<Array3<f64>>>,
    ) -> KwaversResult<Vec<TypedInitialPressure>> {
        if fluence_fields.len() != self.parameters.wavelengths.len() {
            return Err(KwaversError::InvalidInput(
                "fluence field count must match configured wavelength count".into(),
            ));
        }
        self.parameters
            .wavelengths
            .iter()
            .copied()
            .zip(fluence_fields)
            .map(|(wavelength, fluence)| {
                let optical_properties = self.optical_properties_at_wavelength(wavelength)?;
                compute_owned_pressure(
                    &self.grid,
                    &optical_properties,
                    fluence,
                    self.parameters.gruneisen,
                )
            })
            .collect()
    }

    /// Run multi-wavelength photoacoustic simulation in the same thermoelastic medium.
    ///
    /// The validated medium Grüneisen parameter applies across the sweep. Each
    /// wavelength uses its own phantom optical coefficients in diffusion and pressure.
    ///
    /// # Errors
    /// - Propagates errors returned by called functions.
    ///
    pub fn simulate_multi_wavelength(&self) -> KwaversResult<Vec<(Array3<f64>, InitialPressure)>> {
        Ok(self
            .simulate_multi_wavelength_typed()?
            .into_iter()
            .map(|result| {
                let legacy: InitialPressure = result.into();
                (legacy.fluence.clone(), legacy)
            })
            .collect())
    }

    /// Run the spectral simulation with a single owned fluence buffer per result.
    ///
    /// # Errors
    /// Propagates optical and pressure computation errors.
    pub fn simulate_multi_wavelength_typed(&self) -> KwaversResult<Vec<TypedInitialPressure>> {
        map_collect_with::<Adaptive, _, _, _>(&self.parameters.wavelengths, |&wavelength| {
            let optical_properties = self.optical_properties_at_wavelength(wavelength)?;
            let fluence = optics::compute_fluence_typed(
                &self.grid,
                &optical_properties,
                self.parameters.laser_fluence,
            )?;
            compute_owned_pressure(
                &self.grid,
                &optical_properties,
                fluence,
                self.parameters.gruneisen,
            )
        })
        .into_iter()
        .collect()
    }

    /// Run photoacoustic simulation with numerically stable acoustic propagation
    ///
    /// # Algorithm
    ///
    /// 1. Propagate acoustic wave using FDTD time-stepping
    /// 2. Record pressure snapshots at detector positions
    /// 3. Reconstruct initial pressure using universal back-projection
    /// 4. Compute SNR from reconstructed image
    /// # Errors
    /// - Propagates errors returned by called functions.
    ///
    pub fn simulate(
        &mut self,
        initial_pressure: &InitialPressure,
    ) -> KwaversResult<PhotoacousticResult> {
        self.simulate_pressure_field(initial_pressure.pressure_quantity())
    }

    /// Propagate an owning typed initial-pressure result without cloning fluence.
    ///
    /// # Errors
    /// Propagates acoustic and reconstruction errors.
    pub fn simulate_typed(
        &mut self,
        initial_pressure: &TypedInitialPressure,
    ) -> KwaversResult<PhotoacousticResult> {
        self.simulate_pressure_field(Pressure::from_base(initial_pressure.pressure.as_base()))
    }

    fn simulate_pressure_field(
        &self,
        initial_pressure: Pressure<&Array3<f64>>,
    ) -> KwaversResult<PhotoacousticResult> {
        let num_time_steps = 400;
        let snapshot_interval = 10;

        let (pressure_fields, time_points) = propagate_acoustic_wave_typed(
            &self.grid,
            initial_pressure,
            self.parameters.speed_of_sound,
            Dimensionless::from_base(self.fdtd_solver.config.cfl_factor),
            num_time_steps,
            snapshot_interval,
        )?;

        let reconstructed_image = self.reconstruct_with_solver(&pressure_fields, &time_points)?;

        let signal_power = reconstructed_image.iter().map(|&x| x * x).sum::<f64>()
            / reconstructed_image.size() as f64;
        let noise_power = 1e-12;
        let snr = 10.0 * (signal_power / noise_power).log10();

        Ok(PhotoacousticResult {
            pressure_fields: PressureFieldSeries::new(pressure_fields)?,
            time: time_points,
            reconstructed_image,
            snr,
        })
    }

    /// Reconstruct using the dedicated PhotoacousticReconstructor from the solver module
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn reconstruct_with_solver(
        &self,
        pressure_fields: &[Array3<f64>],
        time_points: &[f64],
    ) -> KwaversResult<Array3<f64>> {
        let n_time = time_points.len();
        let detectors = reconstruction::compute_detector_positions(&self.grid, 72);
        let mut sensor_data = Array2::zeros((n_time, detectors.len()));

        for (d_idx, &(dx, dy, dz)) in detectors.iter().enumerate() {
            for (t_idx, field) in pressure_fields.iter().enumerate() {
                sensor_data[[t_idx, d_idx]] =
                    reconstruction::interpolate_detector_signal(&self.grid, field, dx, dy, dz);
            }
        }

        let detector_positions: Vec<[f64; 3]> = detectors
            .iter()
            .map(|&(x, y, z)| [x * self.grid.dx, y * self.grid.dy, z * self.grid.dz])
            .collect();

        let config = ReconstructionPhotoacousticConfig {
            algorithm: PhotoacousticAlgorithm::UniversalBackProjection,
            sensor_positions: detector_positions.clone(),
            grid_size: [self.grid.nx, self.grid.ny, self.grid.nz],
            grid_spacing: [self.grid.dx, self.grid.dy, self.grid.dz],
            sound_speed: self.parameters.speed_of_sound.into_base(),
            sampling_frequency: 1.0 / (time_points[1] - time_points[0]),
            envelope_detection: false,
            bandpass_filter: None,
            regularization_parameter: 0.0,
        };

        PhotoacousticReconstructor::new(config).universal_back_projection_leto(
            sensor_data.view(),
            &detector_positions,
            [self.grid.nx, self.grid.ny, self.grid.nz],
            self.parameters.speed_of_sound.into_base(),
            1.0 / (time_points[1] - time_points[0]),
        )
    }

    /// Universal back-projection reconstruction (Xu & Wang 2005).
    ///
    /// Back-projects the detector signals sampled from `pressure_fields`
    /// at the forward arrival times, with the UBP derivative term and
    /// solid-angle weighting. This is a delay-and-sum back-projection,
    /// not wave-equation time reversal (no field is re-propagated); the
    /// method carried the time-reversal name until issue #1370.
    ///
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn universal_back_projection(
        &self,
        pressure_fields: &[Array3<f64>],
        time_points: &[f64],
    ) -> KwaversResult<Array3<f64>> {
        reconstruction::universal_back_projection(
            &self.grid,
            pressure_fields,
            time_points,
            self.parameters.speed_of_sound.into_base(),
            72,
        )
    }
}
