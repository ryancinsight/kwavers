//! Main phased array transducer implementation

use super::beamforming::{BeamformingCalculator, BeamformingMode};
use super::config::PhasedArrayConfig;
use super::crosstalk::CrosstalkModel;
use super::element::TransducerElement;
use kwavers_core::constants::numerical::FOUR_PI;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use kwavers_signal::Signal;
use kwavers_source::Source;
use leto::Array3;
use moirai_parallel::{enumerate_mut_with, Adaptive};
use std::sync::Arc;

/// Phased array transducer with electronic beam control
#[derive(Debug)]
pub struct PhasedArrayTransducer {
    /// Array configuration
    config: PhasedArrayConfig,
    /// Individual elements
    elements: Vec<TransducerElement>,
    /// Signal generator
    signal: Arc<dyn Signal>,
    /// Beamforming mode
    beamforming_mode: BeamformingMode,
    /// Sound speed in medium (m/s)
    sound_speed: f64,
    /// Cross-talk model
    crosstalk_model: Option<CrosstalkModel>,
    /// Beamforming calculator
    beamformer: BeamformingCalculator,
}

impl PhasedArrayTransducer {
    /// Create phased array transducer
    /// # Errors
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    ///
    pub fn create(
        config: PhasedArrayConfig,
        signal: Arc<dyn Signal>,
        medium: &dyn Medium,
        grid: &Grid,
    ) -> KwaversResult<Self> {
        // Validate configuration
        config.validate().map_err(|e| {
            kwavers_core::error::KwaversError::Validation(
                kwavers_core::error::ValidationError::FieldValidation {
                    field: "phased_array_config".to_owned(),
                    value: format!("{config:?}"),
                    constraint: e,
                },
            )
        })?;

        // Get sound speed at array center
        let (cx, cy, cz) = config.center_position;
        let sound_speed = kwavers_medium::sound_speed_at(medium, cx, cy, cz, grid).into_base();

        // Create elements
        let elements = Self::create_elements(&config);

        // Create cross-talk model if enabled
        let crosstalk_model = if config.enable_crosstalk {
            Some(CrosstalkModel::create(
                config.num_elements,
                config.crosstalk_coefficient,
            ))
        } else {
            None
        };

        // Create beamforming calculator
        let beamformer = BeamformingCalculator::with_medium(sound_speed, config.frequency);

        let default_mode = BeamformingMode::PlaneWave {
            direction: (0.0, 0.0, 1.0),
        };
        let mut transducer = Self {
            config,
            elements,
            signal,
            beamforming_mode: default_mode.clone(),
            sound_speed,
            crosstalk_model,
            beamformer,
        };
        transducer.set_beamforming(default_mode)?;

        Ok(transducer)
    }

    /// Create element array
    fn create_elements(config: &PhasedArrayConfig) -> Vec<TransducerElement> {
        let mut elements = Vec::with_capacity(config.num_elements);
        let half_array = (config.num_elements as f64 - 1.0) / 2.0;

        for i in 0..config.num_elements {
            let offset = (i as f64 - half_array) * config.element_spacing;
            let position = (
                config.center_position.0 + offset,
                config.center_position.1,
                config.center_position.2,
            );

            elements.push(TransducerElement::at_position(
                i,
                position,
                config.element_width,
                config.element_height,
            ));
        }

        elements
    }

    /// Set the beamforming mode and recompute every element's firing delay.
    ///
    /// The delays are computed before anything changes, so on error the array
    /// keeps its previous mode and delays.
    ///
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the mode's delay law rejects
    ///   the array geometry (non-finite focus or angles, a non-unit plane-wave
    ///   direction), or a `Custom` law does not give one finite phase per
    ///   element.
    pub fn set_beamforming(&mut self, mode: BeamformingMode) -> KwaversResult<()> {
        let delays = self.delays_for(&mode)?;
        for (element, delay) in self.elements.iter_mut().zip(delays) {
            element.phase_delay = delay;
        }
        self.beamforming_mode = mode;
        Ok(())
    }

    /// Transmit phase delays \[rad\] of `mode`, one per element.
    fn delays_for(&self, mode: &BeamformingMode) -> KwaversResult<Vec<f64>> {
        let positions: Vec<_> = self.elements.iter().map(|e| e.position).collect();
        match mode {
            BeamformingMode::Focus { target } => {
                self.beamformer.calculate_focus_delays(&positions, *target)
            }
            BeamformingMode::Steer { theta, phi } => self
                .beamformer
                .calculate_steering_delays(&positions, *theta, *phi),
            BeamformingMode::PlaneWave { direction } => self
                .beamformer
                .calculate_plane_wave_delays(&positions, *direction),
            BeamformingMode::Custom { delays } => {
                if delays.len() != self.elements.len() || !delays.iter().all(|d| d.is_finite()) {
                    return Err(KwaversError::InvalidInput(format!(
                        "Custom beamforming needs {} finite phase delays, got {} values",
                        self.elements.len(),
                        delays.len()
                    )));
                }
                Ok(delays.clone())
            }
        }
    }

    /// Calculate pressure field at given time
    ///
    /// Each grid point receives the retarded monopole sum of
    /// [`Self::get_source_term`].
    ///
    /// # Panics
    ///
    /// Panics only if the freshly allocated field is not contiguous, violating
    /// the storage invariant required by the zero-copy fill.
    pub fn calculate_field(&self, grid: &Grid, time: f64) -> Array3<f64> {
        let mut field = grid.array_zeros();
        let field_data = field
            .as_slice_mut()
            .expect("invariant: freshly allocated Array3 is contiguous");

        enumerate_mut_with::<Adaptive, _, _>(field_data, |idx, pressure| {
            let k = idx % grid.nz;
            let j = (idx / grid.nz) % grid.ny;
            let i = idx / (grid.ny * grid.nz);
            let (x, y, z) = grid.coords(i, j, k);
            *pressure = self.radiated_pressure(time, x, y, z);
        });

        field
    }

    /// Retarded monopole sum over the elements (Jensen 1996, Field II):
    ///
    /// ```text
    /// p(x, t) = Σ_i D_i(θ_i) e_i(t − |x − x_i|/c) / (4π |x − x_i|)
    /// ```
    ///
    /// where `e_i(t) = Σ_j C_ij w_j s(t − τ_j)` is the delayed element drive of
    /// [`TransducerElement::drive`], coupled by the optional cross-talk matrix.
    fn radiated_pressure(&self, t: f64, x: f64, y: f64, z: f64) -> f64 {
        let frequency = self.config.frequency;
        let signal = self.signal.as_ref();
        let mut total_pressure = 0.0;

        for (i, element) in self.elements.iter().enumerate() {
            let distance = Self::distance_to_element(element, x, y, z);
            if distance <= 0.0 {
                continue;
            }
            let retarded_time = t - distance / self.sound_speed;
            let drive = match &self.crosstalk_model {
                Some(crosstalk) => crosstalk.coupled(i, |j| {
                    self.elements[j].drive(signal, retarded_time, frequency)
                }),
                None => element.drive(signal, retarded_time, frequency),
            };
            let theta = (x - element.position.0)
                .hypot(y - element.position.1)
                .atan2(z - element.position.2);
            let directivity = element.directivity(theta, frequency, self.sound_speed);
            total_pressure += drive * directivity / (FOUR_PI * distance);
        }

        total_pressure
    }

    /// Calculate distance from element to point
    fn distance_to_element(element: &TransducerElement, x: f64, y: f64, z: f64) -> f64 {
        let dx = x - element.position.0;
        let dy = y - element.position.1;
        let dz = z - element.position.2;
        dz.mul_add(dz, dx.mul_add(dx, dy * dy)).sqrt()
    }

    /// Get beam width at focal distance
    #[must_use]
    pub fn beam_width(&self) -> f64 {
        self.beamformer
            .calculate_beam_width(self.config.aperture_size())
    }

    /// Get focal zone depth
    #[must_use]
    pub fn focal_zone(&self, focal_distance: f64) -> f64 {
        self.beamformer
            .calculate_focal_zone(self.config.aperture_size(), focal_distance)
    }

    /// Get the delays for each element
    #[must_use]
    pub fn element_delays(&self) -> Vec<f64> {
        self.elements.iter().map(|e| e.phase_delay).collect()
    }
}

impl Source for PhasedArrayTransducer {
    fn create_mask(&self, grid: &Grid) -> Array3<f64> {
        // Create mask with source at element positions
        let mut mask = grid.array_zeros();
        self.create_mask_into(grid, &mut mask);
        mask
    }

    fn create_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);
        mask.fill(0.0);

        for element in &self.elements {
            if let Some((i, j, k)) =
                grid.position_to_indices(element.position.0, element.position.1, element.position.2)
            {
                mask[[i, j, k]] = element.amplitude_weight;
            }
        }
    }

    fn amplitude(&self, t: f64) -> f64 {
        self.signal.amplitude(t)
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        self.elements.iter().map(|e| e.position).collect()
    }

    fn for_each_position(&self, visitor: &mut dyn FnMut((f64, f64, f64))) {
        for element in &self.elements {
            visitor(element.position);
        }
    }

    fn signal(&self) -> &dyn Signal {
        self.signal.as_ref()
    }

    fn get_source_term(&self, t: f64, x: f64, y: f64, z: f64, _grid: &Grid) -> f64 {
        self.radiated_pressure(t, x, y, z)
    }

    // ==================== Focal Properties Implementation ====================

    fn focal_point(&self) -> Option<(f64, f64, f64)> {
        // Extract focal point from beamforming mode
        match &self.beamforming_mode {
            BeamformingMode::Focus { target } => Some(*target),
            _ => None, // Non-focused modes don't have a focal point
        }
    }

    fn focal_depth(&self) -> Option<f64> {
        let focal_point = self.focal_point()?;

        // Calculate distance from array center to focal point
        let (cx, cy, cz) = self.config.center_position;
        let dx = focal_point.0 - cx;
        let dy = focal_point.1 - cy;
        let dz = focal_point.2 - cz;

        let depth = dz.mul_add(dz, dx.mul_add(dx, dy * dy)).sqrt();
        Some(depth)
    }

    fn spot_size(&self) -> Option<f64> {
        // Spot size for phased arrays: approximately λ * F#
        // where F# = focal_depth / aperture_size
        let focal_depth = self.focal_depth()?;
        let aperture_size = self.config.aperture_size();

        if aperture_size > 0.0 {
            let wavelength = self.sound_speed / self.config.frequency;
            let f_number = focal_depth / aperture_size;
            let spot_size = wavelength * f_number;
            Some(spot_size)
        } else {
            None
        }
    }

    fn f_number(&self) -> Option<f64> {
        let focal_depth = self.focal_depth()?;
        let aperture_size = self.config.aperture_size();

        if aperture_size > 0.0 {
            Some(focal_depth / aperture_size)
        } else {
            None
        }
    }

    fn rayleigh_range(&self) -> Option<f64> {
        // Rayleigh range for focused transducers: approximately λ * F#²
        let f_num = self.f_number()?;
        let wavelength = self.sound_speed / self.config.frequency;
        let z_r = wavelength * f_num * f_num;
        Some(z_r)
    }

    fn numerical_aperture(&self) -> Option<f64> {
        // NA = 1 / (2 * F#) for circular apertures
        // Or NA = sin(θ) where θ is half-angle of convergence
        let f_num = self.f_number()?;

        if f_num > 0.0 {
            // Use geometric approximation: NA = 1 / (2*F#)
            let na = 1.0 / (2.0 * f_num);
            Some(na.min(1.0)) // NA cannot exceed 1.0
        } else {
            None
        }
    }

    fn focal_gain(&self) -> Option<f64> {
        // Focal gain for phased arrays: approximately N (number of elements)
        // for ideal constructive interference at focus
        // More accurately: gain ≈ (aperture_area / spot_size²)
        let spot_size = self.spot_size()?;
        let aperture_size = self.config.aperture_size();

        if spot_size > 0.0 {
            // 1D array: aperture_area ~ aperture_size * element_width
            let aperture_area = aperture_size * self.config.element_width;
            let focal_area = spot_size * spot_size;
            let gain = aperture_area / focal_area;
            Some(gain)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests;
