//! `TransducerArray2D` struct and impl.

use super::delay::calculate_delays;
use super::types::{ApodizationType, Array2dElement, TransducerArray2DConfig};
use aequitas::systems::si::quantities::{Angle, Frequency, Length, Time, Velocity};
use aequitas::systems::si::units::{Hertz, Meter, MeterPerSecond, Radian, Second};
use kwavers_signal::Signal;
use leto::Array3;
use std::fmt::Debug;
use std::sync::Arc;

/// 2D Transducer Array with electronic beam control
#[derive(Debug)]
pub struct TransducerArray2D {
    pub(super) config: TransducerArray2DConfig,
    pub(super) sound_speed: Velocity<f64>,
    pub(super) frequency: Frequency<f64>,
    pub(super) elements: Vec<Array2dElement>,
    pub(super) focus_distance: Option<Length<f64>>,
    pub(super) steering_angle: Angle<f64>,
    pub(super) transmit_apodization: ApodizationType,
    pub(super) receive_apodization: ApodizationType,
    pub(super) signal: Option<Arc<dyn Signal>>,
    pub(super) active_elements: Vec<bool>,
    pub(super) cached_mask: Option<Array3<f64>>,
    pub(super) cached_grid_id: Option<u64>,
}

impl Clone for TransducerArray2D {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            sound_speed: self.sound_speed,
            frequency: self.frequency,
            elements: self.elements.clone(),
            focus_distance: self.focus_distance,
            steering_angle: self.steering_angle,
            transmit_apodization: self.transmit_apodization,
            receive_apodization: self.receive_apodization,
            signal: self.signal.clone(),
            active_elements: self.active_elements.clone(),
            cached_mask: None,
            cached_grid_id: None,
        }
    }
}

impl TransducerArray2D {
    /// Create a new 2D transducer array
    /// # Errors
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    ///
    pub fn new(
        config: TransducerArray2DConfig,
        sound_speed: Velocity<f64>,
        frequency: Frequency<f64>,
    ) -> Result<Self, String> {
        config.validate()?;

        let sound_speed_m_s = sound_speed.in_unit::<MeterPerSecond>();
        if !sound_speed_m_s.is_finite() || sound_speed_m_s <= 0.0 {
            return Err(format!(
                "Sound speed must be finite and positive, got {sound_speed_m_s}"
            ));
        }
        let frequency_hz = frequency.in_unit::<Hertz>();
        if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
            return Err(format!(
                "Frequency must be finite and positive, got {frequency_hz}"
            ));
        }

        let num_elements = config.number_elements;
        let mut elements = Self::compute_element_positions(&config)?;
        let delays = calculate_delays(
            &elements,
            config.center_position,
            sound_speed,
            None,
            Angle::from_unit::<Radian>(0.0),
        )?;
        for (element, delay) in elements.iter_mut().zip(delays) {
            element.time_delay = delay;
        }
        let active_elements = vec![true; num_elements];

        // Geometry initializes both uniform weights to one.
        Ok(Self {
            config,
            sound_speed,
            frequency,
            elements,
            focus_distance: None,
            steering_angle: Angle::from_unit::<Radian>(0.0),
            transmit_apodization: ApodizationType::Uniform,
            receive_apodization: ApodizationType::Uniform,
            signal: None,
            active_elements,
            cached_mask: None,
            cached_grid_id: None,
        })
    }

    pub(super) fn compute_element_positions(
        config: &TransducerArray2DConfig,
    ) -> Result<Vec<Array2dElement>, String> {
        let n = config.number_elements;
        let [cx, cy, cz] = config.center_position.map(|p| p.in_unit::<Meter>());
        let pitch = config.element_spacing.in_unit::<Meter>();
        let total_width = (n - 1) as f64 * pitch;
        let invalid =
            || "Array geometry produces unrepresentable centers or orientation".to_owned();
        if !total_width.is_finite() {
            return Err(invalid());
        }
        let radius = config.curvature.radius().map(|r| r.in_unit::<Meter>());
        if let Some(r) = radius {
            if total_width / 2.0 / r >= std::f64::consts::FRAC_PI_2 {
                return Err("Cylindrical aperture must subtend less than 180 degrees".to_owned());
            }
        }
        (0..n)
            .map(|i| {
                // Retain the flat coordinate arithmetic and historical raster ties.
                let frac = if n > 1 {
                    i as f64 / (n - 1) as f64 - 0.5
                } else {
                    0.0
                };
                let s = frac * total_width;
                let (x, y, theta) = match radius {
                    None => (s, 0.0, 0.0),
                    Some(r) => {
                        let theta = s / r;
                        let sinc = |a: f64| if a == 0.0 { 1.0 } else { a.sin() / a };
                        (
                            s * sinc(theta),
                            s * (theta / 2.0).sin() * sinc(theta / 2.0),
                            theta,
                        )
                    }
                };
                let position = [cx + x, if radius.is_none() { cy } else { cy + y }, cz];
                if position.iter().any(|p| !p.is_finite()) || !theta.is_finite() {
                    return Err(invalid());
                }
                Ok(Array2dElement {
                    position: position.map(Length::from_unit::<Meter>),
                    tangent_angle: Angle::from_unit::<Radian>(theta),
                    width: config.element_width,
                    length: config.element_length,
                    time_delay: Time::from_unit::<Second>(0.0),
                    transmit_weight: 1.0,
                    receive_weight: 1.0,
                    is_active: true,
                })
            })
            .collect()
    }

    /// Read-only typed geometry and channel delay metadata, in element order.
    #[must_use]
    pub fn elements(&self) -> &[Array2dElement] {
        &self.elements
    }

    /// Set the input signal for the array
    pub fn set_signal(&mut self, signal: Arc<dyn Signal>) {
        self.signal = Some(signal);
        self.invalidate_cache();
    }

    /// Set the azimuthal focus distance from the configured array center
    /// along the steered ray in the x–y plane (+y broadside).
    ///
    /// Focused transmission uses nonnegative delays referenced to the longest
    /// element path. The steering angle determines the target, not a second delay.
    ///
    /// # Errors
    ///
    /// Returns an error when `distance` is invalid or its relative delays
    /// are not representable. The previous focus and delays remain unchanged.
    pub fn set_focus_distance(&mut self, distance: Length<f64>) -> Result<(), String> {
        let distance_m = distance.in_unit::<Meter>();
        if !distance_m.is_finite() || distance_m <= 0.0 {
            return Err(format!(
                "Focus distance must be finite and positive, got {distance_m}"
            ));
        }
        let delays = calculate_delays(
            &self.elements,
            self.config.center_position,
            self.sound_speed,
            Some(distance),
            self.steering_angle,
        )?;
        self.focus_distance = Some(distance);
        self.apply_delays(delays);
        self.invalidate_cache();
        Ok(())
    }

    /// Clear the azimuthal focus and use an unfocused wavefront.
    ///
    /// # Panics
    /// Panics if the unfocused steering delays cannot be calculated. The
    /// geometry and steering setters validate that calculation before
    /// committing, so this is unreachable through the public setters.
    pub fn clear_focus_distance(&mut self) {
        let delays = calculate_delays(
            &self.elements,
            self.config.center_position,
            self.sound_speed,
            None,
            self.steering_angle,
        )
        .expect("unfocused delays validated before geometry and steering changes");
        self.focus_distance = None;
        self.apply_delays(delays);
        self.invalidate_cache();
    }

    /// Reject elevation focus requests until a finite-element elevation phase
    /// profile is implemented. This array currently emits an unfocused elevation
    /// wavefront.
    ///
    /// # Errors
    /// Returns an error for every requested finite focus distance, as well as
    /// invalid distances. No state or waveform is changed.
    pub fn set_elevation_focus_distance(&mut self, distance: Length<f64>) -> Result<(), String> {
        let distance_m = distance.in_unit::<Meter>();
        if !distance_m.is_finite() || distance_m <= 0.0 {
            return Err(format!(
                "Elevation focus distance must be finite and positive, got {distance_m}"
            ));
        }
        Err("Elevation focusing is not implemented for TransducerArray2D".to_owned())
    }

    /// Select the supported unfocused elevation wavefront.
    pub fn clear_elevation_focus_distance(&mut self) {
        self.invalidate_cache();
    }

    /// Set the steering angle in the coherent SI radian unit.
    ///
    /// # Errors
    ///
    /// Returns an error when the angle or resulting delays are not finite.
    /// The previous steering and delays remain unchanged.
    pub fn set_steering_angle(&mut self, angle: Angle<f64>) -> Result<(), String> {
        let angle_rad = angle.in_unit::<Radian>();
        if !angle_rad.is_finite() {
            return Err(format!("Steering angle must be finite, got {angle_rad}"));
        }
        let delays = calculate_delays(
            &self.elements,
            self.config.center_position,
            self.sound_speed,
            self.focus_distance,
            angle,
        )?;
        self.steering_angle = angle;
        self.apply_delays(delays);
        self.invalidate_cache();
        Ok(())
    }

    /// Set transmit apodization type
    pub fn set_transmit_apodization(&mut self, apodization: ApodizationType) {
        let weight = super::types::create_apodization(apodization, self.elements.len());
        for (i, element) in self.elements.iter_mut().enumerate() {
            element.transmit_weight = weight(i);
        }
        self.transmit_apodization = apodization;
        self.invalidate_cache();
    }

    /// Set receive apodization type
    pub fn set_receive_apodization(&mut self, apodization: ApodizationType) {
        let weight = super::types::create_apodization(apodization, self.elements.len());
        for (i, element) in self.elements.iter_mut().enumerate() {
            element.receive_weight = weight(i);
        }
        self.receive_apodization = apodization;
        self.invalidate_cache();
    }

    /// Set active element mask
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn set_active_elements(&mut self, mask: &[bool]) -> Result<(), String> {
        if mask.len() != self.config.number_elements {
            return Err(format!(
                "Mask length {} does not match number of elements {}",
                mask.len(),
                self.config.number_elements
            ));
        }
        self.active_elements = mask.to_vec();
        for (i, element) in self.elements.iter_mut().enumerate() {
            element.is_active = mask[i];
        }
        self.invalidate_cache();
        Ok(())
    }

    /// Get active element mask
    #[must_use]
    pub fn get_active_elements(&self) -> &[bool] {
        &self.active_elements
    }

    /// Get number of elements
    #[must_use]
    pub fn num_elements(&self) -> usize {
        self.config.number_elements
    }

    /// Get element positions
    #[must_use]
    pub fn element_positions(&self) -> Vec<[Length<f64>; 3]> {
        self.elements.iter().map(|e| e.position).collect()
    }

    /// Get the current azimuthal focus distance, if focusing is enabled.
    #[must_use]
    pub fn focus_distance(&self) -> Option<Length<f64>> {
        self.focus_distance
    }

    /// Returns None: elevation focusing is not implemented.
    #[must_use]
    pub fn elevation_focus_distance(&self) -> Option<Length<f64>> {
        None
    }

    /// Get the current steering angle in radians.
    #[must_use]
    pub fn steering_angle(&self) -> Angle<f64> {
        self.steering_angle
    }

    /// Get number of elements (alias for num_elements)
    #[must_use]
    pub fn number_elements(&self) -> usize {
        self.config.number_elements
    }

    /// Get element width.
    #[must_use]
    pub fn element_width(&self) -> Length<f64> {
        self.config.element_width
    }

    /// Get element length.
    #[must_use]
    pub fn element_length(&self) -> Length<f64> {
        self.config.element_length
    }

    /// Get center-to-center element spacing.
    #[must_use]
    pub fn element_spacing(&self) -> Length<f64> {
        self.config.element_spacing
    }

    /// Get the array surface geometry.
    #[must_use]
    pub fn curvature(&self) -> super::types::ArrayCurvature {
        self.config.curvature
    }

    /// Get operating frequency.
    #[must_use]
    pub fn frequency(&self) -> Frequency<f64> {
        self.frequency
    }

    /// Get sound speed.
    #[must_use]
    pub fn sound_speed(&self) -> Velocity<f64> {
        self.sound_speed
    }

    /// Get transmit apodization type
    #[must_use]
    pub fn transmit_apodization(&self) -> &ApodizationType {
        &self.transmit_apodization
    }

    /// Get receive apodization type
    #[must_use]
    pub fn receive_apodization(&self) -> &ApodizationType {
        &self.receive_apodization
    }

    /// Set center position.
    ///
    /// # Errors
    ///
    /// Returns an error when the coordinates or resulting geometry/delays
    /// are not representable, without altering existing state.
    pub fn set_center_position(&mut self, position: [Length<f64>; 3]) -> Result<(), String> {
        if position
            .iter()
            .any(|coordinate| !coordinate.in_unit::<Meter>().is_finite())
        {
            return Err("Center position coordinates must be finite".to_owned());
        }
        let mut config = self.config.clone();
        config.center_position = position;
        let mut elements = Self::compute_element_positions(&config)?;
        let delays = calculate_delays(
            &elements,
            position,
            self.sound_speed,
            self.focus_distance,
            self.steering_angle,
        )?;
        for ((element, previous), delay) in elements.iter_mut().zip(&self.elements).zip(delays) {
            element.transmit_weight = previous.transmit_weight;
            element.receive_weight = previous.receive_weight;
            element.is_active = previous.is_active;
            element.time_delay = delay;
        }
        self.config = config;
        self.elements = elements;
        self.invalidate_cache();
        Ok(())
    }

    fn apply_delays(&mut self, delays: Vec<Time<f64>>) {
        for (element, delay) in self.elements.iter_mut().zip(delays) {
            element.time_delay = delay;
        }
    }

    pub(super) fn invalidate_cache(&mut self) {
        self.cached_mask = None;
        self.cached_grid_id = None;
    }

    /// Get total aperture width.
    #[must_use]
    pub fn aperture_width(&self) -> Length<f64> {
        self.config.aperture_width()
    }

    /// Check if configuration satisfies Nyquist criterion
    #[must_use]
    pub fn satisfies_nyquist(&self) -> bool {
        self.config
            .satisfies_nyquist(self.sound_speed, self.frequency)
    }
}

#[cfg(test)]
mod apodization_tests {
    use super::*;

    #[test]
    fn transmit_and_receive_keep_independent_kaiser_parameters() {
        let mut array = TransducerArray2D::new(
            TransducerArray2DConfig::default(),
            Velocity::from_unit::<MeterPerSecond>(1500.0),
            Frequency::from_unit::<Hertz>(1.5e6),
        )
        .expect("valid aperture");
        array.set_transmit_apodization(ApodizationType::Hamming);
        let tx = ApodizationType::Kaiser { beta: 0.0 };
        let rx = ApodizationType::Kaiser { beta: 8.6 };
        array.set_transmit_apodization(tx);
        array.set_receive_apodization(rx);
        let n = array.elements().len();
        for (i, e) in array.elements().iter().enumerate() {
            assert_eq!(e.transmit_weight, 1.0);
            assert_eq!(e.receive_weight.to_bits(), rx.weights(i, n).to_bits());
        }
        assert!((array.elements()[0].receive_weight - 0.0013325139979024198).abs() < 1e-14);
        array.set_transmit_apodization(ApodizationType::Gaussian { sigma: 0.5 });
        assert_eq!(array.elements()[n / 2].transmit_weight, (-0.5_f64).exp());
        assert_eq!(array.elements()[0].receive_weight, rx.weights(0, n));
        array.set_transmit_apodization(ApodizationType::Kaiser { beta: 14.0 });
        assert!((array.elements()[0].transmit_weight - 7.726866835270368e-6).abs() < 1e-14);
    }
}
