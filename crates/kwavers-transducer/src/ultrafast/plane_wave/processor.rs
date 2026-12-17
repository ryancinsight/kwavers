//! `UltrafastPlaneWave` — plane wave processor and delay calculator.

use super::config::UltrafastPlaneWaveConfig;
use aequitas::systems::si::quantities::{Angle, Dimensionless, Frequency, Length};
use aequitas::systems::si::units::{Meter, MeterPerSecond, Radian};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::geometry::delays::{plane_wave_compounding_delay, receive_delay};
use leto::{Array1, Array2};
use std::f64::consts::PI;

/// Plane wave imaging processor.
///
/// Computes geometric delays for plane wave ultrasound imaging and coherent compounding.
///
/// ## Mathematical Foundation
///
/// For a plane wave tilted by θ from the array normal (propagating along
/// `(sin θ, cos θ)`), an element at `x_e` and a pixel at `(x, z)`
/// (Montaldo et al. 2009, §II):
/// - Element firing delay: `x_e·sin(θ) / c` (the wavefront through the origin at `t = 0`)
/// - Transmit leg: `τ_tx(x, z, θ) = (x·sin(θ) + z·cos(θ)) / c`
/// - Receive leg: `τ_rx(x, z, x_e) = √((x − x_e)² + z²) / c`
/// - Beamforming delay: `τ(x, z; x_e, θ) = τ_tx + τ_rx`
///
/// The laws live in [`kwavers_math::geometry::delays`] so the imaging
/// workflows share one implementation.
///
/// ## References
///
/// - Jensen, J. A., et al. (2006). Ultrasonics, 44, e5–e15.
/// - Montaldo, G., et al. (2009). IEEE TUFFC, 56(3), 489–506.
/// - Tanter, M., & Fink, M. (2014). IEEE TUFFC, 61(1), 102–119.
#[derive(Debug, Clone)]
pub struct UltrafastPlaneWave {
    /// Imaging configuration.
    pub config: UltrafastPlaneWaveConfig,
}

impl UltrafastPlaneWave {
    /// Create a new plane wave processor.
    #[must_use]
    pub fn new(config: UltrafastPlaneWaveConfig) -> Self {
        Self { config }
    }

    /// Create with standard functional ultrasound settings (11 angles, −10° to +10°).
    #[must_use]
    pub fn functional_ultrasound(element_positions: Vec<Length<f64>>) -> Self {
        Self::new(UltrafastPlaneWaveConfig {
            element_positions,
            ..UltrafastPlaneWaveConfig::default()
        })
    }

    /// Compute element firing delays: `x_e·sin(θ) / c`.
    ///
    /// These launch a plane wave along `(sin θ, cos θ)` whose wavefront crosses
    /// the origin at `t = 0`, the reference of [`Self::beamforming_delays`].
    /// Elements on the `+x` side fire later. Delays may be negative; add a
    /// common offset for causal hardware timing.
    ///
    /// Returns one delay per element.
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if no element positions are set.
    ///
    pub fn transmission_delays(&self, tilt_angle: Angle<f64>) -> KwaversResult<Array1<f64>> {
        self.require_elements()?;
        let c = self.config.sound_speed.in_unit::<MeterPerSecond>();
        let sin_theta = tilt_angle.in_unit::<Radian>().sin();
        self.per_element(|x_e| x_e * sin_theta / c)
    }

    /// Compute receive delays from pixel `(x, z)`: `√((x − x_e)² + z²) / c`.
    ///
    /// The receive leg is independent of the tilt angle, which is kept for API
    /// symmetry with [`Self::beamforming_delays`].
    ///
    /// Returns one delay per element.
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if no element positions are set.
    ///
    pub fn reception_delays(
        &self,
        x: Length<f64>,
        z: Length<f64>,
        _tilt_angle: Angle<f64>,
    ) -> KwaversResult<Array1<f64>> {
        self.require_elements()?;
        let c = self.config.sound_speed.in_unit::<MeterPerSecond>();
        let (x, z) = (x.in_unit::<Meter>(), z.in_unit::<Meter>());
        self.per_element(|x_e| receive_delay(x, z, x_e, c))
    }

    /// Compute beamforming delays for pixel `(x, z)`:
    /// `τ = (x·sin(θ) + z·cos(θ) + √((x − x_e)² + z²)) / c`.
    ///
    /// Returns one delay per element.
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if no element positions are set.
    ///
    pub fn beamforming_delays(
        &self,
        x: Length<f64>,
        z: Length<f64>,
        tilt_angle: Angle<f64>,
    ) -> KwaversResult<Array1<f64>> {
        self.require_elements()?;
        let c = self.config.sound_speed.in_unit::<MeterPerSecond>();
        let theta = tilt_angle.in_unit::<Radian>();
        let (x, z) = (x.in_unit::<Meter>(), z.in_unit::<Meter>());
        self.per_element(|x_e| plane_wave_compounding_delay(x, z, x_e, theta, c))
    }

    /// Compute the beamforming delay surface for an image grid.
    ///
    /// Returns an `[N_elements × N_pixels]` delay matrix (seconds), with pixel
    /// index `iz·N_x + ix`; each entry is [`Self::beamforming_delays`] for that
    /// pixel's own `(x, z)`.
    /// # Errors
    /// - None at present: an empty element list yields a `0 × N_pixels` matrix.
    ///
    pub fn delay_surface(
        &self,
        x_pixels: &Array1<Length<f64>>,
        z_pixels: &Array1<Length<f64>>,
        tilt_angle: Angle<f64>,
    ) -> KwaversResult<Array2<f64>> {
        let n_elements = self.config.element_positions.len();
        let n_pixels = x_pixels.len() * z_pixels.len();
        let mut delays = Array2::zeros([n_elements, n_pixels]);

        let c = self.config.sound_speed.in_unit::<MeterPerSecond>();
        let theta = tilt_angle.in_unit::<Radian>();

        let pixels = z_pixels.iter().flat_map(|z| {
            x_pixels
                .iter()
                .map(move |x| (x.in_unit::<Meter>(), z.in_unit::<Meter>()))
        });
        for (pixel_idx, (x, z)) in pixels.enumerate() {
            for (elem_idx, x_e) in self.config.element_positions.iter().enumerate() {
                delays[[elem_idx, pixel_idx]] =
                    plane_wave_compounding_delay(x, z, x_e.in_unit::<Meter>(), theta, c);
            }
        }

        Ok(delays)
    }

    /// Compute F-number dependent Hann apodization weights.
    ///
    /// Active aperture width: `D = |y| / F#`; weight is Hann-windowed within `D/2`.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn apodization_weights(
        &self,
        x: Length<f64>,
        y: Length<f64>,
    ) -> KwaversResult<Array1<f64>> {
        let f_number = self
            .config
            .f_number
            .unwrap_or(Dimensionless::from_base(1.5))
            .into_base();
        let x = x.in_unit::<Meter>();
        let y = y.in_unit::<Meter>();
        let half_aperture = y.abs() / (2.0 * f_number);

        let weights: Vec<f64> = self
            .config
            .element_positions
            .iter()
            .map(|x_elem| {
                let distance = (x_elem.in_unit::<Meter>() - x).abs();
                if distance < half_aperture {
                    let normalized_pos = distance / half_aperture;
                    0.5 * (1.0 + (PI * normalized_pos).cos())
                } else {
                    0.0
                }
            })
            .collect();

        Array1::from_vec([weights.len()], weights)
            .map_err(|err| KwaversError::Shape(err.to_string()))
    }

    /// Number of compounding angles.
    #[must_use]
    pub fn num_angles(&self) -> usize {
        self.config.tilt_angles.len()
    }

    /// Tilt angles converted to degrees.
    #[must_use]
    pub fn angles(&self) -> &[Angle<f64>] {
        &self.config.tilt_angles
    }

    /// Compounded frame rate: `PRF / N_angles`.
    #[must_use]
    pub fn compounded_frame_rate(&self, prf: Frequency<f64>) -> Frequency<f64> {
        Frequency::from_base(prf.into_base() / self.num_angles() as f64)
    }

    fn per_element(&self, delay: impl Fn(f64) -> f64) -> KwaversResult<Array1<f64>> {
        let delays: Vec<f64> = self
            .config
            .element_positions
            .iter()
            .map(|x_e| delay(x_e.in_unit::<Meter>()))
            .collect();
        Array1::from_vec([delays.len()], delays).map_err(|err| KwaversError::Shape(err.to_string()))
    }

    fn require_elements(&self) -> KwaversResult<()> {
        if self.config.element_positions.is_empty() {
            return Err(KwaversError::InvalidInput(
                "Element positions not set".to_owned(),
            ));
        }
        Ok(())
    }
}
