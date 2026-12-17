//! `PlaneWaveCompound` — multi-angle insonification with coherent compounding.
//!
//! ## Physics Model
//!
//! A plane wave tilted by θ from the array normal propagates along
//! `(sin θ, cos θ)`: `p(x, z) = A·exp(j k (x sin θ + z cos θ))`.
//!
//! Each angle is beamformed by delay-and-sum of the element I/Q data at the
//! round-trip delay `τ = τ_tx(x, z) + √((x − x_e)² + z²)/c` (Montaldo et al.
//! 2009, §II, eq. 1), then the complex angle images are summed coherently:
//! ```text
//! I(r) = |Σᵢ sᵢ(r)|²
//! ```
//! SNR improvement ∝ √N_angles (Montaldo et al. 2009).
//!
//! ## Geometry and time origin
//!
//! Elements sit at `x_e = (e − (N − 1)/2)·pitch`, `z = 0`; pixel columns are
//! centred on the array axis. Element firing delays are the causal
//! plane-wave delays (first element fires at `t = 0`), so the wavefront
//! crosses the array centre at `t = (N − 1)/2·pitch·|sin θ|/c`.
//!
//! ## References
//! - Montaldo et al. (2009): "Coherent plane-wave compounding for very high frame rate."
//!   *IEEE UFFC*, 56(3), 489–506.

use super::config::PlaneWaveCompoundingConfig;
use eunomia::Complex;
use kwavers_analysis::signal_processing::beamforming::{
    beamform_complex_image_das_with_transmit_delays, ImagingDasApodization, ImagingDasConfig,
};
use kwavers_core::constants::numerical::{FOUR_PI, TWO_PI};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::geometry::delays::plane_wave_transmit_delay;
use leto::Array2;

/// Plane wave compounding processor.
#[derive(Debug, Clone)]
pub struct PlaneWaveCompound {
    pub(super) config: PlaneWaveCompoundingConfig,
    /// Plane wave angles (radians).
    pub(super) angles: Vec<f64>,
    /// Beamformed complex images per angle.
    pub(super) angle_images: Vec<Array2<Complex<f64>>>,
    /// Coherently compounded complex image.
    pub(super) compounded_image: Array2<Complex<f64>>,
    /// Log-compressed display image (normalized to [0,1]).
    pub(super) display_image: Array2<f64>,
    /// Number of lateral image columns.
    pub(super) num_lateral: usize,
    /// Number of axial image rows.
    pub(super) num_axial: usize,
    _wavelength: f64,
    pub(super) wavenumber: f64,
    _omega: f64,
}

impl PlaneWaveCompound {
    /// Construct and validate a plane wave compounding processor.
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn new(config: PlaneWaveCompoundingConfig) -> KwaversResult<Self> {
        if config.num_angles == 0 {
            return Err(KwaversError::InvalidInput(
                "num_angles must be > 0".to_owned(),
            ));
        }
        if config.sound_speed <= 0.0 || config.frequency <= 0.0 {
            return Err(KwaversError::InvalidInput(
                "sound_speed and frequency must be positive".to_owned(),
            ));
        }
        if config.sampling_frequency.is_nan() || config.sampling_frequency <= 2.0 * config.frequency
        {
            return Err(KwaversError::InvalidInput(
                "sampling_frequency must exceed twice the transmit frequency".to_owned(),
            ));
        }
        if config.depth <= 0.0 || config.axial_step <= 0.0 || config.lateral_step <= 0.0 {
            return Err(KwaversError::InvalidInput(
                "depth and steps must be positive".to_owned(),
            ));
        }

        let wavelength = config.sound_speed / config.frequency;
        let wavenumber = TWO_PI / wavelength;
        let omega = TWO_PI * config.frequency;

        let num_axial = (config.depth / config.axial_step).ceil() as usize;
        let num_lateral = (config.aperture_size / config.lateral_step).ceil() as usize;

        let mut angles = Vec::with_capacity(config.num_angles);
        if config.num_angles == 1 {
            angles.push(0.0);
        } else {
            for i in 0..config.num_angles {
                let angle_deg = -config.angle_range
                    + (2.0 * config.angle_range) * i as f64 / (config.num_angles - 1) as f64;
                angles.push(angle_deg.to_radians());
            }
        }

        let angle_images = vec![Array2::zeros((num_axial, num_lateral)); config.num_angles];

        Ok(Self {
            config,
            angles,
            angle_images,
            compounded_image: Array2::zeros((num_axial, num_lateral)),
            display_image: Array2::zeros((num_axial, num_lateral)),
            num_lateral,
            num_axial,
            _wavelength: wavelength,
            wavenumber,
            _omega: omega,
        })
    }

    /// Generate a monochromatic plane wave pressure field at `angle_idx`.
    ///
    /// Field: `p(x, z) = A(x − z tan θ)·exp(j k (x sin θ + z cos θ))`, a
    /// solution of the Helmholtz equation at `k` travelling along
    /// `(sin θ, cos θ)`. `A` is the aperture apodization of the element that
    /// launches the ray through `(x, z)` (geometric shadow, no diffraction).
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if `angle_idx` is out of range.
    ///
    pub fn generate_plane_wave(&self, angle_idx: usize) -> KwaversResult<Array2<Complex<f64>>> {
        let angle = *self.angles.get(angle_idx).ok_or_else(|| {
            KwaversError::InvalidInput(format!("angle_idx {angle_idx} out of range"))
        })?;
        let (sin_t, cos_t) = angle.sin_cos();
        let apod = self.compute_apodization();
        let half_span = self.half_span();
        let pitch = self.config.element_spacing;

        let mut values = Vec::with_capacity(self.num_axial * self.num_lateral);
        for axial_idx in 0..self.num_axial {
            for lateral_idx in 0..self.num_lateral {
                let (x, z) = self.pixel_position(axial_idx, lateral_idx);
                let launch = x - z * sin_t / cos_t;
                let element = ((launch + half_span) / pitch).round();
                let amplitude = if element >= 0.0 && (element as usize) < apod.len() {
                    apod[element as usize]
                } else {
                    0.0
                };
                let phase = self.wavenumber * x.mul_add(sin_t, z * cos_t);
                values.push(Complex::from_polar(amplitude, phase));
            }
        }
        Array2::from_shape_vec((self.num_axial, self.num_lateral), values)
            .map_err(|err| KwaversError::Shape(err.to_string()))
    }

    /// Lateral position `x_e` \[m\] of element `index` (array centred on `x = 0`).
    #[must_use]
    pub fn element_position(&self, index: usize) -> f64 {
        (index as f64).mul_add(self.config.element_spacing, -self.half_span())
    }

    /// Pixel position `(x, z)` \[m\] of image sample `(axial_idx, lateral_idx)`.
    #[must_use]
    pub fn pixel_position(&self, axial_idx: usize, lateral_idx: usize) -> (f64, f64) {
        let centre = (self.num_lateral as f64 - 1.0) / 2.0;
        (
            (lateral_idx as f64 - centre) * self.config.lateral_step,
            axial_idx as f64 * self.config.axial_step,
        )
    }

    /// Transmit arrival time \[s\] of plane wave `angle` at `(x, z)`, from the
    /// first element firing at `t = 0`: `(x sin θ + z cos θ)/c` shifted by the
    /// lead `(N − 1)/2·pitch·|sin θ|/c` (Montaldo et al. 2009, §II). Pixels ahead
    /// of the first wavefront, outside the insonified region, get `0`.
    #[must_use]
    pub fn transmit_delay(&self, angle: f64, x: f64, z: f64) -> f64 {
        let c = self.config.sound_speed;
        let lead = self.half_span() * angle.sin().abs() / c;
        (plane_wave_transmit_delay(x, z, angle, c) + lead).max(0.0)
    }

    fn half_span(&self) -> f64 {
        (self.config.num_elements as f64 - 1.0) / 2.0 * self.config.element_spacing
    }

    /// Compute normalized aperture apodization weights.
    ///
    /// Supported window types: `"hann"`, `"hamming"`, `"blackman"`, `"rect"` (default).
    pub fn compute_apodization(&self) -> Vec<f64> {
        let n = self.config.num_elements;
        let mut apod = vec![0.0_f64; n];

        match self.config.apodization.as_str() {
            "hann" => {
                for (i, w) in apod.iter_mut().enumerate() {
                    *w = 0.5f64.mul_add(-(TWO_PI * i as f64 / (n as f64 - 1.0)).cos(), 0.5);
                }
            }
            "hamming" => {
                for (i, w) in apod.iter_mut().enumerate() {
                    *w = 0.46f64.mul_add(-(TWO_PI * i as f64 / (n as f64 - 1.0)).cos(), 0.54);
                }
            }
            "blackman" => {
                for (i, w) in apod.iter_mut().enumerate() {
                    let nn = i as f64 / (n as f64 - 1.0);
                    *w = 0.08f64.mul_add(
                        (FOUR_PI * nn).cos(),
                        0.5f64.mul_add(-(TWO_PI * nn).cos(), 0.42),
                    );
                }
            }
            _ => {
                // "rect" or any other — uniform window
                apod.fill(1.0);
            }
        }

        let max_w = apod.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if max_w > 0.0 {
            for w in &mut apod {
                *w = (*w / max_w).clamp(0.0, 1.0);
            }
        }

        apod
    }

    /// Delay-and-sum beamform the I/Q channel data of one plane-wave angle.
    ///
    /// `channel_iq[[e, n]]` is element `e`'s baseband I/Q sample at
    /// `t = n / sampling_frequency`, demodulated at `frequency`, with the time
    /// origin of [`Self::transmit_delay`]. Each pixel sums the interpolated,
    /// carrier-rephased samples at `τ = τ_tx + √((x − x_e)² + z²)/c` (Montaldo
    /// et al. 2009, §II, eq. 1) through the shared imaging DAS kernel.
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if `angle_idx` is out of range,
    ///   `channel_iq` does not have `num_elements` rows, or the DAS kernel
    ///   rejects the data (empty record, non-finite samples).
    ///
    pub fn beamform_angle(
        &self,
        angle_idx: usize,
        channel_iq: &Array2<Complex<f64>>,
    ) -> KwaversResult<Array2<Complex<f64>>> {
        let angle = *self.angles.get(angle_idx).ok_or_else(|| {
            KwaversError::InvalidInput(format!("angle_idx {angle_idx} out of range"))
        })?;
        let [n_channels, _] = channel_iq.shape();
        if n_channels != self.config.num_elements {
            return Err(KwaversError::InvalidInput(format!(
                "Expected {} element rows of I/Q data, got {n_channels}",
                self.config.num_elements
            )));
        }

        let mut sensors = Vec::with_capacity(3 * n_channels);
        for e in 0..n_channels {
            sensors.extend_from_slice(&[self.element_position(e), 0.0, 0.0]);
        }
        let n_pixels = self.num_axial * self.num_lateral;
        let mut points = Vec::with_capacity(3 * n_pixels);
        let mut transmit = Vec::with_capacity(n_pixels);
        for axial_idx in 0..self.num_axial {
            for lateral_idx in 0..self.num_lateral {
                let (x, z) = self.pixel_position(axial_idx, lateral_idx);
                points.extend_from_slice(&[x, 0.0, z]);
                transmit.push(self.transmit_delay(angle, x, z));
            }
        }
        let shape_err = |err: leto::LetoError| KwaversError::Shape(err.to_string());
        let sensors = Array2::from_shape_vec((n_channels, 3), sensors).map_err(shape_err)?;
        let points = Array2::from_shape_vec((n_pixels, 3), points).map_err(shape_err)?;
        let transmit = leto::Array1::from_shape_vec([n_pixels], transmit).map_err(shape_err)?;

        let das = ImagingDasConfig::new(
            self.config.sound_speed,
            self.config.sampling_frequency,
            self.das_apodization(),
        )?;
        let image = beamform_complex_image_das_with_transmit_delays(
            channel_iq.view(),
            sensors.view(),
            points.view(),
            transmit.view(),
            &das,
            self.config.frequency,
        )?;
        Array2::from_shape_vec((self.num_axial, self.num_lateral), image.into_vec())
            .map_err(shape_err)
    }

    fn das_apodization(&self) -> ImagingDasApodization {
        match self.config.apodization.as_str() {
            "hann" => ImagingDasApodization::Hanning,
            "hamming" => ImagingDasApodization::Hamming,
            "blackman" => ImagingDasApodization::Blackman,
            _ => ImagingDasApodization::Rectangular,
        }
    }

    /// Coherently compound all angle images and apply log-compression.
    ///
    /// Compound: Σᵢ image_i(r), then dB = 10·log₁₀(|·|²).
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn compound(&mut self) -> KwaversResult<()> {
        for elem in self.compounded_image.iter_mut() {
            *elem = Complex::new(0.0, 0.0);
        }

        for angle_idx in 0..self.config.num_angles {
            if angle_idx >= self.angle_images.len() {
                continue;
            }
            for ([i, j], &value) in self.angle_images[angle_idx].indexed_iter() {
                self.compounded_image[[i, j]] += value;
            }
        }

        for ([i, j], elem) in self.compounded_image.indexed_iter() {
            let intensity = elem.norm_sqr();
            let db = if intensity > 1e-12 {
                10.0 * intensity.log10()
            } else {
                -120.0
            };
            self.display_image[[i, j]] =
                ((db + self.config.dynamic_range) / self.config.dynamic_range).clamp(0.0, 1.0);
        }

        Ok(())
    }

    /// Beamform one I/Q channel record per angle, then coherently compound.
    ///
    /// `received_fields[i]` is the `(num_elements, n_samples)` baseband I/Q
    /// channel data of angle `i`, as [`Self::beamform_angle`] takes it.
    /// Returns the normalized log-compressed display image.
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn process_frame(
        &mut self,
        received_fields: &[Array2<Complex<f64>>],
    ) -> KwaversResult<Array2<f64>> {
        if received_fields.len() != self.config.num_angles {
            return Err(KwaversError::InvalidInput(format!(
                "Expected {} received fields, got {}",
                self.config.num_angles,
                received_fields.len()
            )));
        }

        for (angle_idx, received_field) in received_fields.iter().enumerate() {
            self.angle_images[angle_idx] = self.beamform_angle(angle_idx, received_field)?;
        }

        self.compound()?;
        Ok(self.display_image.clone())
    }

    /// Returns a thermal-acoustic grid configuration consistent with this image geometry.
    ///
    /// The plane-wave image grid is two-dimensional `(lateral, axial)`. The
    /// thermal-acoustic solver is volumetric, so this method embeds the image
    /// as a one-cell-thick volume with `(nx, ny, nz) = (lateral, 1, axial)`.
    /// The time step uses the same acoustic CFL factor as the coupled solver
    /// default: `dt = 0.3 min(dx, dy, dz) / c_ref`.
    #[must_use]
    pub fn config(&self) -> kwavers_solver::forward::coupled::ThermalAcousticConfig {
        let mut thermal = kwavers_solver::forward::coupled::ThermalAcousticConfig::default();
        thermal.nx = self.num_lateral;
        thermal.ny = 1;
        thermal.nz = self.num_axial;
        thermal.dx = self.config.lateral_step;
        thermal.dy = self.config.element_spacing;
        thermal.dz = self.config.axial_step;
        thermal.c_ref = self.config.sound_speed;
        thermal.dt = 0.3 * thermal.dx.min(thermal.dy).min(thermal.dz) / thermal.c_ref;
        thermal
    }

    /// Number of configured plane wave angles.
    #[must_use]
    pub fn num_angles(&self) -> usize {
        self.config.num_angles
    }

    /// Plane wave angles in degrees.
    #[must_use]
    pub fn get_angles(&self) -> Vec<f64> {
        self.angles.iter().map(|&a| a.to_degrees()).collect()
    }

    /// Log-compressed display image (values in \[0,1\]).
    #[must_use]
    pub fn display_image(&self) -> &Array2<f64> {
        &self.display_image
    }

    /// Raw coherently compounded complex image.
    #[must_use]
    pub fn compounded_image(&self) -> &Array2<Complex<f64>> {
        &self.compounded_image
    }

    /// Image grid dimensions: `(num_axial, num_lateral)`.
    #[must_use]
    pub fn dimensions(&self) -> (usize, usize) {
        (self.num_axial, self.num_lateral)
    }

    /// Estimated frame rate: `(speedup_factor, practical_fps)`.
    ///
    /// Reference: 30 fps focused beam; speedup = N_angles.
    #[must_use]
    pub fn frame_rate_estimate(&self) -> (f64, f64) {
        let focused_fps = 30.0;
        let speedup = self.config.num_angles as f64;
        (speedup, focused_fps * speedup)
    }
}
