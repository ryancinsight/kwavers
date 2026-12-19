//! Fourier domain reconstruction for photoacoustic imaging
//!
//! **Heuristic, not a reference inversion.** The trace kernel is the 2D
//! (cylindrical) ramp `|ω|`; the 3D spherical inversion applies `iω` to the
//! pressure, and a Fourier-slice gridding needs `G = c²P/(iω)`. The angular
//! spectrum also uses only the sensor's `x` coordinate. Only the wavenumber →
//! bin mapping and the unshifted FFT order are verified (Refs kwavers#1451).
//! The heuristic accepts only axis-aligned planar arrays on a zero-origin grid.
//! `PlaneRecon` implements approximate UBP, not the Köstli Fourier inversion.
//!
//! References:
//! - Norton (1980) "Reconstruction from projections"
//! - Kostli et al. (2001) "Temporal backward projection of optoacoustic pressure"

use apollo::{fft_1d_leto, Complex64 as ApolloComplex64};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_core::traversal::zip_mut;
use kwavers_math::fft::{
    apply_spectral_response_1d, wavenumber_bin_positive_nyquist, wavenumber_vec_positive_nyquist,
    Complex64, Fft3dInOutExt, Shape3D, FFT_CACHE_3D,
};
use kwavers_signal::{apodization_value, SignalWindowType};
use leto::{Array1, Array2, Array3, ArrayView2};
use leto::{Array1 as LetoArray1, Array3 as LetoArray3};
use std::f64::consts::PI;

use crate::reconstruction::ReconstructionFilterType;

/// Fourier domain reconstruction algorithm
///
/// The k-space grid is the unshifted DFT grid of the reconstruction volume:
/// bin `i` of an `n`-point axis of spacing `d` holds the physical wavenumber
/// of [`wavenumber_vec_positive_nyquist`]`(n, d)[i]`, index 0 is DC, and the
/// inverse FFT therefore needs no `ifftshift` (kwavers#1451).
#[derive(Debug)]
pub struct FourierReconstructor {
    grid_size: [usize; 3],
    /// Physical voxel spacing `[dx, dy, dz]` (m) that maps wavenumbers to bins.
    grid_spacing: [f64; 3],
    sound_speed: f64,
    sampling_frequency: f64,
}

impl FourierReconstructor {
    /// Create new Fourier domain reconstructor on a grid of `grid_size`
    /// voxels spaced `grid_spacing` metres apart.
    pub fn new(
        grid_size: [usize; 3],
        grid_spacing: [f64; 3],
        sound_speed: f64,
        sampling_frequency: f64,
    ) -> Self {
        Self {
            grid_size,
            grid_spacing,
            sound_speed,
            sampling_frequency,
        }
    }

    /// Perform the legacy Fourier heuristic on time-major pressure data.
    ///
    /// The planar restriction prevents silent use for nonplanar arrays; it
    /// does not make the x-only angular spectrum a reference inversion.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn reconstruct(
        &self,
        sensor_data: ArrayView2<f64>,
        sensor_positions: &[[f64; 3]],
    ) -> KwaversResult<Array3<f64>> {
        super::validate_time_major_record(sensor_data, sensor_positions)?;
        let [n_time, _n_sensors] = sensor_data.shape();
        let [nx, ny, nz] = self.grid_size;
        if !(self.sound_speed.is_finite()
            && self.sound_speed > 0.0
            && self.sampling_frequency.is_finite()
            && self.sampling_frequency > 0.0
            && self.grid_spacing.iter().all(|d| d.is_finite() && *d > 0.0))
            || nx == 0
            || ny == 0
            || nz == 0
            || nx.checked_mul(ny).and_then(|n| n.checked_mul(nz)).is_none()
        {
            return Err(KwaversError::InvalidInput(
                "invalid FourierDomain grid or sampling".to_owned(),
            ));
        }
        // There is no detector-plane rotation in the legacy angular spectrum.
        // Require one constant Cartesian coordinate; oblique planes are also
        // unsupported. Do not pretend a nearly planar 3D aperture is planar.
        let first = sensor_positions[0];
        if !(0..3).any(|axis| sensor_positions.iter().all(|p| p[axis] == first[axis])) {
            return Err(KwaversError::FeatureNotAvailable(
                "FourierDomain heuristic requires an axis-aligned planar sensor array".to_owned(),
            ));
        }

        // Initialize k-space representation
        let mut k_space = LetoArray3::zeros([nx, ny, nz]);

        // Process each sensor
        for (sensor_idx, sensor_pos) in sensor_positions.iter().enumerate() {
            // Get sensor signal
            let signal = sensor_data
                .slice_with::<1>(&s![.., sensor_idx])
                .expect("invariant: sensor index within column count");

            // Heuristic 2D ramp |ω|; see the module docs for the 3D kernels.
            let filtered_signal = self.apply_ramp_filter(&signal.to_contiguous());

            // Compute angular spectrum for this sensor
            let angular_spectrum = self.compute_angular_spectrum(&filtered_signal, sensor_pos)?;

            // Add to k-space using projection theorem
            self.add_to_k_space(&mut k_space, &angular_spectrum, sensor_pos, n_time)?;
        }

        // Apply k-space filter for regularization
        self.apply_k_space_filter(&mut k_space);

        // Inverse Fourier transform to get spatial image
        self.inverse_fourier_transform(&k_space)
    }

    /// Ramp filter `|f|/f_N`, the shared Ram-Lak response of
    /// [`ReconstructionFilterType::response`]: even in `f`, so a real trace
    /// stays real (Kak & Slaney 1988, ch. 3). This is the 2D/cylindrical
    /// kernel, kept as a heuristic; it is not the 3D spherical-inversion
    /// kernel (see the module docs).
    fn apply_ramp_filter(&self, signal: &Array1<f64>) -> Array1<f64> {
        let n = signal.len();
        apply_spectral_response_1d(signal, self.sampling_frequency, |i, _, _| {
            ReconstructionFilterType::RamLak.bin_response(i, n)
        })
    }

    /// Compute angular spectrum from filtered sensor data
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn compute_angular_spectrum(
        &self,
        filtered_signal: &Array1<f64>,
        sensor_pos: &[f64; 3],
    ) -> KwaversResult<Array2<Complex64>> {
        let n_time = filtered_signal.len();
        let n_freq = n_time / 2 + 1;

        let signal = LetoArray1::from_shape_vec(
            [n_time],
            filtered_signal.iter().cloned().collect::<Vec<_>>(),
        )
        .expect("photoacoustic angular-spectrum signal length must match its Leto shape");
        let complex_signal = fft_1d_leto(signal.view());

        // Create angular spectrum (frequency vs angle)
        let n_angles = 180; // Angular resolution
        let mut angular_spectrum = Array2::zeros((n_freq, n_angles));

        // Map frequency components to angular components
        for f_idx in 0..n_freq {
            let freq = f_idx as f64 * self.sampling_frequency / n_time as f64;
            let k = TWO_PI * freq / self.sound_speed; // Wave number

            for angle_idx in 0..n_angles {
                let theta = angle_idx as f64 * PI / n_angles as f64;

                // Project onto this angle
                let projection_factor = ApolloComplex64::new(
                    (k * sensor_pos[0] * theta.cos()).cos(),
                    (k * sensor_pos[0] * theta.cos()).sin(),
                );

                let projected = complex_signal[f_idx] * projection_factor;
                angular_spectrum[[f_idx, angle_idx]] = Complex64::new(projected.re, projected.im);
            }
        }

        Ok(angular_spectrum)
    }

    /// Add angular spectrum to k-space representation
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn add_to_k_space(
        &self,
        k_space: &mut LetoArray3<Complex64>,
        angular_spectrum: &Array2<Complex64>,
        sensor_pos: &[f64; 3],
        n_time: usize,
    ) -> KwaversResult<()> {
        let [nx, ny, nz] = self.grid_size;
        let [dx, dy, dz] = self.grid_spacing;
        let [n_freq, n_angles] = angular_spectrum.shape();

        // Map angular spectrum to k-space using projection theorem
        for f_idx in 0..n_freq {
            // Same frequency axis as `compute_angular_spectrum`.
            let freq = f_idx as f64 * self.sampling_frequency / n_time as f64;
            let k_mag = TWO_PI * freq / self.sound_speed;

            for angle_idx in 0..n_angles {
                let theta = angle_idx as f64 * PI / n_angles as f64;
                let phi = sensor_pos[1].atan2(sensor_pos[0]); // Azimuthal angle

                // Convert spherical to Cartesian k-space coordinates
                let kx = k_mag * theta.sin() * phi.cos();
                let ky = k_mag * theta.sin() * phi.sin();
                let kz = k_mag * theta.cos();

                // Nearest DFT bin of each physical wavenumber component;
                // components beyond Nyquist would alias and are dropped.
                let (Some(ix), Some(iy), Some(iz)) = (
                    wavenumber_bin_positive_nyquist(kx, nx, dx),
                    wavenumber_bin_positive_nyquist(ky, ny, dy),
                    wavenumber_bin_positive_nyquist(kz, nz, dz),
                ) else {
                    continue;
                };

                // Add contribution (with proper weighting for spherical integration)
                let weight = theta.sin(); // Jacobian for spherical coordinates
                k_space[[ix, iy, iz]] += angular_spectrum[[f_idx, angle_idx]] * weight;
            }
        }

        Ok(())
    }

    /// Apply k-space filter for noise suppression and regularization.
    ///
    /// Hann apodization of the radial wavenumber normalized per axis to its
    /// Nyquist wavenumber, `ν = |(k_x·dx, k_y·dy, k_z·dz)| / π`: unity at DC,
    /// zero at and beyond `ν = 1`. Bins follow the unshifted DFT order.
    fn apply_k_space_filter(&self, k_space: &mut LetoArray3<Complex64>) {
        let [nx, ny, nz] = self.grid_size;
        let [dx, dy, dz] = self.grid_spacing;
        let normalized = |n: usize, d: f64| -> Vec<f64> {
            wavenumber_vec_positive_nyquist(n, d)
                .into_iter()
                .map(|k| k * d / PI)
                .collect()
        };
        let (ux, uy, uz) = (normalized(nx, dx), normalized(ny, dy), normalized(nz, dz));
        for (ix, kx) in ux.iter().enumerate() {
            for (iy, ky) in uy.iter().enumerate() {
                for (iz, kz) in uz.iter().enumerate() {
                    let nu = kz.mul_add(*kz, kx.mul_add(*kx, ky * ky)).sqrt();
                    k_space[[ix, iy, iz]] *= apodization_value(SignalWindowType::Hann, nu);
                }
            }
        }
    }

    /// Inverse Fourier transform to get spatial image
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn inverse_fourier_transform(
        &self,
        k_space: &LetoArray3<Complex64>,
    ) -> KwaversResult<Array3<f64>> {
        let [nx, ny, nz] = self.grid_size;
        let fft = FFT_CACHE_3D.get_or_create(
            Shape3D::new(nx, ny, nz)
                .expect("invariant: reconstruction grid dimensions are non-zero"),
        );
        let mut result_leto = LetoArray3::<f64>::zeros([nx, ny, nz]);
        let mut scratch = LetoArray3::<Complex64>::from_elem([nx, ny, nz], Complex64::default());
        fft.inverse_into(k_space, &mut result_leto, &mut scratch);
        let mut result = Array3::from_shape_vec([nx, ny, nz], result_leto.into_vec())
            .expect("photoacoustic inverse FFT output shape must match reconstruction grid");

        // Positivity constraint: the initial pressure of an absorber is non-negative.
        zip_mut(result.view_mut(), (), |x, ()| *x = x.max(0.0));

        Ok(result)
    }
}

#[cfg(test)]
#[path = "tests_fourier.rs"]
mod tests;
