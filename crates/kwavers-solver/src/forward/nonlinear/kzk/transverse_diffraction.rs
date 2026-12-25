//! Transverse spectral diffraction, shared by every single-frequency KZK scheme.
//!
//! One axial step multiplies each transverse mode of the field by a factor
//! `H(k_T², Δz)` that depends on neither the field nor the retarded time. A
//! scheme is that formula alone ([`TransverseScheme`]); the transforms, the
//! factor table and the data movement are the same for all of them.
//!
//! # Memory access
//!
//! The field is stored as `[nx, ny, nt]`, so one transverse plane touches a new
//! page per element. Planes are therefore gathered and scattered in groups of
//! [`PLANES`] neighbouring time samples, which share cache lines and pages.

use std::fmt;
use std::marker::PhantomData;

use apollo::{fft_2d_complex_inplace, ifft_2d_complex_inplace};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_math::fft::Complex64;
use leto::{Array2, Array3, ArrayViewMut2};
use moirai_parallel::{for_each_chunk_mut_enumerated_with, Adaptive};

use super::spectral_helpers::wavenumber_vec;
use super::KZKConfig;

/// Planes transformed together. Sixteen samples fill four cache lines.
const PLANES: usize = 16;

/// The factor that one axial step applies to a transverse mode.
pub trait TransverseScheme: fmt::Debug + Send + Sync + 'static {
    /// `H` for the squared transverse wavenumber `kt2` (rad²/m²), the reference
    /// wavenumber `k0 = ω₀/c₀` (rad/m) and the step `step_size` (m).
    fn transfer(kt2: f64, k0: f64, step_size: f64) -> Complex64;
}

/// Amplitude factor of a mode with `k_T > k₀`, which decays instead of oscillating.
pub(super) fn evanescent(kt2: f64, k0: f64, step_size: f64) -> Complex64 {
    let decay = (kt2 - k0 * k0).sqrt() * step_size;
    Complex64::new((-decay).exp(), 0.0)
}

/// Spectral diffraction operator for the scheme `S`.
///
/// It keeps the factors of the last step size, because a march repeats one
/// step, and it allocates nothing after the first full group of planes.
pub struct TransverseDiffraction<S> {
    /// `k_T²` of each mode, row-major `[nx, ny]`.
    kt2: Vec<f64>,
    k0: f64,
    /// `H` of each mode for the step size beside it.
    transfer: Vec<Complex64>,
    step_size: Option<f64>,
    /// A group of time samples as `[x][sample][y]`.
    rows: Vec<Complex64>,
    planes: Vec<Array2<Complex64>>,
    scheme: PhantomData<S>,
}

impl<S> fmt::Debug for TransverseDiffraction<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransverseDiffraction")
            .field("scheme", &std::any::type_name::<S>())
            .field("shape", &self.planes[0].shape())
            .field("k0", &self.k0)
            .field("step_size", &self.step_size)
            .finish_non_exhaustive()
    }
}

impl<S: TransverseScheme> TransverseDiffraction<S> {
    /// Create the operator for the grid and frequency of `config`.
    #[must_use]
    pub fn new(config: &KZKConfig) -> Self {
        let kys = wavenumber_vec(config.ny, config.dx);
        let kt2: Vec<f64> = wavenumber_vec(config.nx, config.dx)
            .iter()
            .flat_map(|kx| kys.iter().map(move |ky| kx * kx + ky * ky))
            .collect();
        Self {
            transfer: vec![Complex64::default(); kt2.len()],
            kt2,
            k0: TWO_PI * config.frequency / config.c0,
            step_size: None,
            rows: Vec::new(),
            planes: vec![Array2::zeros([config.nx, config.ny])],
            scheme: PhantomData,
        }
    }

    /// Diffract one transverse plane by `step_size` metres.
    ///
    /// # Panics
    ///
    /// Panics if the plane does not have the operator's shape.
    pub fn apply_complex(&mut self, field: &mut ArrayViewMut2<Complex64>, step_size: f64) {
        self.prepare(step_size);
        let plane = &mut self.planes[0];
        assert_eq!(field.shape(), plane.shape(), "KZK diffraction plane shape");
        for (value, &sample) in plane.iter_mut().zip(field.as_view().iter()) {
            *value = sample;
        }
        propagate(plane, &self.transfer);
        for (([_, _], value), &sample) in field
            .reborrow()
            .indexed_iter_mut()
            .expect("invariant: 2-D field view yields indexed iterator")
            .zip(self.planes[0].iter())
        {
            *value = sample;
        }
    }

    /// Diffract every retarded-time sample of the field by `step_size` metres.
    ///
    /// # Panics
    ///
    /// Panics if the transverse shape differs from the operator's, or if the
    /// field is not in standard layout.
    pub fn apply_full(&mut self, field: &mut Array3<Complex64>, step_size: f64) {
        self.prepare(step_size);
        let [nx, ny, nt] = field.shape();
        assert_eq!(
            [nx, ny],
            self.planes[0].shape(),
            "KZK diffraction field shape"
        );
        let values = field
            .as_slice_mut()
            .expect("invariant: KZK field is standard-layout");
        for start in (0..nt).step_by(PLANES) {
            let count = PLANES.min(nt - start);
            self.planes
                .resize_with(count.max(self.planes.len()), || Array2::zeros([nx, ny]));
            self.rows
                .resize(nx * count.max(PLANES.min(nt)) * ny, Complex64::default());

            let rows = &mut self.rows[..nx * count * ny];
            let source: &[Complex64] = values;
            for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(rows, count * ny, |i, rows| {
                let slab = &source[i * ny * nt..][..ny * nt];
                for (j, series) in slab.chunks_exact(nt).enumerate() {
                    for (p, &value) in series[start..start + count].iter().enumerate() {
                        rows[p * ny + j] = value;
                    }
                }
            });

            let (rows, transfer) = (&self.rows, &self.transfer);
            let planes = &mut self.planes[..count];
            for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(planes, 1, |p, plane| {
                let target = plane_values_mut(&mut plane[0]);
                for (i, row) in target.chunks_exact_mut(ny).enumerate() {
                    row.copy_from_slice(&rows[(i * count + p) * ny..][..ny]);
                }
                propagate(&mut plane[0], transfer);
            });

            let planes: Vec<&[Complex64]> = self.planes[..count].iter().map(plane_values).collect();
            for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(values, ny * nt, |i, slab| {
                for (j, series) in slab.chunks_exact_mut(nt).enumerate() {
                    for (value, plane) in series[start..start + count].iter_mut().zip(&planes) {
                        *value = plane[i * ny + j];
                    }
                }
            });
        }
    }

    fn prepare(&mut self, step_size: f64) {
        if self.step_size != Some(step_size) {
            for (factor, &kt2) in self.transfer.iter_mut().zip(&self.kt2) {
                *factor = S::transfer(kt2, self.k0, step_size);
            }
            self.step_size = Some(step_size);
        }
    }
}

/// Multiply the spectrum of `plane` by `transfer`.
fn propagate(plane: &mut Array2<Complex64>, transfer: &[Complex64]) {
    fft_2d_complex_inplace(plane);
    for (mode, &factor) in plane_values_mut(plane).iter_mut().zip(transfer) {
        *mode *= factor;
    }
    ifft_2d_complex_inplace(plane);
}

fn plane_values(plane: &Array2<Complex64>) -> &[Complex64] {
    plane
        .as_slice()
        .expect("invariant: KZK diffraction plane is standard-layout")
}

fn plane_values_mut(plane: &mut Array2<Complex64>) -> &mut [Complex64] {
    plane
        .as_slice_mut()
        .expect("invariant: KZK diffraction plane is standard-layout")
}

#[cfg(test)]
mod tests {
    use super::super::{
        complex_parabolic_diffraction::Parabolic, pade11_diffraction::Pade11,
        pade22_diffraction::Pade22, wide_angle_diffraction::WideAngle,
    };
    use super::*;
    use apollo::{fft_2d_complex, ifft_2d_complex};

    /// The definition, one plane at a time and with no cached factor.
    fn reference<S: TransverseScheme>(
        field: &Array3<Complex64>,
        config: &KZKConfig,
        step_size: f64,
    ) -> Array3<Complex64> {
        let [nx, ny, nt] = field.shape();
        let (kxs, kys) = (wavenumber_vec(nx, config.dx), wavenumber_vec(ny, config.dx));
        let k0 = TWO_PI * config.frequency / config.c0;
        let mut result = field.clone();
        for t in 0..nt {
            let mut spectrum =
                fft_2d_complex(&Array2::from_shape_fn([nx, ny], |[i, j]| field[[i, j, t]]));
            for i in 0..nx {
                for j in 0..ny {
                    let kt2 = kxs[i] * kxs[i] + kys[j] * kys[j];
                    spectrum[[i, j]] *= S::transfer(kt2, k0, step_size);
                }
            }
            let plane = ifft_2d_complex(&spectrum);
            for i in 0..nx {
                for j in 0..ny {
                    result[[i, j, t]] = plane[[i, j]];
                }
            }
        }
        result
    }

    fn check<S: TransverseScheme>() {
        // Grids finer than half a wavelength also carry evanescent modes.
        for (nx, ny, nt, dx) in [
            (12, 8, 2 * PLANES + 5, 2.0e-4),
            (8, 12, PLANES, 1.0e-3),
            (5, 7, 1, 2.0e-4),
        ] {
            let config = KZKConfig {
                nx,
                ny,
                dx,
                nt,
                ..KZKConfig::default()
            };
            let field = Array3::from_shape_fn([nx, ny, nt], |[i, j, t]| {
                let phase = (i * i + 3 * j + 5 * t) as f64;
                Complex64::new(phase.sin(), (0.7 * phase).cos())
            });
            let mut operator = TransverseDiffraction::<S>::new(&config);
            // The first factors must not survive a change of the step size.
            for step_size in [2.0e-4, 2.0e-4, 5.0e-4, -2.0e-4] {
                let expected = reference::<S>(&field, &config, step_size);
                let mut whole = field.clone();
                operator.apply_full(&mut whole, step_size);
                assert_eq!(whole, expected, "{nx}x{ny}x{nt}, step {step_size}");

                let mut planes = field.clone();
                for t in 0..nt {
                    let mut plane = planes.index_axis_mut::<2>(2, t).unwrap();
                    operator.apply_complex(&mut plane, step_size);
                }
                assert_eq!(
                    planes, expected,
                    "{nx}x{ny}x{nt} by plane, step {step_size}"
                );
            }
        }
    }

    #[test]
    fn grouped_planes_match_the_definition_bit_for_bit() {
        check::<Parabolic>();
        check::<Pade11>();
        check::<Pade22>();
        check::<WideAngle>();
    }
}
