//! Transverse spectral diffraction, shared by every single-frequency KZK scheme.
//!
//! One axial step multiplies each transverse mode of the field by a factor
//! `H(k_T², Δz)` that depends on neither the field nor the retarded time. A
//! scheme is that formula alone ([`TransverseScheme`]); the factor table and the
//! transforms (`transverse_lanes`) are the same for all of them.

use std::fmt;
use std::marker::PhantomData;

use kwavers_core::constants::numerical::TWO_PI;
use kwavers_math::fft::Complex64;
use leto::{Array3, ArrayViewMut2};

use super::spectral_helpers::wavenumber_vec;
use super::transverse_lanes::TransverseLanes;
use super::KZKConfig;

/// The factor that one axial step applies to a transverse mode.
pub trait TransverseScheme: fmt::Debug + Send + Sync + 'static {
    /// `H` for the squared transverse wavenumber `kt2` (rad²/m²), the reference
    /// wavenumber `k0 = ω₀/c₀` (rad/m) and the step `step_size` (m).
    fn transfer(kt2: f64, k0: f64, step_size: f64) -> Complex64;
}

/// Amplitude factor of a mode with `k_T > k₀`, which decays instead of oscillating.
///
/// It decays in a backward step too: its inverse would amplify rounding noise
/// without bound.
pub(super) fn evanescent(kt2: f64, k0: f64, step_size: f64) -> Complex64 {
    let decay = (kt2 - k0 * k0).sqrt() * step_size.abs();
    Complex64::new((-decay).exp(), 0.0)
}

/// Spectral diffraction operator for the scheme `S`.
///
/// It keeps the factors of the last step size, because a march repeats one
/// step, and the scratch of its first group of samples.
pub struct TransverseDiffraction<S> {
    /// `k_T²` of each mode as `[ky][kx]`, the order in which it is filtered.
    kt2: Vec<f64>,
    k0: f64,
    /// `H` of each mode for the step size beside it.
    transfer: Vec<Complex64>,
    step_size: Option<f64>,
    lanes: TransverseLanes,
    scheme: PhantomData<S>,
}

impl<S> fmt::Debug for TransverseDiffraction<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TransverseDiffraction")
            .field("scheme", &std::any::type_name::<S>())
            .field("shape", &self.lanes.shape())
            .field("k0", &self.k0)
            .field("step_size", &self.step_size)
            .finish_non_exhaustive()
    }
}

impl<S: TransverseScheme> TransverseDiffraction<S> {
    /// Create the operator for the grid and frequency of `config`.
    #[must_use]
    pub fn new(config: &KZKConfig) -> Self {
        let kxs = wavenumber_vec(config.nx, config.dx);
        let kt2: Vec<f64> = wavenumber_vec(config.ny, config.dx)
            .iter()
            .flat_map(|ky| kxs.iter().map(move |kx| kx * kx + ky * ky))
            .collect();
        Self {
            transfer: vec![Complex64::default(); kt2.len()],
            kt2,
            k0: TWO_PI * config.frequency / config.c0,
            step_size: None,
            lanes: TransverseLanes::new(config.nx, config.ny),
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
        let [nx, ny] = self.lanes.shape();
        assert_eq!(field.shape(), [nx, ny], "KZK diffraction plane shape");
        let (source, transfer) = (field.as_view(), &self.transfer);
        let plane = self.lanes.filter_group(
            1,
            |x, row| {
                for (y, value) in row.iter_mut().enumerate() {
                    *value = source[[x, y]];
                }
            },
            |_, y, column| multiply(column, &transfer[y * nx..]),
        );
        for (x, row) in plane.chunks_exact(ny).enumerate() {
            for (y, &value) in row.iter().enumerate() {
                field[[x, y]] = value;
            }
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
        assert_eq!([nx, ny], self.lanes.shape(), "KZK diffraction field shape");
        let values = field
            .as_slice_mut()
            .expect("invariant: KZK field is standard-layout");
        let transfer = &self.transfer;
        self.lanes.filter_field(values, nt, 0, |_, y, column| {
            multiply(column, &transfer[y * nx..]);
        });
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

fn multiply(column: &mut [Complex64], factors: &[Complex64]) {
    for (mode, &factor) in column.iter_mut().zip(factors) {
        *mode *= factor;
    }
}

#[cfg(test)]
mod tests {
    use super::super::transverse_lanes::GROUP;
    use super::super::{
        complex_parabolic_diffraction::Parabolic, pade11_diffraction::Pade11,
        pade22_diffraction::Pade22, wide_angle_diffraction::WideAngle,
    };
    use super::*;
    use apollo::{fft_2d_complex, ifft_2d_complex};
    use leto::Array2;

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

    /// Equal to within the rounding of two different transform routines.
    fn assert_near(actual: &Array3<Complex64>, expected: &Array3<Complex64>) {
        for (index, value) in actual.indexed_iter() {
            let difference = (*value - expected[index]).norm();
            assert!(difference <= 1.0e-14, "{index:?}: off by {difference:e}");
        }
    }

    fn check<S: TransverseScheme>() {
        // Grids finer than half a wavelength also carry evanescent modes.
        for (nx, ny, nt, dx) in [
            (12, 8, 2 * GROUP + 5, 2.0e-4),
            (8, 12, GROUP, 1.0e-3),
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
                assert_near(&whole, &expected);

                let mut planes = field.clone();
                for t in 0..nt {
                    let mut plane = planes.index_axis_mut::<2>(2, t).unwrap();
                    operator.apply_complex(&mut plane, step_size);
                }
                assert_near(&planes, &expected);
            }
        }
    }

    #[test]
    fn grouped_planes_match_the_definition() {
        check::<Parabolic>();
        check::<Pade11>();
        check::<Pade22>();
        check::<WideAngle>();
    }
}
