//! Periodic interpolation of real-valued velocity components.

use kwavers_grid::GridDimension;
use kwavers_math::fft::{fftfreq, Complex64, PlanCacheProvider, Shape1D};
use leto::Array3;

/// Shift a staggered component back half a cell along its periodic axis.
///
/// The phase at signed frequency f (cycles per sample) is −πf. A real
/// field retains every mode below Nyquist, including the constant mode.
/// For even lengths the unpaired Nyquist coefficient has zero real part
/// after a half-cell shift. A singleton component therefore stays constant.
///
/// With N total values and axis length n, the work is O(N log n). Each
/// transverse line reuses the same Apollo plan, phase factors and complex
/// line buffer. The output is real and has the input shape.
///
/// For a zero ghost boundary use [`super::interpolate_staggered_to_collocated_linear`].
#[must_use]
pub fn interpolate_staggered_to_collocated_spectral(
    u: &Array3<f64>,
    axis: GridDimension,
) -> Array3<f64> {
    let [along, a, b] = match axis {
        GridDimension::X => [0, 1, 2],
        GridDimension::Y => [1, 0, 2],
        GridDimension::Z => [2, 0, 1],
    };
    let shape = u.shape();
    let n = shape[along];
    if n <= 1 || shape.contains(&0) {
        return u.clone();
    }
    let Ok(length) = Shape1D::new(n) else {
        unreachable!("the transform length is positive")
    };
    let plan = <f64 as PlanCacheProvider>::get_1d_plan(length);
    let phase: Vec<_> = fftfreq(n, 1.0_f64)
        .into_iter()
        .map(|f| {
            if f.abs() == 0.5 {
                return Complex64::default();
            }
            let (sin, cos) = (-std::f64::consts::PI * f).sin_cos();
            Complex64::new(cos, sin)
        })
        .collect();
    let mut line = vec![Complex64::default(); n];
    let mut result = Array3::zeros(shape);
    let mut index = [0; 3];
    for i in 0..shape[a] {
        index[a] = i;
        for j in 0..shape[b] {
            index[b] = j;
            for (k, sample) in line.iter_mut().enumerate() {
                index[along] = k;
                *sample = Complex64::new(u[index], 0.0);
            }
            plan.forward_complex_slice_inplace(&mut line);
            for (bin, shift) in line.iter_mut().zip(&phase) {
                *bin *= *shift;
            }
            plan.inverse_complex_slice_inplace(&mut line);
            for (k, sample) in line.iter().enumerate() {
                index[along] = k;
                result[index] = sample.re;
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recorder::interpolate_staggered_to_collocated_linear;
    use std::f64::consts::TAU;

    #[test]
    fn periodic_modes_recover_amplitude_and_phase_on_each_axis() {
        for (axis, dimension) in [GridDimension::X, GridDimension::Y, GridDimension::Z]
            .into_iter()
            .enumerate()
        {
            for (n, mode) in [(40, 10), (40, 4), (15, 7)] {
                let mut shape = [2, 3, 4];
                shape[axis] = n;
                let omega = TAU * mode as f64 / n as f64;
                let field = Array3::from_shape_fn(shape, |idx| {
                    let dc = idx[(axis + 1) % 3] as f64;
                    dc + (omega * (idx[axis] as f64 + 0.5) + 0.3).cos()
                });
                let spectral = interpolate_staggered_to_collocated_spectral(&field, dimension);
                let linear = interpolate_staggered_to_collocated_linear(&field, axis);
                for i in 0..shape[0] {
                    for j in 0..shape[1] {
                        for k in 0..shape[2] {
                            let idx = [i, j, k];
                            let dc = idx[(axis + 1) % 3] as f64;
                            let wave = (omega * idx[axis] as f64 + 0.3).cos();
                            assert!((spectral[idx] - dc - wave).abs() < 1e-12);
                            if idx[axis] > 0 {
                                assert!(
                                    (linear[idx] - dc - wave * (omega * 0.5).cos()).abs() < 1e-12
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn real_nyquist_projection_and_singleton_are_explicit() {
        let field =
            Array3::from_shape_fn([1, 2, 8], |[_, _, k]| if k % 2 == 0 { 5.0 } else { 1.0 });
        let out = interpolate_staggered_to_collocated_spectral(&field, GridDimension::Z);
        assert!(out.iter().all(|&v| (v - 3.0).abs() < 1e-12));
        let singleton = interpolate_staggered_to_collocated_spectral(&field, GridDimension::X);
        assert!(singleton.iter().eq(field.iter()));
    }
}
