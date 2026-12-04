//! Shared pseudospectral derivative helper for the VTI elastic solver.

use kwavers_math::fft::{Complex64, Fft3d, Fft3dInOutExt};
use leto::Array3;

#[derive(Debug, Clone, Copy)]
pub(crate) enum SpectralAxis {
    X,
    Y,
    Z,
}

impl SpectralAxis {
    fn multiplier_index(self, linear_index: usize, ny: usize, nz: usize) -> usize {
        match self {
            Self::X => linear_index / (ny * nz),
            Self::Y => (linear_index / nz) % ny,
            Self::Z => linear_index % nz,
        }
    }
}

pub(crate) fn spectral_derivative(
    fft: &Fft3d,
    field: &Array3<f64>,
    multiplier: &[f64],
    axis: SpectralAxis,
    spectral_field: &mut Array3<Complex64>,
    spectral_scratch: &mut Array3<Complex64>,
    out: &mut Array3<f64>,
) {
    fft.forward_into(field, spectral_field);

    let ny = field.shape()[1];
    let nz = field.shape()[2];
    if let Some(values) = spectral_field.as_slice_mut() {
        for (index, value) in values.iter_mut().enumerate() {
            let axis_index = axis.multiplier_index(index, ny, nz);
            *value *= Complex64::new(0.0, multiplier[axis_index]);
        }
    } else {
        let [nx, ny, nz] = field.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let factor = match axis {
                        SpectralAxis::X => multiplier[i],
                        SpectralAxis::Y => multiplier[j],
                        SpectralAxis::Z => multiplier[k],
                    };
                    spectral_field[[i, j, k]] *= Complex64::new(0.0, factor);
                }
            }
        }
    }

    fft.inverse_into(spectral_field, out, spectral_scratch);
}
