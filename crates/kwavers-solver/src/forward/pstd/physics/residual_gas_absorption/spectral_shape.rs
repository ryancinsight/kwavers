use crate::forward::lanes::for_each_z_lane;
use leto::Array3;

pub(super) fn multiply_spectral_shape(
    spectrum: &mut Array3<kwavers_math::fft::Complex64>,
    shape: &Array3<f64>,
) {
    assert_eq!(
        spectrum.shape(),
        shape.shape(),
        "invariant: residual-gas spectral field shape matches spectral shape"
    );

    if let (Some(spectrum_values), Some(shape_values)) = (spectrum.as_slice_mut(), shape.as_slice())
    {
        let [_nx, ny, nz] = shape.shape();
        let element_bytes = size_of::<kwavers_math::fft::Complex64>() + size_of::<f64>();
        for_each_z_lane(
            spectrum_values,
            [ny, nz],
            element_bytes,
            |start, _, _, lane| {
                for (spectrum, &factor) in lane.iter_mut().zip(&shape_values[start..start + nz]) {
                    *spectrum *= factor;
                }
            },
        );
        return;
    }

    let [nx, ny, nz] = spectrum.shape();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                spectrum[[i, j, k]] *= shape[[i, j, k]];
            }
        }
    }
}
