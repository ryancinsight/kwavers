use leto::Array3;
use moirai_parallel::{enumerate_mut_with, Adaptive};

pub(super) fn fill_rho_c_squared(output: &mut Array3<f64>, rho0: &Array3<f64>, c0: &Array3<f64>) {
    assert_eq!(
        output.shape(),
        rho0.shape(),
        "invariant: FDTD rho*c^2 output shape matches density field"
    );
    assert_eq!(
        output.shape(),
        c0.shape(),
        "invariant: FDTD rho*c^2 output shape matches sound-speed field"
    );

    if let (Some(output_values), Some(rho_values), Some(c_values)) =
        (output.as_slice_mut(), rho0.as_slice(), c0.as_slice())
    {
        enumerate_mut_with::<Adaptive, _, _>(output_values, |index, value| {
            let c = c_values[index];
            *value = rho_values[index] * c * c;
        });
    } else {
        let [nx, ny, nz] = output.shape();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = c0[[i, j, k]];
                    output[[i, j, k]] = rho0[[i, j, k]] * c * c;
                }
            }
        }
    }
}

pub(super) fn fill_nonlinear_coeff(
    output: &mut Array3<f64>,
    beta: &Array3<f64>,
    rho0: &Array3<f64>,
    c2: &Array3<f64>,
) {
    assert_eq!(
        output.shape(),
        beta.shape(),
        "invariant: FDTD nonlinear coefficient shape matches beta field"
    );
    assert_eq!(
        output.shape(),
        rho0.shape(),
        "invariant: FDTD nonlinear coefficient shape matches density field"
    );
    assert_eq!(
        output.shape(),
        c2.shape(),
        "invariant: FDTD nonlinear coefficient shape matches squared sound-speed field"
    );

    if let (Some(output_values), Some(beta_values), Some(rho_values), Some(c2_values)) = (
        output.as_slice_mut(),
        beta.as_slice(),
        rho0.as_slice(),
        c2.as_slice(),
    ) {
        enumerate_mut_with::<Adaptive, _, _>(output_values, |index, value| {
            *value = beta_values[index] / (rho_values[index] * c2_values[index]);
        });
    } else {
        let [nx, ny, nz] = output.shape();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    output[[i, j, k]] = beta[[i, j, k]] / (rho0[[i, j, k]] * c2[[i, j, k]]);
                }
            }
        }
    }
}
