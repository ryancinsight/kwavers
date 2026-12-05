use crate::fft::Complex64;
use crate::numerics::operators::spectral::derivative::PseudospectralDerivative;
use crate::numerics::operators::spectral::trait_def::SpectralOperatorTrait;
use eunomia::assert_abs_diff_eq;
use kwavers_core::constants::numerical::{FOUR_PI, TWO_PI};
use leto::{Array1, Array3};
use std::f64::consts::PI;

fn assert_arrays_close(actual: &Array3<f64>, expected: &Array3<f64>, epsilon: f64) {
    assert_eq!(actual.shape(), expected.shape());
    for (actual, expected) in actual.iter().zip(expected.iter()) {
        assert_abs_diff_eq!(*actual, *expected, epsilon = epsilon);
    }
}

#[test]
fn test_wavenumber_vector() {
    let n = 8;
    let d = 0.1;
    let k = PseudospectralDerivative::wavenumber_vector(n, d);

    assert_eq!(k.size(), n);
    assert_abs_diff_eq!(k[0], 0.0, epsilon = 1e-15);
    assert_abs_diff_eq!(k[1], -k[n - 1], epsilon = 1e-10);
}

#[test]
fn test_pseudospectral_creation() {
    let op = PseudospectralDerivative::new(64, 64, 64, 0.001, 0.001, 0.001).unwrap();

    let (kx, ky, kz) = op.wavenumber_grid();
    assert_eq!(kx.size(), 64);
    assert_eq!(ky.size(), 64);
    assert_eq!(kz.size(), 64);
}

#[test]
fn test_nyquist_wavenumber() {
    let dx = 0.001;
    let op = PseudospectralDerivative::new(100, 100, 100, dx, dx, dx).unwrap();

    let (kx_nyq, ky_nyq, kz_nyq) = op.nyquist_wavenumber();
    let expected = PI / dx;
    assert_abs_diff_eq!(kx_nyq, expected, epsilon = 1e-10);
    assert_abs_diff_eq!(ky_nyq, expected, epsilon = 1e-10);
    assert_abs_diff_eq!(kz_nyq, expected, epsilon = 1e-10);
}

#[test]
fn test_invalid_grid_spacing() {
    assert!(PseudospectralDerivative::new(10, 10, 10, -0.1, 0.1, 0.1).is_err());
}

#[test]
fn test_derivative_x_sine_wave() {
    let nx = 64;
    let ny = 4;
    let nz = 4;
    let dx = 0.1;
    let dy = 0.1;
    let dz = 0.1;

    let op = PseudospectralDerivative::new(nx, ny, nz, dx, dy, dz).unwrap();
    let k = TWO_PI / (nx as f64 * dx);

    let mut field = Array3::zeros([nx, ny, nz]);
    for i in 0..nx {
        let val = (k * i as f64 * dx).sin();
        for j in 0..ny {
            for l in 0..nz {
                field[[i, j, l]] = val;
            }
        }
    }

    let deriv = op.derivative_x(field.view()).unwrap();

    for i in 0..nx {
        let expected = k * (k * i as f64 * dx).cos();
        assert_abs_diff_eq!(deriv[[i, 0, 0]], expected, epsilon = 1e-10);
    }
}

#[test]
fn test_derivative_y_sine_wave() {
    let nx = 4;
    let ny = 64;
    let nz = 4;
    let dx = 0.1;
    let dy = 0.1;
    let dz = 0.1;

    let op = PseudospectralDerivative::new(nx, ny, nz, dx, dy, dz).unwrap();
    let k = TWO_PI / (ny as f64 * dy);

    let mut field = Array3::zeros([nx, ny, nz]);
    for j in 0..ny {
        let val = (k * j as f64 * dy).sin();
        for i in 0..nx {
            for l in 0..nz {
                field[[i, j, l]] = val;
            }
        }
    }

    let deriv = op.derivative_y(field.view()).unwrap();

    for j in 0..ny {
        let expected = k * (k * j as f64 * dy).cos();
        assert_abs_diff_eq!(deriv[[0, j, 0]], expected, epsilon = 1e-10);
    }
}

#[test]
fn test_derivative_z_sine_wave() {
    let nx = 4;
    let ny = 4;
    let nz = 64;
    let dx = 0.1;
    let dy = 0.1;
    let dz = 0.1;

    let op = PseudospectralDerivative::new(nx, ny, nz, dx, dy, dz).unwrap();
    let k = TWO_PI / (nz as f64 * dz);

    let mut field = Array3::zeros([nx, ny, nz]);
    for l in 0..nz {
        let val = (k * l as f64 * dz).sin();
        for i in 0..nx {
            for j in 0..ny {
                field[[i, j, l]] = val;
            }
        }
    }

    let deriv = op.derivative_z(field.view()).unwrap();

    for l in 0..nz {
        let expected = k * (k * l as f64 * dz).cos();
        assert_abs_diff_eq!(deriv[[0, 0, l]], expected, epsilon = 1e-10);
    }
}

#[test]
fn spectral_derivative_into_reuses_workspace_and_matches_allocating() {
    let nx = 16;
    let ny = 8;
    let nz = 4;
    let op = PseudospectralDerivative::new(nx, ny, nz, 0.1, 0.2, 0.3).unwrap();
    let mut field = Array3::zeros([nx, ny, nz]);

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                field[[i, j, k]] = (TWO_PI * i as f64 / nx as f64).sin()
                    + 0.25 * (TWO_PI * j as f64 / ny as f64).cos()
                    + 0.125 * (TWO_PI * k as f64 / nz as f64).sin();
            }
        }
    }

    let expected_x = op.derivative_x(field.view()).unwrap();
    let mut line_x = Array1::<Complex64>::zeros([nx]);
    let mut out_x = Array3::<f64>::zeros([nx, ny, nz]);
    let line_x_ptr = line_x.as_slice().unwrap().as_ptr();
    let out_x_ptr = out_x.as_slice().unwrap().as_ptr();
    op.derivative_x_into(field.view(), &mut line_x, &mut out_x)
        .unwrap();
    assert_eq!(line_x.as_slice().unwrap().as_ptr(), line_x_ptr);
    assert_eq!(out_x.as_slice().unwrap().as_ptr(), out_x_ptr);
    assert_arrays_close(&out_x, &expected_x, 1e-12);

    let expected_y = op.derivative_y(field.view()).unwrap();
    let mut line_y = Array1::<Complex64>::zeros([ny]);
    let mut out_y = Array3::<f64>::zeros([nx, ny, nz]);
    let line_y_ptr = line_y.as_slice().unwrap().as_ptr();
    let out_y_ptr = out_y.as_slice().unwrap().as_ptr();
    op.derivative_y_into(field.view(), &mut line_y, &mut out_y)
        .unwrap();
    assert_eq!(line_y.as_slice().unwrap().as_ptr(), line_y_ptr);
    assert_eq!(out_y.as_slice().unwrap().as_ptr(), out_y_ptr);
    assert_arrays_close(&out_y, &expected_y, 1e-12);

    let expected_z = op.derivative_z(field.view()).unwrap();
    let mut line_z = Array1::<Complex64>::zeros([nz]);
    let mut out_z = Array3::<f64>::zeros([nx, ny, nz]);
    let line_z_ptr = line_z.as_slice().unwrap().as_ptr();
    let out_z_ptr = out_z.as_slice().unwrap().as_ptr();
    op.derivative_z_into(field.view(), &mut line_z, &mut out_z)
        .unwrap();
    assert_eq!(line_z.as_slice().unwrap().as_ptr(), line_z_ptr);
    assert_eq!(out_z.as_slice().unwrap().as_ptr(), out_z_ptr);
    assert_arrays_close(&out_z, &expected_z, 1e-12);
}

#[test]
fn spectral_derivative_into_rejects_mismatched_workspaces() {
    let op = PseudospectralDerivative::new(4, 4, 4, 0.1, 0.1, 0.1).unwrap();
    let field = Array3::<f64>::zeros([4, 4, 4]);
    let mut line = Array1::<Complex64>::zeros([3]);
    let mut output = Array3::<f64>::zeros([4, 4, 4]);

    let error = op
        .derivative_x_into(field.view(), &mut line, &mut output)
        .unwrap_err();
    assert!(format!("{error}").contains("line workspace length"));

    line = Array1::<Complex64>::zeros([4]);
    output = Array3::<f64>::zeros([4, 4, 3]);
    let error = op
        .derivative_x_into(field.view(), &mut line, &mut output)
        .unwrap_err();
    assert!(format!("{error}").contains("output shape"));
}

#[test]
fn test_derivative_of_constant_is_zero() {
    let nx = 32;
    let ny = 32;
    let nz = 32;

    let op = PseudospectralDerivative::new(nx, ny, nz, 0.1, 0.1, 0.1).unwrap();
    let field = Array3::from_elem([nx, ny, nz], 5.0);

    let deriv_x = op.derivative_x(field.view()).unwrap();
    let deriv_y = op.derivative_y(field.view()).unwrap();
    let deriv_z = op.derivative_z(field.view()).unwrap();

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                assert_abs_diff_eq!(deriv_x[[i, j, k]], 0.0, epsilon = 1e-12);
                assert_abs_diff_eq!(deriv_y[[i, j, k]], 0.0, epsilon = 1e-12);
                assert_abs_diff_eq!(deriv_z[[i, j, k]], 0.0, epsilon = 1e-12);
            }
        }
    }
}

#[test]
fn test_spectral_accuracy_exponential() {
    let nx = 32;
    let ny = 4;
    let nz = 4;
    let dx = 0.05;
    let dy = 0.1;
    let dz = 0.1;

    let op = PseudospectralDerivative::new(nx, ny, nz, dx, dy, dz).unwrap();

    let k1 = TWO_PI / (nx as f64 * dx);
    let k2 = FOUR_PI / (nx as f64 * dx);

    let mut field = Array3::zeros([nx, ny, nz]);
    for i in 0..nx {
        let x = i as f64 * dx;
        let val = (k1 * x).sin() + 0.5 * (k2 * x).cos();
        for j in 0..ny {
            for l in 0..nz {
                field[[i, j, l]] = val;
            }
        }
    }

    let deriv = op.derivative_x(field.view()).unwrap();

    let mut max_error: f64 = 0.0;
    for i in 0..nx {
        let x = i as f64 * dx;
        let expected = k1 * (k1 * x).cos() - 0.5 * k2 * (k2 * x).sin();
        max_error = max_error.max((deriv[[i, 0, 0]] - expected).abs());
    }

    assert!(
        max_error < 1e-11,
        "Max error {} exceeds spectral accuracy threshold",
        max_error
    );
}

#[test]
fn highest_resolvable_modes_differentiate_correctly_on_all_axes() {
    let spacing = [0.1, 0.2, 0.3];
    for shape in [[5, 9, 15], [6, 10, 16]] {
        let [nx, ny, nz] = shape;
        let op = PseudospectralDerivative::new(nx, ny, nz, spacing[0], spacing[1], spacing[2])
            .unwrap();
        let k = core::array::from_fn::<_, 3, _>(|axis| {
            TWO_PI * ((shape[axis] - 1) / 2) as f64 / (shape[axis] as f64 * spacing[axis])
        });
        let phase = |axis: usize, index: usize| k[axis] * index as f64 * spacing[axis];
        let mut field = Array3::zeros(shape);
        for i in 0..nx {
            for j in 0..ny {
                for l in 0..nz {
                    field[[i, j, l]] =
                        phase(0, i).sin() + phase(1, j).sin() + phase(2, l).sin();
                }
            }
        }
        let derivatives = [
            op.derivative_x(field.view()).unwrap(),
            op.derivative_y(field.view()).unwrap(),
            op.derivative_z(field.view()).unwrap(),
        ];
        for i in 0..nx {
            for j in 0..ny {
                for l in 0..nz {
                    let indices = [i, j, l];
                    for axis in 0..3 {
                        let expected = k[axis] * phase(axis, indices[axis]).cos();
                        let actual = derivatives[axis][indices];
                        assert!(
                            (actual - expected).abs() <= 1e-10 * k[axis].abs(),
                            "shape {shape:?}, axis {axis}, index {indices:?}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}
