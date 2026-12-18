mod properties;

use numpy::PyReadonlyArray3;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use kwavers_grid::Grid as KwaversGrid;
use kwavers_medium::absorption::power_law::reference_loss_from_decibels_per_centimetre;
use kwavers_medium::heterogeneous::{HeterogeneousFactory, HeterogeneousMedium};
use kwavers_medium::traits::Medium as MediumTrait;
use kwavers_medium::HomogeneousMedium;

use crate::array_utils::owned::into_leto;
use crate::grid_py::Grid;

#[derive(Clone, Debug)]
pub(crate) enum MediumInner {
    Homogeneous(Box<HomogeneousMedium>),
    Heterogeneous(Box<HeterogeneousMedium>),
}

impl MediumInner {
    pub(crate) fn as_medium(&self) -> &dyn MediumTrait {
        match self {
            MediumInner::Homogeneous(h) => h.as_ref(),
            MediumInner::Heterogeneous(h) => h.as_ref(),
        }
    }
}

#[pyclass(from_py_object)]
#[derive(Clone)]
pub struct Medium {
    pub(crate) inner: MediumInner,
}

#[pymethods]
impl Medium {
    /// Create a heterogeneous medium from 3D arrays.
    ///
    /// `absorption` is the k-Wave power-law prefactor in dB/(cm·MHz^y),
    /// converted once to Np/m at 1 MHz for internal storage.
    #[new]
    #[pyo3(signature = (sound_speed, density, absorption=None, alpha_power=None, nonlinearity=None))]
    fn new(
        sound_speed: PyReadonlyArray3<f64>,
        density: PyReadonlyArray3<f64>,
        absorption: Option<PyReadonlyArray3<f64>>,
        alpha_power: Option<&pyo3::Bound<'_, pyo3::PyAny>>,
        nonlinearity: Option<PyReadonlyArray3<f64>>,
    ) -> PyResult<Self> {
        let c_arr = sound_speed.as_array().to_owned();
        let rho_arr = density.as_array().to_owned();

        let shape = c_arr.shape().to_vec();
        if shape.len() != 3 {
            return Err(PyValueError::new_err("sound_speed must be a 3D array"));
        }
        if rho_arr.shape() != shape.as_slice() {
            return Err(PyValueError::new_err(
                "density shape must match sound_speed shape",
            ));
        }
        kwavers_math::fft::kspace_reference_speed(c_arr.iter().copied())
            .map_err(|e| PyValueError::new_err(format!("Invalid sound_speed: {e}")))?;
        // The same finite-positive rule as the solvers' construction check
        // (#1865); `v <= 0.0` let a NaN density through.
        kwavers_math::fft::finite_positive_maximum("density", rho_arr.iter().copied())
            .map_err(|e| PyValueError::new_err(format!("Invalid density: {e}")))?;

        let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
        let mut het = HeterogeneousMedium::new_acoustic_only(nx, ny, nz, true);
        het.sound_speed = into_leto(c_arr);
        het.density = into_leto(rho_arr);

        if let Some(abs) = absorption {
            let abs_arr = abs.as_array().to_owned();
            if abs_arr.shape() != [nx, ny, nz] {
                return Err(PyValueError::new_err(
                    "absorption shape must match sound_speed shape",
                ));
            }
            let mut absorption_np_m = into_leto(abs_arr);
            for value in absorption_np_m.iter_mut() {
                if !value.is_finite() || *value < 0.0 {
                    return Err(PyValueError::new_err(
                        "All absorption values must be finite and non-negative",
                    ));
                }
                let converted = reference_loss_from_decibels_per_centimetre(*value).into_base();
                if !converted.is_finite() {
                    return Err(PyValueError::new_err(
                        "Absorption conversion to Np/m must be finite",
                    ));
                }
                *value = converted;
            }
            het.absorption =
                kwavers_medium::heterogeneous::AbsorptionField::from_base(absorption_np_m);
        }

        if let Some(py_ap) = alpha_power {
            if let Ok(scalar) = py_ap.extract::<f64>() {
                het.alpha_power = kwavers_medium::heterogeneous::AbsorptionField::from_base(
                    leto::Array3::from_elem((nx, ny, nz), scalar),
                );
            } else if let Ok(arr) = py_ap.extract::<PyReadonlyArray3<f64>>() {
                let ap_arr = arr.as_array().to_owned();
                if ap_arr.shape() != [nx, ny, nz] {
                    return Err(PyValueError::new_err(
                        "alpha_power shape must match sound_speed shape",
                    ));
                }
                het.alpha_power =
                    kwavers_medium::heterogeneous::AbsorptionField::from_base(into_leto(ap_arr));
            } else {
                return Err(PyValueError::new_err(
                    "alpha_power must be a float or a 3D ndarray matching sound_speed shape",
                ));
            }
        }

        if let Some(nl) = nonlinearity {
            let nl_arr = nl.as_array().to_owned();
            if nl_arr.shape() != [nx, ny, nz] {
                return Err(PyValueError::new_err(
                    "nonlinearity shape must match sound_speed shape",
                ));
            }
            het.nonlinearity = into_leto(nl_arr);
        }

        Ok(Medium {
            inner: MediumInner::Heterogeneous(Box::new(het)),
        })
    }

    /// Create a homogeneous medium with uniform properties.
    ///
    /// `absorption` is the k-Wave power-law prefactor in dB/(cm·MHz^y).
    /// Zero absorption and nonlinearity are explicit values, not water defaults.
    #[staticmethod]
    #[pyo3(signature = (sound_speed, density, absorption=0.0, nonlinearity=0.0, alpha_power=1.0, grid=None))]
    fn homogeneous(
        sound_speed: f64,
        density: f64,
        absorption: f64,
        nonlinearity: f64,
        alpha_power: f64,
        grid: Option<&Grid>,
    ) -> PyResult<Self> {
        if !sound_speed.is_finite() || sound_speed <= 0.0 {
            return Err(PyValueError::new_err(
                "Sound speed must be finite and positive",
            ));
        }
        if !density.is_finite() || density <= 0.0 {
            return Err(PyValueError::new_err("Density must be finite and positive"));
        }
        if absorption < 0.0 {
            return Err(PyValueError::new_err("Absorption must be non-negative"));
        }

        let default_grid = KwaversGrid::default();
        let grid_ref = grid.map(|g| &g.inner).unwrap_or(&default_grid);

        let mut medium = HomogeneousMedium::new(density, sound_speed, 0.0, 0.0, grid_ref);

        medium
            .set_acoustic_properties(absorption, alpha_power, nonlinearity)
            .map_err(|e| PyValueError::new_err(format!("Invalid acoustic properties: {e}")))?;

        Ok(Medium {
            inner: MediumInner::Homogeneous(Box::new(medium)),
        })
    }

    /// Create a homogeneous elastic medium parameterised by physical wave speeds.
    #[staticmethod]
    #[pyo3(signature = (c_compression, c_shear, density, grid=None))]
    fn elastic(
        c_compression: f64,
        c_shear: f64,
        density: f64,
        grid: Option<&Grid>,
    ) -> PyResult<Self> {
        let default_grid = KwaversGrid::default();
        let grid_ref = grid.map(|g| &g.inner).unwrap_or(&default_grid);

        let medium =
            HomogeneousMedium::elastic_homogeneous(density, c_compression, c_shear, grid_ref)
                .ok_or_else(|| {
                    PyValueError::new_err(
                        "Invalid elastic parameters. Requirements: density > 0, \
                 c_compression > 0, c_shear ≥ 0, 2·c_shear² ≤ c_compression². \
                 (Stability bound: ν ≥ 0; recovers fluid medium when c_shear = 0.)",
                    )
                })?;

        Ok(Medium {
            inner: MediumInner::Homogeneous(Box::new(medium)),
        })
    }

    /// Create a heterogeneous elastic medium from per-voxel wave-speed and density arrays.
    #[staticmethod]
    #[pyo3(signature = (c_compression, c_shear, density, reference_frequency=1.0e6))]
    fn elastic_heterogeneous(
        c_compression: PyReadonlyArray3<f64>,
        c_shear: PyReadonlyArray3<f64>,
        density: PyReadonlyArray3<f64>,
        reference_frequency: f64,
    ) -> PyResult<Self> {
        let cp = into_leto(c_compression.as_array().to_owned());
        let cs = into_leto(c_shear.as_array().to_owned());
        let rho = into_leto(density.as_array().to_owned());

        let medium = HeterogeneousFactory::from_elastic_arrays(
            cp.view(),
            cs.view(),
            rho.view(),
            reference_frequency,
        )
        .map_err(PyValueError::new_err)?;

        Ok(Medium {
            inner: MediumInner::Heterogeneous(Box::new(medium)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heterogeneous_constructor_rejects_converted_overflow() {
        Python::attach(|py| {
            let np = py.import("numpy").unwrap();
            let shape = (4, 4, 4);
            let sound_speed = np.call_method1("full", (shape, 1500.0)).unwrap();
            let density = np.call_method1("full", (shape, 1000.0)).unwrap();
            for index in [(0, 0, 0), (3, 3, 3)] {
                let absorption = np.call_method1("full", (shape, 0.75)).unwrap();
                absorption.set_item(index, f64::MAX).unwrap();
                let error = Medium::new(
                    sound_speed.extract().unwrap(),
                    density.extract().unwrap(),
                    Some(absorption.extract().unwrap()),
                    None,
                    None,
                )
                .err()
                .expect("overflow must be rejected");
                assert!(error.is_instance_of::<PyValueError>(py));
                assert!(error.to_string().contains("Absorption conversion to Np/m"));
            }
        });
    }

    #[test]
    fn heterogeneous_constructor_converts_each_absorption_coefficient_once() {
        Python::attach(|py| {
            let shape = (4, 4, 4);
            let np = py.import("numpy").unwrap();
            let sound_speed = np.call_method1("full", (shape, 1500.0)).unwrap();
            let density = np.call_method1("full", (shape, 1000.0)).unwrap();
            let absorption = np.call_method1("zeros", (shape,)).unwrap();
            for (i, db) in [0.0, 0.75, 1.5, 3.0].into_iter().enumerate() {
                for j in 0..4 {
                    for k in 0..4 {
                        absorption.set_item((i, j, k), db).unwrap();
                    }
                }
            }
            let medium = Medium::new(
                sound_speed.extract().unwrap(),
                density.extract().unwrap(),
                Some(absorption.extract().unwrap()),
                None,
                None,
            )
            .expect("heterogeneous medium");
            assert!(matches!(&medium.inner, MediumInner::Heterogeneous(_)));
            let heterogeneous = medium.inner.as_medium();
            let grid = KwaversGrid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).expect("grid");
            // Independent conversion: 20 log10(amplitude), with 100 cm/m.
            let conversion = 100.0 * 10.0_f64.ln() / 20.0;
            for (i, db) in [0.0, 0.75, 1.5, 3.0].into_iter().enumerate() {
                let (x, y, z) = grid.indices_to_coordinates(i, 0, 0);
                let actual = heterogeneous.alpha_coefficient(x, y, z, &grid).into_base();
                assert!((actual - db * conversion).abs() < 1e-12);
            }
            let homogeneous = Medium::homogeneous(1500.0, 1000.0, 0.75, 0.0, 1.0, None)
                .expect("homogeneous medium");
            let expected = homogeneous
                .inner
                .as_medium()
                .alpha_coefficient(grid.origin[0], grid.origin[1], grid.origin[2], &grid)
                .into_base();
            let actual = heterogeneous
                .alpha_coefficient(
                    grid.origin[0] + grid.dx,
                    grid.origin[1],
                    grid.origin[2],
                    &grid,
                )
                .into_base();
            assert!((actual - expected).abs() < 1e-12);
        });
    }

    #[test]
    fn homogeneous_explicit_zero_overrides_water_defaults() {
        let grid = KwaversGrid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).unwrap();
        let (x, y, z) = grid.indices_to_coordinates(0, 0, 0);
        for (alpha, exponent, nonlinearity) in [
            (0.0, 1.0, 0.0),
            (0.0, 1.5, 0.0),
            (0.75, 1.5, 0.0),
            (0.0, 1.5, 5.0),
        ] {
            let medium =
                Medium::homogeneous(1500.0, 1000.0, alpha, nonlinearity, exponent, None).unwrap();
            let reference = medium
                .inner
                .as_medium()
                .alpha_coefficient(x, y, z, &grid)
                .into_base();
            let MediumInner::Homogeneous(h) = medium.inner else {
                panic!("expected homogeneous medium");
            };
            assert_eq!(h.nonlinearity_coefficient(), nonlinearity);
            assert!((reference - alpha * 100.0 * 10.0_f64.ln() / 20.0).abs() < 1e-12);
        }
    }
}
