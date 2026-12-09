//! Thermal-index and CEM43 safety bindings.

use aequitas::systems::si::{
    quantities::{Frequency, Intensity, Length, Power},
    units::{Centimeter, Megahertz},
};
use kwavers_core::constants::medical::{Milliwatt, MilliwattPerSquareCentimeter};
use kwavers_physics::analytical::safety;
use numpy::{PyArray1, PyReadonlyArray1, ToPyArray};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// At-surface soft-tissue thermal index for a transmit pattern.
///
/// The same calculation gives below-surface TIS for scanning mode.
///
/// Args:
///     wstp_mw: Bounded-square output power from the 1 cm × 1 cm region
///         at the transducer surface, in mW.
///     f_mhz: Acoustic working frequency in MHz.
#[pyfunction]
#[pyo3(signature = (wstp_mw, f_mhz))]
pub fn thermal_index_soft_tissue(wstp_mw: f64, f_mhz: f64) -> PyResult<f64> {
    safety::thermal_index_soft_tissue(
        Power::from_unit::<Milliwatt>(wstp_mw),
        Frequency::from_unit::<Megahertz>(f_mhz),
    )
    .map_err(|err| PyValueError::new_err(err.to_string()))
}

/// Below-surface bone thermal index for one scanning transmit pattern.
///
/// Args:
///     bounded_square_power_mw: Bounded-square output power at the
///         transducer surface in mW.
///     f_mhz: Acoustic working frequency in MHz.
#[pyfunction]
pub fn thermal_index_bone_scanning(bounded_square_power_mw: f64, f_mhz: f64) -> PyResult<f64> {
    safety::thermal_index_bone_scanning(
        Power::from_unit::<Milliwatt>(bounded_square_power_mw),
        Frequency::from_unit::<Megahertz>(f_mhz),
    )
    .map_err(|err| PyValueError::new_err(err.to_string()))
}

/// Below-surface bone thermal index for one non-scanning transmit pattern.
///
/// Args:
///     samples: Tuples of (depth_cm, derated_power_mw, derated_ispta_mw_cm2).
///         Supply spatial-peak temporal-average intensity and output power
///         with 0.3 dB/(cm·MHz) derating already applied.
///     equivalent_aperture_diameter_cm: Equivalent aperture diameter in cm.
///         The search starts at 1.5 times this diameter.
///
/// Returns:
///     (index, depth_cm), using the eligible sample with the largest product
///     of derated power and intensity.
#[pyfunction]
pub fn thermal_index_bone_non_scanning(
    samples: Vec<(f64, f64, f64)>,
    equivalent_aperture_diameter_cm: f64,
) -> PyResult<(f64, f64)> {
    let samples: Vec<_> = samples
        .into_iter()
        .map(
            |(depth_cm, derated_power_mw, derated_ispta_mw_cm2)| safety::BoneThermalDepthSample {
                depth: Length::from_unit::<Centimeter>(depth_cm),
                derated_power: Power::from_unit::<Milliwatt>(derated_power_mw),
                derated_ispta: Intensity::from_unit::<MilliwattPerSquareCentimeter>(
                    derated_ispta_mw_cm2,
                ),
            },
        )
        .collect();
    let result = safety::thermal_index_bone_non_scanning(
        &samples,
        Length::from_unit::<Centimeter>(equivalent_aperture_diameter_cm),
    )
    .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok((result.index, result.depth.in_unit::<Centimeter>()))
}

/// Displayed bone thermal index from the individual transmit patterns.
///
/// Args:
///     scanning_tib: Below-surface TIB value for each scanning pattern.
///     non_scanning_tis_tib: (at_surface_tis, below_surface_tib) for each
///         non-scanning pattern. Compute the values with that pattern's
///         working frequency and derated field as applicable.
#[pyfunction]
pub fn thermal_index_bone_combined(
    scanning_tib: Vec<f64>,
    non_scanning_tis_tib: Vec<(f64, f64)>,
) -> PyResult<f64> {
    safety::thermal_index_bone_combined(&scanning_tib, &non_scanning_tis_tib)
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

/// Compute the Thermal Index for cranial bone (TIC).
///
/// IEC 62359:2010+A1:2017 Eqs. (17) and (24): TIC = W_0 / (40·D_eq).
///
/// Args:
///     w0_mw: Total acoustic power at the transducer face [mW].
///     aperture_diameter_cm: Equivalent diameter in cm. Compute it from the
///         output beam area for non-scanning modes or the scanned aperture
///         area for scanning modes.
///
/// Returns:
///     TIC value.
#[pyfunction]
#[pyo3(signature = (w0_mw, aperture_diameter_cm))]
pub fn thermal_index_cranial(w0_mw: f64, aperture_diameter_cm: f64) -> PyResult<f64> {
    safety::thermal_index_cranial(
        Power::from_unit::<Milliwatt>(w0_mw),
        Length::from_unit::<Centimeter>(aperture_diameter_cm),
    )
    .map_err(|err| PyValueError::new_err(err.to_string()))
}

/// Compute the cumulative CEM43 thermal dose over a temperature time series.
///
/// Args:
///     t_celsius: Temperature time series [°C].
///     dt_s: Time-step `s`.
///
/// Returns:
///     Cumulative CEM43 array [min].
#[pyfunction]
#[pyo3(signature = (t_celsius, dt_s))]
pub fn cem43_cumulative(
    py: Python<'_>,
    t_celsius: PyReadonlyArray1<f64>,
    dt_s: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let t_s = t_celsius
        .as_slice()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let temperatures = t_s.to_vec();
    let result = py
        .detach(move || crate::response::thermal::cem43_cumulative(&temperatures, dt_s))
        .map_err(PyValueError::new_err)?;
    Ok(result.to_pyarray(py).unbind())
}

/// Chapter 7 closed-loop focal-temperature and CEM43 dose fixture.
#[pyfunction]
#[pyo3(signature = (n_steps=60, dt_s=0.5, body_temperature_c=37.0, target_temperature_c=60.0, seed=42))]
pub fn closed_loop_cem43_fixture<'py>(
    py: Python<'py>,
    n_steps: usize,
    dt_s: f64,
    body_temperature_c: f64,
    target_temperature_c: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let fixture = safety::closed_loop_cem43_fixture(
        n_steps,
        dt_s,
        body_temperature_c,
        target_temperature_c,
        seed,
    )
    .map_err(|source| PyValueError::new_err(source.to_string()))?;

    let out = PyDict::new(py);
    out.set_item("time_s", fixture.time_s.to_pyarray(py))?;
    out.set_item(
        "fixed_temperature_c",
        fixture.fixed_temperature_c.to_pyarray(py),
    )?;
    out.set_item(
        "feedback_temperature_c",
        fixture.feedback_temperature_c.to_pyarray(py),
    )?;
    out.set_item(
        "underdrive_temperature_c",
        fixture.underdrive_temperature_c.to_pyarray(py),
    )?;
    out.set_item("fixed_cem43_min", fixture.fixed_cem43_min.to_pyarray(py))?;
    out.set_item(
        "feedback_cem43_min",
        fixture.feedback_cem43_min.to_pyarray(py),
    )?;
    out.set_item(
        "underdrive_cem43_min",
        fixture.underdrive_cem43_min.to_pyarray(py),
    )?;
    Ok(out)
}
