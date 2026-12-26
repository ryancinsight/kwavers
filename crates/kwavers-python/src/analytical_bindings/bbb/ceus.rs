//! Contrast-enhanced ultrasound analytical bindings.

use kwavers_physics::analytical::bbb as bbb_mod;
use numpy::{PyArray1, PyReadonlyArray1, ToPyArray};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Convert a monodisperse microbubble gas volume fraction to number density.
///
///     n_v = volume_fraction / (4/3 · π · bubble_radius_m³)  [m⁻³]
///
/// Returns 0.0 when `bubble_radius_m` is non-positive or non-finite.
///
/// Args:
///     volume_fraction: Gas volume fraction [dimensionless, e.g. 1e-3 for 1 µL/mL].
///     bubble_radius_m: Monodisperse bubble radius [m].
///
/// Returns:
///     Microbubble number density [m⁻³].
#[pyfunction]
#[pyo3(signature = (volume_fraction, bubble_radius_m))]
pub fn volume_fraction_to_number_density(volume_fraction: f64, bubble_radius_m: f64) -> f64 {
    bbb_mod::volume_fraction_to_number_density(volume_fraction, bubble_radius_m)
}

/// CEUS backscatter signal directly from microbubble number density.
///
///     I_bs = σ_bs · n_v · exp(−2 · 2·σ_bs · n_v · thickness)
///
/// Avoids the hidden ~62 µm bubble-radius assumption of the deprecated
/// `ceus_backscatter_signal`.
///
/// Args:
///     number_density_m3: Microbubble number density [m⁻³].
///     sigma_bs_m2: Backscatter cross-section per bubble `m²`.
///     thickness_m: Tissue layer thickness `m`.
///
/// Returns:
///     Backscatter signal [arbitrary units proportional to σ_bs].
#[pyfunction]
#[pyo3(signature = (number_density_m3, sigma_bs_m2, thickness_m))]
pub fn ceus_backscatter_signal_from_number_density(
    py: Python<'_>,
    number_density_m3: PyReadonlyArray1<f64>,
    sigma_bs_m2: f64,
    thickness_m: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let n_s = number_density_m3
        .as_slice()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let result =
        bbb_mod::ceus_backscatter_signal_from_number_density(n_s, sigma_bs_m2, thickness_m);
    Ok(result.to_pyarray(py).unbind())
}

/// CEUS backscatter signal vs microbubble concentration (single-scatter + attenuation).
///
///     N_V   = c_mb × 10⁹  [m⁻³]
///     I_bs  = σ_bs · N_V · exp(−2 · 2·σ_bs · N_V · thickness)
///
/// Args:
///     c_mb_ul_ml: MB gas concentration [µL gas / mL tissue].
///     sigma_bs_m2: Backscatter cross-section per bubble `m²`.
///     thickness_m: Tissue layer thickness `m`.
///
/// Returns:
///     Backscatter signal [arbitrary units proportional to σ_bs].
///
/// Reference:
///     de Jong et al. (1991) Ultrasound Med. Biol. 17(2), 157–169.
#[pyfunction]
#[pyo3(signature = (c_mb_ul_ml, sigma_bs_m2, thickness_m))]
pub fn ceus_backscatter_signal(
    py: Python<'_>,
    c_mb_ul_ml: PyReadonlyArray1<f64>,
    sigma_bs_m2: f64,
    thickness_m: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let c_s = c_mb_ul_ml
        .as_slice()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    #[allow(deprecated)]
    let result = bbb_mod::ceus_backscatter_signal(c_s, sigma_bs_m2, thickness_m);
    Ok(result.to_pyarray(py).unbind())
}

/// CEUS backscatter signal plus peak-normalised dB display payload.
#[pyfunction]
#[pyo3(signature = (c_mb_ul_ml, sigma_bs_m2, thickness_m, db_floor=-80.0))]
pub fn ceus_backscatter_display<'py>(
    py: Python<'py>,
    c_mb_ul_ml: PyReadonlyArray1<f64>,
    sigma_bs_m2: f64,
    thickness_m: f64,
    db_floor: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let c_s = c_mb_ul_ml
        .as_slice()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let display = bbb_mod::ceus_backscatter_display(c_s, sigma_bs_m2, thickness_m, db_floor)
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("signal", display.signal.to_pyarray(py))?;
    out.set_item("signal_db", display.signal_db.to_pyarray(py))?;
    out.set_item("peak_concentration_ul_ml", display.peak_concentration_ul_ml)?;
    out.set_item("peak_signal", display.peak_signal)?;
    Ok(out)
}
