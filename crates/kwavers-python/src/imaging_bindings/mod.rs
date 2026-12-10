mod transcranial_slice_inversion;
mod transcranial_volume_inversion;
#[allow(
    clippy::too_many_arguments,
    reason = "the triplet-pulse bindings preserve Python positional and keyword signatures"
)]
mod triplet_pulse;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3::wrap_pyfunction;

pub(crate) fn kwavers_to_py(err: kwavers_core::error::KwaversError) -> PyErr {
    PyRuntimeError::new_err(format!("kwavers transcranial UST inversion failed: {err}"))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(
        transcranial_slice_inversion::run_transcranial_ust_slice_inversion_from_ritk_ct,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        transcranial_volume_inversion::run_transcranial_ust_volume_inversion_from_ritk_ct,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(crate::ritk_image::load_ct_nifti, m)?)?;
    m.add_function(wrap_pyfunction!(
        crate::ritk_image::load_transcranial_ct,
        m
    )?)?;
    triplet_pulse::register_triplet(m)?;
    Ok(())
}
