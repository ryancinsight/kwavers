//! Registration of the imaging bindings on the Python extension module.

use super::{transcranial_slice_inversion, transcranial_volume_inversion, triplet_pulse};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3::wrap_pyfunction;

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
