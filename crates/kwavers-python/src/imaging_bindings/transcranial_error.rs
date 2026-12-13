//! Error mapping shared by the transcranial ultrasound-tomography inversion
//! bindings (slice and volume): a kwavers error surfaces in Python as a
//! `RuntimeError` naming the transcranial UST inversion.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

pub(super) fn kwavers_to_py(err: kwavers_core::error::KwaversError) -> PyErr {
    PyRuntimeError::new_err(format!("kwavers transcranial UST inversion failed: {err}"))
}
