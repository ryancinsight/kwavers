//! Shared transcranial FUS result conversion and centroid helpers.

use crate::array_utils::{leto1_to_pyarray1, leto2_to_pyarray2, leto3_to_pyarray3};
use pyo3::prelude::*;
use pyo3::types::PyDict;

// ── Shared helpers ────────────────────────────────────────────────────────────

/// Serialize a `TranscranialFusPlan` into a Python dict.
pub(super) fn plan_to_pydict<'py>(
    py: Python<'py>,
    plan: kwavers_therapy::therapy::theranostic_guidance::TranscranialFusPlan,
    target_fraction_xyz: Option<(f64, f64, f64)>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("pressure_pa", leto3_to_pyarray3(py, plan.pressure_pa)?)?;
    out.set_item(
        "intensity_w_m2",
        leto3_to_pyarray3(py, plan.intensity_w_m2)?,
    )?;
    out.set_item(
        "mechanical_index",
        leto3_to_pyarray3(py, plan.mechanical_index)?,
    )?;
    out.set_item(
        "cavitation_probability",
        leto3_to_pyarray3(py, plan.cavitation_probability)?,
    )?;
    out.set_item("phases_rad", leto1_to_pyarray1(py, plan.phases_rad)?)?;
    out.set_item("delays_s", leto1_to_pyarray1(py, plan.delays_s)?)?;
    out.set_item(
        "skull_lengths_m",
        leto1_to_pyarray1(py, plan.skull_lengths_m)?,
    )?;
    out.set_item(
        "amplitude_weights",
        leto1_to_pyarray1(py, plan.amplitude_weights)?,
    )?;
    out.set_item(
        "element_positions_m",
        leto2_to_pyarray2(py, plan.element_positions_m)?,
    )?;
    out.set_item(
        "subspot_indices",
        leto2_to_pyarray2(py, plan.subspot_indices)?,
    )?;
    out.set_item("bbb_dose", leto3_to_pyarray3(py, plan.bbb_dose)?)?;
    out.set_item(
        "bbb_permeability",
        leto3_to_pyarray3(py, plan.bbb_permeability)?,
    )?;
    out.set_item(
        "bbb_stable_cavitation",
        leto3_to_pyarray3(py, plan.bbb_stable_cavitation)?,
    )?;
    out.set_item(
        "bbb_inertial_risk",
        leto3_to_pyarray3(py, plan.bbb_inertial_risk)?,
    )?;
    out.set_item(
        "focus_index",
        (
            plan.focus_index[0],
            plan.focus_index[1],
            plan.focus_index[2],
        ),
    )?;
    out.set_item("element_count", plan.element_count)?;
    out.set_item("frequency_hz", plan.frequency_hz)?;
    if let Some((x, y, z)) = target_fraction_xyz {
        out.set_item("target_fraction_xyz", (x, y, z))?;
    }
    Ok(out)
}

/// Compute the centroid of the brain mask as integer voxel indices.
/// Falls back to the array centre if the mask is empty.
pub(super) fn brain_centroid(brain_mask: &leto::Array3<bool>) -> [usize; 3] {
    let [nx, ny, nz] = brain_mask.shape();
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut sz = 0.0_f64;
    let mut n = 0_usize;
    for ([ix, iy, iz], &active) in brain_mask.indexed_iter() {
        if active {
            sx += ix as f64;
            sy += iy as f64;
            sz += iz as f64;
            n += 1;
        }
    }
    if n == 0 {
        return [nx / 2, ny / 2, nz / 2];
    }
    [
        (sx / n as f64).round() as usize,
        (sy / n as f64).round() as usize,
        (sz / n as f64).round() as usize,
    ]
}
