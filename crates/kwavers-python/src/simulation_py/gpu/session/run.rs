use numpy::PyArray2;
use numpy::PyReadonlyArray3;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use super::GpuPstdSession;

#[pymethods]
impl GpuPstdSession {
    /// Run one scan line with updated medium (sound_speed, density).
    ///
    /// # Errors
    ///
    /// Raises a Python runtime error when the GPU feature is unavailable, the
    /// medium arrays are invalid, or the scan-line solve fails.
    pub fn run_scan_line<'py>(
        &mut self,
        _py: Python<'py>,
        _sound_speed: PyReadonlyArray3<f64>,
        _density: PyReadonlyArray3<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        #[cfg(not(feature = "gpu"))]
        {
            Err(PyRuntimeError::new_err("GPU feature not enabled"))
        }

        #[cfg(feature = "gpu")]
        {
            use std::borrow::Cow;

            let total_t0 = std::time::Instant::now();
            let ss_arr = _sound_speed.as_array();
            let rho_arr = _density.as_array();
            let expected_shape = [self.nx, self.ny, self.nz];
            if ss_arr.shape() != expected_shape {
                return Err(PyRuntimeError::new_err(format!(
                    "sound_speed shape {:?} does not match session grid shape {:?}",
                    ss_arr.shape(),
                    expected_shape
                )));
            }
            if rho_arr.shape() != expected_shape {
                return Err(PyRuntimeError::new_err(format!(
                    "density shape {:?} does not match session grid shape {:?}",
                    rho_arr.shape(),
                    expected_shape
                )));
            }

            let c0_flat: Cow<'_, [f64]> = match ss_arr.as_slice() {
                Some(slice) => Cow::Borrowed(slice),
                None => Cow::Owned(ss_arr.iter().copied().collect()),
            };
            let rho0_flat: Cow<'_, [f64]> = match rho_arr.as_slice() {
                Some(slice) => Cow::Borrowed(slice),
                None => Cow::Owned(rho_arr.iter().copied().collect()),
            };

            if c0_flat.len() != self.c0_flat.len() {
                return Err(PyRuntimeError::new_err(format!(
                    "sound_speed length {} does not match session grid length {}",
                    c0_flat.len(),
                    self.c0_flat.len()
                )));
            }
            if rho0_flat.len() != self.c0_flat.len() {
                return Err(PyRuntimeError::new_err(format!(
                    "density length {} does not match session grid length {}",
                    rho0_flat.len(),
                    self.c0_flat.len()
                )));
            }

            let upload_t0 = std::time::Instant::now();
            self.solver
                .update_medium_variable(c0_flat.as_ref(), rho0_flat.as_ref());
            self.c0_flat
                .iter_mut()
                .zip(c0_flat.as_ref())
                .for_each(|(dst, &src)| *dst = src as f32);
            let medium_upload_ns = upload_t0.elapsed().as_nanos() as u64;

            let result = self.run_scan_line_cached(_py);
            self.last_medium_variable_upload_ns = medium_upload_ns;
            self.last_medium_static_upload_ns = 0;
            self.last_medium_upload_ns = medium_upload_ns;
            self.last_total_ns = total_t0.elapsed().as_nanos() as u64;
            result
        }
    }

    /// Run one scan line using the currently resident medium buffers.
    ///
    /// # Errors
    ///
    /// Raises a Python runtime error when the GPU feature is unavailable or the
    /// resident scan-line solve fails.
    pub fn run_scan_line_cached<'py>(
        &mut self,
        _py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        #[cfg(not(feature = "gpu"))]
        {
            Err(PyRuntimeError::new_err("GPU feature not enabled"))
        }

        #[cfg(feature = "gpu")]
        {
            use crate::array_utils::owned::into_ndarray;
            use kwavers_gpu::pstd_gpu::{PstdOutputRequest, PstdRunInputs};

            let total_t0 = std::time::Instant::now();
            self.last_medium_upload_ns = 0;
            self.last_medium_variable_upload_ns = 0;
            self.last_medium_static_upload_ns = 0;
            let time_steps = self.time_steps;

            let solver_t0 = std::time::Instant::now();
            let result = self
                .solver
                .run(PstdRunInputs {
                    sensor_indices: &self.sensor_indices,
                    source_indices: &[],
                    source_signals: &[],
                    pressure_source_correction: false,
                    vel_x_indices: &self.vel_x_indices,
                    vel_x_signals: &self.vel_x_signals,
                    velocity_drive: None,
                    velocity_source_correction: false,
                    output_request: PstdOutputRequest::sensor_traces(),
                })
                .map_err(|error| {
                    PyRuntimeError::new_err(format!("GPU PSTD execution failed: {error}"))
                })?;
            self.last_solver_run_ns = solver_t0.elapsed().as_nanos() as u64;

            let materialize_t0 = std::time::Instant::now();
            let n_sensors = self.sensor_indices.len();
            let out_flat: Vec<f64> = result.sensor_data.iter().map(|&v| v as f64).collect();
            let out = leto::Array2::from_shape_vec((n_sensors, time_steps), out_flat).map_err(
                |error| {
                    PyRuntimeError::new_err(format!(
                        "GPU PSTD sensor result shape is invalid: {error}"
                    ))
                },
            )?;
            self.last_materialize_ns = materialize_t0.elapsed().as_nanos() as u64;
            if self.last_medium_upload_ns == 0 {
                self.last_total_ns = total_t0.elapsed().as_nanos() as u64;
            }

            Ok(PyArray2::from_owned_array(_py, into_ndarray(out)))
        }
    }
}
