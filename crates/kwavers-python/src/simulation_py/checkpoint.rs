use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use kwavers_core::error::KwaversError;

use crate::simulation_result_py::SimulationResult;
use crate::solver_type_bindings::SolverType;

use super::{run::kwavers_error_to_py, Simulation};

#[pymethods]
impl Simulation {
    /// Run PSTD for `checkpoint_steps` steps and save state to `checkpoint_path`.
    ///
    /// Only supports `SolverType.PSTD`.
    #[pyo3(signature = (time_steps, checkpoint_steps, checkpoint_path, dt=None))]
    pub(super) fn run_to_checkpoint(
        &self,
        py: Python<'_>,
        time_steps: usize,
        checkpoint_steps: usize,
        checkpoint_path: String,
        dt: Option<f64>,
    ) -> PyResult<()> {
        if !matches!(self.solver_type, SolverType::PSTD) {
            return Err(PyValueError::new_err(
                "run_to_checkpoint only supports SolverType.PSTD",
            ));
        }
        let c_max =
            kwavers_medium::reference_sound_speed(self.medium.inner.as_medium(), &self.grid.inner)
                .map_err(kwavers_error_to_py)?;
        let dx_min = self
            .grid
            .inner
            .dx
            .min(self.grid.inner.dy)
            .min(self.grid.inner.dz);
        let dt_actual = dt.unwrap_or_else(|| 0.3 * dx_min / (c_max * 3.0_f64.sqrt()));

        let (grid_source, dynamic_sources) = self.build_sources(time_steps, dt_actual, c_max)?;

        let grid_clone = self.grid.inner.clone();
        let medium_clone = self.medium.inner.clone();
        let sensor_opt = self.sensor.clone();
        let transducer_sensor_opt = self.transducer_sensor.clone();
        let pml_size = self.pml_size;
        let pml_size_xyz = self.pml_size_xyz;
        let pml_inside = self.pml_inside;
        let pml_alpha_xyz = self.pml_alpha_xyz;
        let compatibility_mode = self.compatibility_mode;
        let enable_nonlinear = self.enable_nonlinear;
        let alpha_coeff = self.alpha_coeff;
        let alpha_power = self.alpha_power;
        let power_law_dispersion = self.power_law_dispersion;
        let path = std::path::PathBuf::from(checkpoint_path);
        let sensor_record_modes: Vec<String> = sensor_opt
            .as_ref()
            .map(|s| s.record_modes.clone())
            .unwrap_or_default();

        py.detach(move || {
            Simulation::run_pstd_to_checkpoint(
                &grid_clone,
                &medium_clone,
                time_steps,
                checkpoint_steps,
                dt_actual,
                compatibility_mode,
                enable_nonlinear,
                alpha_coeff,
                alpha_power,
                power_law_dispersion,
                grid_source,
                dynamic_sources,
                sensor_opt.as_ref(),
                transducer_sensor_opt.as_ref(),
                pml_size,
                pml_size_xyz,
                pml_inside,
                pml_alpha_xyz,
                &path,
                &sensor_record_modes,
            )
        })
        .map_err(kwavers_error_to_py)
    }

    /// Resume a PSTD simulation from a checkpoint and return sensor data.
    ///
    /// Only supports `SolverType.PSTD`.
    #[pyo3(signature = (time_steps, checkpoint_path, dt=None))]
    pub(super) fn run_from_checkpoint(
        &self,
        py: Python<'_>,
        time_steps: usize,
        checkpoint_path: String,
        dt: Option<f64>,
    ) -> PyResult<SimulationResult> {
        if !matches!(self.solver_type, SolverType::PSTD) {
            return Err(PyValueError::new_err(
                "run_from_checkpoint only supports SolverType.PSTD",
            ));
        }
        let c_max =
            kwavers_medium::reference_sound_speed(self.medium.inner.as_medium(), &self.grid.inner)
                .map_err(kwavers_error_to_py)?;
        let dx_min = self
            .grid
            .inner
            .dx
            .min(self.grid.inner.dy)
            .min(self.grid.inner.dz);
        let dt_actual = dt.unwrap_or_else(|| 0.3 * dx_min / (c_max * 3.0_f64.sqrt()));

        let (grid_source, dynamic_sources) = self.build_sources(time_steps, dt_actual, c_max)?;

        let grid_clone = self.grid.inner.clone();
        let medium_clone = self.medium.inner.clone();
        let sensor_opt = self.sensor.clone();
        let transducer_sensor_opt = self.transducer_sensor.clone();
        let pml_size = self.pml_size;
        let pml_size_xyz = self.pml_size_xyz;
        let pml_inside = self.pml_inside;
        let pml_alpha_xyz = self.pml_alpha_xyz;
        let compatibility_mode = self.compatibility_mode;
        let enable_nonlinear = self.enable_nonlinear;
        let alpha_coeff = self.alpha_coeff;
        let alpha_power = self.alpha_power;
        let power_law_dispersion = self.power_law_dispersion;
        let path = std::path::PathBuf::from(checkpoint_path);
        let sensor_record_modes: Vec<String> = sensor_opt
            .as_ref()
            .map(|s| s.record_modes.clone())
            .unwrap_or_default();
        let mut checkpoint = kwavers_solver::forward::pstd::checkpoint::PSTDCheckpoint::load(&path)
            .map_err(kwavers_error_to_py)?;
        // Check before allocating the solver. Both checkpoint paths prepare a
        // Cartesian solver, including when the public grid has a singleton axis.
        let shape = (grid_clone.nx, grid_clone.ny, grid_clone.nz);
        let (_, [nx, ny, nz], _) = kwavers_simulation::PmlConfig {
            size: pml_size,
            size_xyz: pml_size_xyz,
            inside: pml_inside,
            alpha_xyz: pml_alpha_xyz,
        }
        .pstd_layout([shape.0, shape.1, shape.2], false)
        .map_err(kwavers_error_to_py)?;
        checkpoint
            .validate_restore_contract(nx, ny, nz, time_steps, dt_actual)
            .map_err(kwavers_error_to_py)?;
        let remaining_steps = time_steps
            .checked_sub(checkpoint.time_step_index)
            .ok_or_else(|| {
                kwavers_error_to_py(KwaversError::InvalidInput(format!(
                    "checkpoint time_step_index {} exceeds solver total_steps {}",
                    checkpoint.time_step_index, time_steps
                )))
            })?;

        // Pre-#2317 Python files reserved an extra IVP slot. Only migrate
        // pressure-only records after validating the original capacity. Never
        // reinterpret a stats-bearing checkpoint or change the native contract.
        if checkpoint.sensor_expected_steps > time_steps
            && checkpoint.recorder_accumulators.is_none()
            && sensor_record_modes.iter().all(|mode| mode == "p")
        {
            if remaining_steps == 0
                && checkpoint.sensor_next_step == checkpoint.sensor_expected_steps
            {
                checkpoint.sensor_data = checkpoint
                    .sensor_data
                    .map(|data| Self::trim_initial_recorder_sample(data, time_steps, 1));
                checkpoint.sensor_next_step = time_steps;
            }
            checkpoint.sensor_expected_steps = time_steps;
        }

        let run_result = py
            .detach(move || {
                Simulation::run_pstd_from_checkpoint_loaded(
                    &grid_clone,
                    &medium_clone,
                    time_steps,
                    dt_actual,
                    compatibility_mode,
                    enable_nonlinear,
                    alpha_coeff,
                    alpha_power,
                    power_law_dispersion,
                    grid_source,
                    dynamic_sources,
                    sensor_opt.as_ref(),
                    transducer_sensor_opt.as_ref(),
                    pml_size,
                    pml_size_xyz,
                    pml_inside,
                    pml_alpha_xyz,
                    checkpoint,
                    remaining_steps,
                    &path,
                    &sensor_record_modes,
                )
            })
            .map_err(kwavers_error_to_py)?;

        Simulation::simulation_run_result_to_py(py, run_result, shape, time_steps, dt_actual)
    }
}
