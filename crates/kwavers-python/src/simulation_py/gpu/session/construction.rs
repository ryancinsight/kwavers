use numpy::PyReadonlyArray3;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use super::GpuPstdSession;
#[cfg(feature = "gpu")]
use super::{absorption::build_absorption_kernels, pml::build_pml_arrays};
use crate::solver_type_bindings::PyPowerLawDispersion;

#[pymethods]
impl GpuPstdSession {
    /// Create a persistent GPU PSTD session.
    #[new]
    #[pyo3(signature = (
        grid, sound_speed, density,
        dt, time_steps,
        absorption=None, nonlinearity=None,
        pml_size_xyz=None, alpha_power=1.5,
        power_law_dispersion=PyPowerLawDispersion::Causal
    ))]
    ///
    /// # Errors
    ///
    /// Raises a Python runtime error when array shapes, medium parameters, or
    /// GPU session initialization are invalid or unavailable.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        _py: Python<'_>,
        grid: &crate::grid_py::Grid,
        sound_speed: PyReadonlyArray3<f64>,
        density: PyReadonlyArray3<f64>,
        dt: f64,
        time_steps: usize,
        absorption: Option<PyReadonlyArray3<f64>>,
        nonlinearity: Option<PyReadonlyArray3<f64>>,
        pml_size_xyz: Option<(usize, usize, usize)>,
        alpha_power: f64,
        power_law_dispersion: PyPowerLawDispersion,
    ) -> PyResult<Self> {
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (
                _py,
                grid,
                sound_speed,
                density,
                dt,
                time_steps,
                absorption,
                nonlinearity,
                pml_size_xyz,
                alpha_power,
                power_law_dispersion,
            );
            Err(PyRuntimeError::new_err(
                "GpuPstdSession requires the 'gpu' feature.  \
                 Rebuild pykwavers with --features gpu.",
            ))
        }

        #[cfg(feature = "gpu")]
        {
            use kwavers_gpu::pstd_gpu::{
                AbsorptionArrays, GpuPstdSolver, MediumArrays, PmlArrays, SolverParams,
            };

            let kgrid = &grid.inner;
            let nx = kgrid.nx;
            let ny = kgrid.ny;
            let nz = kgrid.nz;
            let total = nx
                .checked_mul(ny)
                .and_then(|xy| xy.checked_mul(nz))
                .ok_or_else(|| {
                    PyRuntimeError::new_err(format!(
                        "GPU PSTD grid shape overflows host addressing: {nx}x{ny}x{nz}"
                    ))
                })?;

            let ss_arr = sound_speed.as_array();
            let rho_arr = density.as_array();
            let c0_flat: Vec<f32> = ss_arr.iter().map(|&v| v as f32).collect();
            let rho0_flat: Vec<f32> = rho_arr.iter().map(|&v| v as f32).collect();
            // The reference speed every acoustic solver shares (#1865), from
            // the f64 samples the CPU solvers see: their maximum, refusing NaN
            // and c ≤ 0 (`f32::max` dropped a NaN).
            let c_ref = kwavers_math::fft::kspace_reference_speed(ss_arr.iter().copied())
                .map_err(|e| PyRuntimeError::new_err(format!("GPU PSTD sound speed: {e}")))?;

            let bon_a_flat: Vec<f32> = if let Some(ref nl) = nonlinearity {
                nl.as_array().iter().map(|&v| (v / 2.0) as f32).collect()
            } else {
                vec![0.0f32; total]
            };

            let has_absorption = absorption.is_some();
            let absorb = build_absorption_kernels(
                kgrid,
                absorption.as_ref().map(|field| field.as_array()),
                &c0_flat,
                alpha_power,
                power_law_dispersion.into(),
            )?;

            let (pml_x_3d, pml_y_3d, pml_z_3d, pml_sgx_3d, pml_sgy_3d, pml_sgz_3d) =
                build_pml_arrays(pml_size_xyz, kgrid, c_ref, dt, nx, ny, nz)?;

            let solver = GpuPstdSolver::with_auto_device(
                kgrid,
                MediumArrays {
                    c0_flat: &c0_flat,
                    rho0_flat: &rho0_flat,
                },
                SolverParams {
                    dt,
                    nt: time_steps,
                    c_ref,
                    nonlinear: nonlinearity.is_some(),
                    absorbing: has_absorption,
                },
                PmlArrays {
                    x: &pml_x_3d,
                    y: &pml_y_3d,
                    z: &pml_z_3d,
                    sgx: &pml_sgx_3d,
                    sgy: &pml_sgy_3d,
                    sgz: &pml_sgz_3d,
                },
                AbsorptionArrays {
                    bon_a_flat: &bon_a_flat,
                    nabla1: &absorb.nabla1,
                    nabla2: &absorb.nabla2,
                    tau: &absorb.tau,
                    eta: &absorb.eta,
                },
            )
            .map_err(|e| PyRuntimeError::new_err(format!("GPU solver init failed: {e}")))?;

            Ok(Self {
                solver,
                nx,
                ny,
                nz,
                time_steps,
                c0_flat,
                dt,
                dx: kgrid.dx,
                sensor_indices: Vec::new(),
                vel_x_indices: Vec::new(),
                vel_x_signals: Vec::new(),
                last_medium_upload_ns: 0,
                last_medium_variable_upload_ns: 0,
                last_medium_static_upload_ns: 0,
                last_solver_run_ns: 0,
                last_materialize_ns: 0,
                last_total_ns: 0,
            })
        }
    }
}
