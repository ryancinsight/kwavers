use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid as KwaversGrid;
use kwavers_receiver::recorder::simple::SensorRecorder;
use kwavers_simulation::dispatch::pstd::power_law_absorption_mode;
use kwavers_simulation::PmlConfig;
use kwavers_solver::forward::pstd::config::{
    BoundaryConfig, CompatibilityMode, PSTDConfig, PowerLawDispersion,
};
use kwavers_solver::forward::pstd::implementation::core::orchestrator::PSTDSolver;
use kwavers_solver::geometry::SolverGeometry;
use kwavers_solver::interface::solver::Solver as SolverTrait;
use kwavers_source::{GridSource, Source as KwaversSource};

use crate::medium_py::MediumInner;
use crate::sensor_py::Sensor;
use crate::simulation_result_py::{extract_full_grid_stats, SimulationRunResult};
use crate::transducer_array_py::TransducerArray2D;

use super::super::Simulation;

impl Simulation {
    /// Build and configure a PSTD solver without running it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_pstd_solver(
        grid: &KwaversGrid,
        medium: &MediumInner,
        time_steps: usize,
        dt: f64,
        compatibility_mode: CompatibilityMode,
        enable_nonlinear: bool,
        alpha_coeff_db: f64,
        alpha_power: f64,
        power_law_dispersion: PowerLawDispersion,
        grid_source: GridSource,
        sources: Vec<Box<dyn KwaversSource>>,
        sensor: Option<&Sensor>,
        transducer_sensor: Option<&TransducerArray2D>,
        pml_size: Option<usize>,
        pml_size_xyz: Option<(usize, usize, usize)>,
        pml_inside: bool,
        pml_alpha_xyz: Option<(f64, f64, f64)>,
        axisymmetric: bool,
        record_modes: &[String],
    ) -> KwaversResult<(PSTDSolver, KwaversGrid, leto::Array3<bool>)> {
        use kwavers_core::error::ValidationError;

        let sensor_mask = Self::create_sensor_mask(grid, sensor, transducer_sensor)?;
        let transducer_ordered_indices = transducer_sensor
            .map(|trans| Self::create_transducer_ordered_indices(grid, &trans.inner));

        let shape = [grid.nx, grid.ny, grid.nz];
        let (cpml, padded, offset) = PmlConfig {
            size: pml_size,
            size_xyz: pml_size_xyz,
            inside: pml_inside,
            alpha_xyz: pml_alpha_xyz,
        }
        .pstd_layout(shape, axisymmetric)?;

        let (sim_grid, grid_source, sensor_mask, effective_pml_inside) = if padded != shape {
            if transducer_sensor.is_some() {
                return Err(KwaversError::Validation(ValidationError::FieldValidation {
                    field: "pml_inside".to_string(),
                    value: "false".to_string(),
                    constraint: "pml_inside=false is not supported with transducer sensors"
                        .to_string(),
                }));
            }
            let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
            let [pnx, pny, pnz] = padded;
            let [p, py, pz_embed] = offset;
            let padded_grid = KwaversGrid::new(pnx, pny, pnz, grid.dx, grid.dy, grid.dz)?;

            let embed = |arr: leto::Array3<f64>| -> leto::Array3<f64> {
                let mut out = leto::Array3::<f64>::zeros([pnx, pny, pnz]);
                for i in 0..nx {
                    for j in 0..ny {
                        for k in 0..nz {
                            out[[i + p, j + py, k + pz_embed]] = arr[[i, j, k]];
                        }
                    }
                }
                out
            };

            let mut padded_mask = leto::Array3::<bool>::from_elem((pnx, pny, pnz), false);
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        padded_mask[[i + p, j + py, k + pz_embed]] = sensor_mask[[i, j, k]];
                    }
                }
            }

            let padded_source = GridSource {
                p0: grid_source.p0.map(&embed),
                u0: grid_source
                    .u0
                    .map(|(ux, uy, uz)| (embed(ux), embed(uy), embed(uz))),
                dp0dt: grid_source
                    .dp0dt
                    .map(|rate| kwavers_source::InitialPressureRate {
                        dp0dt: embed(rate.dp0dt),
                        rho0: rate.rho0,
                        c0: rate.c0,
                        stagger_half_step: rate.stagger_half_step,
                    }),
                p_mask: grid_source.p_mask.map(&embed),
                p_signal: grid_source.p_signal,
                p_mode: grid_source.p_mode,
                u_mask: grid_source.u_mask.map(embed),
                u_signal: grid_source.u_signal,
                u_mode: grid_source.u_mode,
                u_active_components: grid_source.u_active_components,
                u_tone: grid_source
                    .u_tone
                    .as_ref()
                    .map(|tone| tone.translated([pnx, pny, pnz], [p, py, pz_embed]))
                    .transpose()?,
            };

            (padded_grid, padded_source, padded_mask, true)
        } else {
            (grid.clone(), grid_source, sensor_mask, pml_inside)
        };

        let boundary = cpml.map_or(BoundaryConfig::None, BoundaryConfig::CPML);

        let absorption_mode =
            power_law_absorption_mode(medium.as_medium(), grid, alpha_coeff_db, alpha_power);

        let geometry = if axisymmetric {
            SolverGeometry::CylindricalAS
        } else {
            SolverGeometry::Cartesian3D
        };

        let config = PSTDConfig {
            dt,
            nt: time_steps,
            compatibility_mode,
            sensor_mask: Some(sensor_mask.clone()),
            boundary,
            pml_inside: effective_pml_inside,
            absorption_mode,
            power_law_dispersion,
            nonlinearity: enable_nonlinear,
            geometry,
            ..Default::default()
        };

        let mut solver =
            PSTDSolver::new(config, sim_grid.clone(), medium.as_medium(), grid_source)?;

        let spec = Self::record_modes_to_spec(record_modes);
        let shape = (sim_grid.nx, sim_grid.ny, sim_grid.nz);
        if let Some(ordered) = transducer_ordered_indices {
            solver.sensor_recorder = SensorRecorder::from_ordered_indices(ordered, time_steps)?;
        } else {
            solver.sensor_recorder =
                SensorRecorder::with_spec(Some(&sensor_mask), shape, time_steps, spec)?;
        }
        if let Some(s) = sensor {
            solver
                .sensor_recorder
                .set_record_start_index(s.record_start_index.max(1).min(time_steps));
        }

        for source in sources {
            SolverTrait::add_source(&mut solver, source)?;
        }

        if let Some(s) = sensor {
            let active_sensor_count = solver.sensor_recorder.sensor_indices().len();
            if let Some(directivities) = s.build_directivities(active_sensor_count)? {
                solver.set_sensor_directivity(&directivities)?;
            }
        }

        Ok((solver, sim_grid, sensor_mask))
    }

    /// Run PSTD for `checkpoint_steps` steps and save state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_pstd_to_checkpoint(
        grid: &KwaversGrid,
        medium: &MediumInner,
        total_steps: usize,
        checkpoint_steps: usize,
        dt: f64,
        compatibility_mode: CompatibilityMode,
        enable_nonlinear: bool,
        alpha_coeff_db: f64,
        alpha_power: f64,
        power_law_dispersion: PowerLawDispersion,
        grid_source: GridSource,
        sources: Vec<Box<dyn KwaversSource>>,
        sensor: Option<&Sensor>,
        transducer_sensor: Option<&TransducerArray2D>,
        pml_size: Option<usize>,
        pml_size_xyz: Option<(usize, usize, usize)>,
        pml_inside: bool,
        pml_alpha_xyz: Option<(f64, f64, f64)>,
        checkpoint_path: &std::path::Path,
        record_modes: &[String],
    ) -> KwaversResult<()> {
        let (mut solver, _sim_grid, _sensor_mask) = Self::prepare_pstd_solver(
            grid,
            medium,
            total_steps,
            dt,
            compatibility_mode,
            enable_nonlinear,
            alpha_coeff_db,
            alpha_power,
            power_law_dispersion,
            grid_source,
            sources,
            sensor,
            transducer_sensor,
            pml_size,
            pml_size_xyz,
            pml_inside,
            pml_alpha_xyz,
            false,
            record_modes,
        )?;
        solver.run_to_checkpoint(checkpoint_steps, checkpoint_path)
    }

    /// Resume a checkpointed PSTD simulation from a preloaded checkpoint.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_pstd_from_checkpoint_loaded(
        grid: &KwaversGrid,
        medium: &MediumInner,
        total_steps: usize,
        dt: f64,
        compatibility_mode: CompatibilityMode,
        enable_nonlinear: bool,
        alpha_coeff_db: f64,
        alpha_power: f64,
        power_law_dispersion: PowerLawDispersion,
        grid_source: GridSource,
        sources: Vec<Box<dyn KwaversSource>>,
        sensor: Option<&Sensor>,
        transducer_sensor: Option<&TransducerArray2D>,
        pml_size: Option<usize>,
        pml_size_xyz: Option<(usize, usize, usize)>,
        pml_inside: bool,
        pml_alpha_xyz: Option<(f64, f64, f64)>,
        checkpoint: kwavers_solver::forward::pstd::checkpoint::PSTDCheckpoint,
        remaining_steps: usize,
        checkpoint_path: &std::path::Path,
        record_modes: &[String],
    ) -> KwaversResult<SimulationRunResult> {
        let (mut solver, _sim_grid, _sensor_mask) = Self::prepare_pstd_solver(
            grid,
            medium,
            total_steps,
            dt,
            compatibility_mode,
            enable_nonlinear,
            alpha_coeff_db,
            alpha_power,
            power_law_dispersion,
            grid_source,
            sources,
            sensor,
            transducer_sensor,
            pml_size,
            pml_size_xyz,
            pml_inside,
            pml_alpha_xyz,
            false,
            record_modes,
        )?;

        // The solver validates against its actual (possibly padded) grid
        // before assigning any fields or consuming the checkpoint.
        let restored =
            solver.run_from_checkpoint_loaded(checkpoint, checkpoint_path, remaining_steps)?;
        let record_start_index = solver.sensor_recorder.record_start_skip().saturating_add(1);

        let stats = solver.sensor_recorder.extract_all_stats();
        let full_data = match restored {
            Some(data) => data,
            // No sensor was requested: the record has no rows, as the PSTD
            // dispatch returns it.
            None if solver.sensor_recorder.sensor_indices().is_empty() => {
                leto::Array2::zeros([0, total_steps])
            }
            None => {
                return Err(KwaversError::Io(std::io::Error::other(
                    "No sensor data recorded",
                )))
            }
        };

        let sensor_data =
            Self::trim_initial_recorder_sample(full_data, total_steps, record_start_index);

        let ux_data = solver
            .sensor_recorder
            .recorded_ux_view()
            .map(|d| Self::trim_initial_recorder_view(d, total_steps, record_start_index));
        let uy_data = solver
            .sensor_recorder
            .recorded_uy_view()
            .map(|d| Self::trim_initial_recorder_view(d, total_steps, record_start_index));
        let uz_data = solver
            .sensor_recorder
            .recorded_uz_view()
            .map(|d| Self::trim_initial_recorder_view(d, total_steps, record_start_index));
        let ix_data = solver
            .sensor_recorder
            .recorded_ix_view()
            .map(|d| Self::trim_initial_recorder_view(d, total_steps, record_start_index));
        let iy_data = solver
            .sensor_recorder
            .recorded_iy_view()
            .map(|d| Self::trim_initial_recorder_view(d, total_steps, record_start_index));
        let iz_data = solver
            .sensor_recorder
            .recorded_iz_view()
            .map(|d| Self::trim_initial_recorder_view(d, total_steps, record_start_index));
        let i_avg_x = solver.sensor_recorder.extract_i_avg_x();
        let i_avg_y = solver.sensor_recorder.extract_i_avg_y();
        let i_avg_z = solver.sensor_recorder.extract_i_avg_z();
        let velocity_stats = solver.sensor_recorder.extract_partial_velocity_stats();
        let full_grid_stats = extract_full_grid_stats(&solver.sensor_recorder);

        Ok(SimulationRunResult {
            sensor_data,
            stats,
            ux_data,
            uy_data,
            uz_data,
            ix_data,
            iy_data,
            iz_data,
            i_avg_x,
            i_avg_y,
            i_avg_z,
            velocity_stats,
            full_grid_stats,
            thermal_temperature: None,
            thermal_dose: None,
        })
    }
}
