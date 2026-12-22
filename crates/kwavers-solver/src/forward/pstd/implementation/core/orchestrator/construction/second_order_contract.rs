//! Explicit capability contract for the specialized pressure-only recurrence.

use crate::forward::pstd::config::{BoundaryConfig, KSpaceMethod, PSTDConfig};
use crate::geometry::SolverGeometry;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_medium::Medium;
use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
use kwavers_source::GridSource;

pub(super) fn validate(config: &PSTDConfig, medium: &dyn Medium) -> KwaversResult<()> {
    if config.kspace_method != KSpaceMethod::KSpaceSecondOrder {
        return Ok(());
    }
    let unsupported = if !medium.is_homogeneous() {
        Some("heterogeneous media")
    } else if !matches!(config.absorption_mode, AbsorptionMode::Lossless) {
        Some("absorption")
    } else if config.nonlinearity {
        Some("nonlinear acoustics")
    } else if !matches!(config.boundary, BoundaryConfig::None) {
        Some("absorbing boundaries")
    } else if config.geometry != SolverGeometry::Cartesian3D {
        Some("non-Cartesian geometry")
    } else if config.anti_aliasing.enabled {
        Some("anti-aliasing filters")
    } else {
        None
    };
    reject(unsupported)
}

pub(super) fn validate_source(config: &PSTDConfig, source: &GridSource) -> KwaversResult<()> {
    if config.kspace_method != KSpaceMethod::KSpaceSecondOrder {
        return Ok(());
    }
    let unsupported = if source.u0.is_some() {
        Some("initial particle velocity")
    } else if source.u_tone.is_some() {
        Some("grid velocity tones")
    } else if source.p_mask.is_some()
        || source.p_signal.is_some()
        || source.u_mask.is_some()
        || source.u_signal.is_some()
    {
        Some("time-varying sources")
    } else {
        None
    };
    reject(unsupported)
}

fn reject(unsupported: Option<&str>) -> KwaversResult<()> {
    if let Some(feature) = unsupported {
        return Err(KwaversError::FeatureNotAvailable(format!(
            "KSpaceSecondOrder does not support {feature}; select KSpaceFirstOrder"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interface::Solver;
    use crate::pstd::PSTDSolver;
    use kwavers_grid::Grid;
    use kwavers_medium::{heterogeneous::HeterogeneousMedium, HomogeneousMedium};
    use kwavers_receiver::recorder::{
        fields::{SensorRecordField, SensorRecordSpec},
        simple::SensorRecorder,
    };
    use kwavers_signal::NullSignal;
    use kwavers_source::PointSource;
    use leto::{Array2, Array3};
    use std::sync::Arc;

    fn periodic() -> PSTDConfig {
        PSTDConfig {
            kspace_method: KSpaceMethod::KSpaceSecondOrder,
            boundary: BoundaryConfig::None,
            dt: 1e-7,
            nt: 8,
            smooth_sources: false,
            ..Default::default()
        }
    }

    #[test]
    fn public_constructor_rejects_unsupported_physics() {
        let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
        let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
        for (config, expected) in [
            (
                PSTDConfig {
                    boundary: BoundaryConfig::default(),
                    ..periodic()
                },
                "absorbing boundaries",
            ),
            (
                PSTDConfig {
                    absorption_mode: AbsorptionMode::PowerLaw {
                        alpha_coeff: Some(0.75),
                        alpha_power: 1.5,
                    },
                    ..periodic()
                },
                "absorption",
            ),
            (
                PSTDConfig {
                    nonlinearity: true,
                    ..periodic()
                },
                "nonlinear acoustics",
            ),
        ] {
            assert!(matches!(
                PSTDSolver::new(config, grid.clone(), &medium, GridSource::default()),
                Err(KwaversError::FeatureNotAvailable(message)) if message.contains(expected)
            ));
        }
        let heterogeneous = HeterogeneousMedium::new_acoustic_only(8, 8, 8, true);
        assert!(matches!(
            PSTDSolver::new(periodic(), grid.clone(), &heterogeneous, GridSource::default()),
            Err(KwaversError::FeatureNotAvailable(message)) if message.contains("heterogeneous media")
        ));
        let zeros = || Array3::zeros([8, 8, 8]);
        for (source, expected) in [
            (
                GridSource {
                    u0: Some((zeros(), zeros(), zeros())),
                    ..Default::default()
                },
                "initial particle velocity",
            ),
            (
                GridSource {
                    p_mask: Some(Array3::from_elem([8, 8, 8], 1.0)),
                    p_signal: Some(Array2::zeros([1, 8])),
                    ..Default::default()
                },
                "time-varying sources",
            ),
        ] {
            assert!(matches!(
                PSTDSolver::new(periodic(), grid.clone(), &medium, source),
                Err(KwaversError::FeatureNotAvailable(message)) if message.contains(expected)
            ));
        }
    }

    #[test]
    fn rejected_live_changes_do_not_advance_pressure_state() {
        let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
        let medium = HomogeneousMedium::new(1000.0, 1500.0, 0.0, 0.0, &grid);
        let mut p0 = Array3::zeros([8, 8, 8]);
        p0[[4, 4, 4]] = 1.0;
        let source = GridSource {
            p0: Some(p0),
            ..Default::default()
        };
        let mut solver = PSTDSolver::new(periodic(), grid, &medium, source).unwrap();
        assert!(matches!(
            Solver::add_source(
                &mut solver,
                Box::new(PointSource::new((0.004, 0.004, 0.004), Arc::new(NullSignal)))
            ),
            Err(KwaversError::FeatureNotAvailable(message)) if message.contains("time-varying sources")
        ));
        solver.step_forward().unwrap();
        let pressure = solver.pressure_field().clone();
        let step = solver.time_step_index;
        solver.config.dt *= 2.0;
        assert!(matches!(
            solver.step_forward(),
            Err(KwaversError::InvalidInput(message)) if message.contains("fixed time step")
        ));
        assert_eq!(solver.time_step_index, step);
        assert_eq!(solver.pressure_field(), &pressure);
        solver.config.dt /= 2.0;
        let mask = Array3::from_elem([8, 8, 8], true);
        solver.sensor_recorder = SensorRecorder::with_spec(
            Some(&mask),
            (8, 8, 8),
            8,
            SensorRecordSpec::from_fields(&[SensorRecordField::VelocityX]),
        )
        .unwrap();
        assert!(matches!(
            solver.step_forward(),
            Err(KwaversError::FeatureNotAvailable(message)) if message.contains("pressure recording only")
        ));
        assert_eq!(solver.time_step_index, step);
        assert_eq!(solver.pressure_field(), &pressure);
    }
}
