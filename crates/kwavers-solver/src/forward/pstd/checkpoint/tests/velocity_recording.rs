//! Velocity-field survival across checkpoint boundary.
//!
//! ## Theorem
//! Velocity data recorded during `run_from_checkpoint` is numerically identical
//! to velocity data recorded over the full run without checkpointing.
//!
//! ## Proof sketch
//! `SensorRecorder::with_spec` allocates ux/uy buffers when the spec requests
//! them. `run_from_checkpoint_loaded` calls `step_forward` on the restored
//! solver, which invokes `sensor_recorder.record_velocity_step` on each step.
//! The restored state is bit-exact (proven in `test_checkpoint_bit_exact_continuation`),
//! so the velocity trajectory is identical and the recorded buffers match.

use crate::forward::pstd::config::{CompatibilityMode, PSTDConfig};
use crate::forward::pstd::PSTDSolver;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};
use kwavers_receiver::recorder::simple::SensorRecorder;
use kwavers_source::GridSource;
use leto::Array3;

fn build_with_velocity(nx: usize, ny: usize, nz: usize, nt: usize, dt: f64) -> PSTDSolver {
    let config = PSTDConfig {
        compatibility_mode: CompatibilityMode::Reference,
        dt,
        nt,
        ..Default::default()
    };
    let grid = Grid::new(nx, ny, nz, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    let source = GridSource::new_empty();
    let mut solver = PSTDSolver::new(config, grid.clone(), &medium, source).unwrap();

    let mut mask = Array3::<bool>::from_elem([nx, ny, nz], false);
    mask[[nx / 2, ny / 2, nz / 2]] = true;

    let spec = SensorRecordSpec::from_fields(&[
        SensorRecordField::Pressure,
        SensorRecordField::VelocityX,
        SensorRecordField::VelocityY,
        SensorRecordField::VelocityZ,
        SensorRecordField::VelocityNonStaggeredX,
        SensorRecordField::IntensityX,
        SensorRecordField::IntensityAvgX,
        SensorRecordField::PressureRms,
        SensorRecordField::VelocityRmsX,
    ]);
    solver.sensor_recorder =
        SensorRecorder::with_spec(Some(&mask), (nx, ny, nz), nt + 1, spec).unwrap();
    solver
}

/// # Panics
/// - Panics if `reference ux must be recorded`.
/// - Panics if `reference uy must be recorded`.
/// - Panics if `resumed ux must be recorded — velocity must survive checkpoint resume`.
/// - Panics if `resumed uy must be recorded — velocity must survive checkpoint resume`.
///
#[test]
fn test_checkpoint_velocity_recording_survives_resume() {
    const NX: usize = 16;
    const NY: usize = 16;
    const NZ: usize = 16;
    const NT: usize = 20;
    const DT: f64 = 1e-8;
    const SPLIT: usize = 10;

    // Reference run: no checkpoint.
    let mut solver_ref = build_with_velocity(NX, NY, NZ, NT, DT);
    solver_ref.fields.p[[NX / 4, NY / 4, NZ / 4]] = 1.0e5;
    solver_ref.rhox[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
    solver_ref.rhoy[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
    solver_ref.rhoz[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
    solver_ref.run_orchestrated(NT).unwrap();
    let ref_ux = solver_ref
        .sensor_recorder
        .extract_ux_data()
        .expect("reference ux must be recorded");
    let ref_uy = solver_ref
        .sensor_recorder
        .extract_uy_data()
        .expect("reference uy must be recorded");

    assert!(
        ref_ux.iter().any(|&v| v != 0.0),
        "reference ux must contain non-zero values"
    );

    // Checkpoint run.
    let tmp_dir = std::env::temp_dir();
    let ckpt_path = tmp_dir.join("kwavers_test_velocity_checkpoint.bin");
    let _ = std::fs::remove_file(&ckpt_path);

    let mut solver_ckpt = build_with_velocity(NX, NY, NZ, NT, DT);
    solver_ckpt.fields.p[[NX / 4, NY / 4, NZ / 4]] = 1.0e5;
    solver_ckpt.rhox[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
    solver_ckpt.rhoy[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
    solver_ckpt.rhoz[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
    solver_ckpt.run_to_checkpoint(SPLIT, &ckpt_path).unwrap();

    let mut solver_resume = build_with_velocity(NX, NY, NZ, NT, DT);
    let remaining = NT - SPLIT;
    solver_resume
        .run_from_checkpoint(&ckpt_path, remaining)
        .unwrap();

    let resumed_ux = solver_resume
        .sensor_recorder
        .extract_ux_data()
        .expect("resumed ux must be recorded — velocity must survive checkpoint resume");
    let resumed_uy = solver_resume
        .sensor_recorder
        .extract_uy_data()
        .expect("resumed uy must be recorded — velocity must survive checkpoint resume");

    // GridDimension invariant.
    assert_eq!(
        ref_ux.shape(),
        resumed_ux.shape(),
        "ux shape mismatch after checkpoint resume"
    );

    // Compare the complete prefix as well as continuation, including the
    // hidden collocated history used for intensity and all accumulators.
    for (r, c) in ref_ux.iter().zip(resumed_ux.iter()) {
        assert_eq!(r.to_bits(), c.to_bits());
    }
    for (r, c) in ref_uy.iter().zip(resumed_uy.iter()) {
        assert_eq!(r.to_bits(), c.to_bits());
    }
    assert!((0..SPLIT).any(|i| ref_ux[[0, i]] != 0.0));
    let mut reference = Vec::new();
    let mut resumed = Vec::new();
    solver_ref
        .sensor_recorder
        .write_history(&mut reference)
        .unwrap();
    solver_resume
        .sensor_recorder
        .write_history(&mut resumed)
        .unwrap();
    assert_eq!(reference, resumed);
    let r = solver_ref.sensor_recorder.extract_ix_data().unwrap();
    let c = solver_resume.sensor_recorder.extract_ix_data().unwrap();
    for (r, c) in r.iter().zip(c.iter()) {
        assert_eq!(r.to_bits(), c.to_bits());
    }
    let _ = std::fs::remove_file(&ckpt_path);
}
