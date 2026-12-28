//! Checkpoint correctness tests for [`PSTDSolver`].
//!
//! Split into leaf modules by test concern:
//! - `mod velocity_recording`: velocity-field survival across checkpoint boundary.

mod velocity_recording;

use super::data::PSTDCheckpoint;
use crate::forward::pstd::config::{CompatibilityMode, PSTDConfig};
use crate::forward::pstd::PSTDSolver;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_core::error::KwaversError;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_receiver::recorder::simple::SensorRecorder;
use kwavers_source::GridSource;
use leto::Array3;

pub(super) fn build_solver_with_sensor(
    nx: usize,
    ny: usize,
    nz: usize,
    nt: usize,
    dt: f64,
) -> PSTDSolver {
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
    solver.sensor_recorder = SensorRecorder::new(Some(&mask), (nx, ny, nz), nt + 1).unwrap();
    solver
}

/// Theorem: for a PSTD simulation split at step k, the sensor time series
/// produced by running k steps → checkpoint → restore → (nt−k) steps is
/// bit-exact (f64 equality) to running nt steps without checkpointing.
///
/// Proof: the restored state (p, ux, uy, uz, rhox, rhoy, rhoz) is a lossless
/// binary copy. All spectral operators (kappa, shift operators) are derived
/// deterministically from the fixed grid and config. Thus the numerical
/// trajectory after restoration is identical.
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_checkpoint_bit_exact_continuation() {
    const NX: usize = 16;
    const NY: usize = 16;
    const NZ: usize = 16;
    const NT: usize = 20;
    const DT: f64 = 1e-8;
    const SPLIT: usize = 10;

    let mut solver_ref = build_solver_with_sensor(NX, NY, NZ, NT, DT);
    solver_ref.fields.p[[NX / 4, NY / 4, NZ / 4]] = 1.0e5;
    solver_ref.rhox[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
    solver_ref.rhoy[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
    solver_ref.rhoz[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));

    let ref_data = solver_ref.run_orchestrated(NT).unwrap().unwrap();

    let tmp_dir = std::env::temp_dir();
    let ckpt_path = tmp_dir.join("kwavers_test_checkpoint.bin");
    let _ = std::fs::remove_file(&ckpt_path);

    let mut solver_ckpt = build_solver_with_sensor(NX, NY, NZ, NT, DT);
    solver_ckpt.fields.p[[NX / 4, NY / 4, NZ / 4]] = 1.0e5;
    solver_ckpt.rhox[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
    solver_ckpt.rhoy[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
    solver_ckpt.rhoz[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));

    solver_ckpt.run_to_checkpoint(SPLIT, &ckpt_path).unwrap();
    assert!(ckpt_path.exists(), "Checkpoint file must be written");

    let mut solver_resume = build_solver_with_sensor(NX, NY, NZ, NT, DT);
    let remaining = NT - SPLIT;
    let resumed_data = solver_resume
        .run_from_checkpoint(&ckpt_path, remaining)
        .unwrap()
        .unwrap();

    assert!(
        !ckpt_path.exists(),
        "Checkpoint file must be deleted after successful restore"
    );

    assert_eq!(
        ref_data.shape(),
        resumed_data.shape(),
        "Sensor data shape mismatch"
    );
    for col in 0..ref_data.shape()[1] {
        for row in 0..ref_data.shape()[0] {
            let r = ref_data[[row, col]];
            let c = resumed_data[[row, col]];
            assert_eq!(
                r.to_bits(),
                c.to_bits(),
                "Bit mismatch at sensor {row} step {col}: ref={r:.6e} resumed={c:.6e}"
            );
        }
    }
}

/// Verify PSTDCheckpoint serialisation round-trip (field data preserved exactly).
/// # Panics
/// - Panics if an internal invariant assumed to hold at this call site is violated.
///
#[test]
fn test_checkpoint_roundtrip_serialisation() {
    let tmp_dir = std::env::temp_dir();
    let ckpt_path = tmp_dir.join("kwavers_test_ckpt_rt.bin");
    let _ = std::fs::remove_file(&ckpt_path);

    let nx = 4;
    let ny = 4;
    let nz = 4;
    let n = nx * ny * nz;

    let make_arr = |offset: f64| -> Array3<f64> {
        Array3::from_shape_fn((nx, ny, nz), |[i, j, k]| {
            (i * ny * nz + j * nz + k) as f64 + offset
        })
    };

    let sensor_data = leto::Array2::from_shape_fn((3, 5), |[i, j]| (i * 5 + j) as f64);

    let ckpt = PSTDCheckpoint {
        nx,
        ny,
        nz,
        time_step_index: 7,
        total_steps: 20,
        dt: 1e-8,
        p: make_arr(0.0),
        ux: make_arr(1000.0),
        uy: make_arr(2000.0),
        uz: make_arr(3000.0),
        rhox: make_arr(4000.0),
        rhoy: make_arr(5000.0),
        rhoz: make_arr(6000.0),
        sensor_data: Some(sensor_data.clone()),
        previous: Some(make_arr(7000.0)),
        sensor_next_step: 5,
        sensor_expected_steps: 21,
        sensor_record_start_skip: 3,
        recorder_accumulators: None,
        recorder_time_series: None,
        time_series_section_present: true,
    };

    ckpt.save(&ckpt_path).unwrap();
    let loaded = PSTDCheckpoint::load(&ckpt_path).unwrap();

    assert_eq!(loaded.nx, nx);
    assert_eq!(loaded.ny, ny);
    assert_eq!(loaded.nz, nz);
    assert_eq!(loaded.time_step_index, 7);
    assert_eq!(loaded.total_steps, 20);
    assert!((loaded.dt - 1e-8).abs() < 1e-30);
    assert_eq!(loaded.sensor_next_step, 5);
    assert_eq!(loaded.sensor_expected_steps, 21);
    assert_eq!(loaded.sensor_record_start_skip, 3);

    for idx in 0..n {
        let i = idx / (ny * nz);
        let j = (idx / nz) % ny;
        let k = idx % nz;
        assert_eq!(loaded.p[[i, j, k]].to_bits(), ckpt.p[[i, j, k]].to_bits());
        assert_eq!(
            loaded.rhoz[[i, j, k]].to_bits(),
            ckpt.rhoz[[i, j, k]].to_bits()
        );
        assert_eq!(
            loaded.previous.as_ref().expect("previous pressure")[[i, j, k]].to_bits(),
            ckpt.previous.as_ref().expect("stored previous")[[i, j, k]].to_bits()
        );
    }

    let loaded_sd = loaded.sensor_data.unwrap();
    for i in 0..3 {
        for j in 0..5 {
            assert_eq!(loaded_sd[[i, j]].to_bits(), sensor_data[[i, j]].to_bits());
        }
    }

    let _ = std::fs::remove_file(&ckpt_path);
}

/// Validate that checkpoint restore rejects mismatched solver metadata.
/// # Panics
/// - Panics if `matching checkpoint metadata must validate`.
/// - Panics with `"expected InvalidInput for total_steps mismatch, got {total_steps_err:?}"`.
/// - Panics with `"expected InvalidInput for dt mismatch, got {dt_err:?}"`.
///
#[test]
fn test_checkpoint_validate_restore_contract_rejects_mismatch() {
    let ckpt = PSTDCheckpoint {
        nx: 2,
        ny: 2,
        nz: 2,
        time_step_index: 1,
        total_steps: 4,
        dt: 1.0e-8,
        p: Array3::zeros((2, 2, 2)),
        ux: Array3::zeros((2, 2, 2)),
        uy: Array3::zeros((2, 2, 2)),
        uz: Array3::zeros((2, 2, 2)),
        rhox: Array3::zeros((2, 2, 2)),
        rhoy: Array3::zeros((2, 2, 2)),
        rhoz: Array3::zeros((2, 2, 2)),
        sensor_data: None,
        previous: None,
        sensor_next_step: 0,
        sensor_expected_steps: 0,
        sensor_record_start_skip: 0,
        recorder_accumulators: None,
        recorder_time_series: None,
        time_series_section_present: true,
    };

    ckpt.validate_restore_contract(2, 2, 2, 4, 1.0e-8)
        .expect("matching checkpoint metadata must validate");

    let total_steps_err = ckpt
        .validate_restore_contract(2, 2, 2, 5, 1.0e-8)
        .unwrap_err();
    // Must be InvalidInput whose message references "total_steps".
    let KwaversError::InvalidInput(ref ts_msg) = total_steps_err else {
        panic!("expected InvalidInput for total_steps mismatch, got {total_steps_err:?}");
    };
    assert!(
        ts_msg.contains("total_steps"),
        "expected total_steps in validation message, got {ts_msg}"
    );

    let dt_err = ckpt
        .validate_restore_contract(2, 2, 2, 4, 2.0e-8)
        .unwrap_err();
    // Must be InvalidInput whose message references "dt".
    let KwaversError::InvalidInput(ref dt_msg) = dt_err else {
        panic!("expected InvalidInput for dt mismatch, got {dt_err:?}");
    };
    assert!(
        dt_msg.contains("dt"),
        "expected dt in validation message, got {dt_msg}"
    );
}

#[test]
fn test_checkpoint_loads_legacy_file_without_record_start_skip() {
    let tmp = std::env::temp_dir();
    let ckpt_path = tmp.join(format!("kwavers_legacy_skip_{}.kwcp", std::process::id()));

    let ckpt = PSTDCheckpoint {
        nx: 2,
        ny: 2,
        nz: 2,
        time_step_index: 1,
        total_steps: 4,
        dt: 1.0e-8,
        p: Array3::zeros((2, 2, 2)),
        ux: Array3::zeros((2, 2, 2)),
        uy: Array3::zeros((2, 2, 2)),
        uz: Array3::zeros((2, 2, 2)),
        rhox: Array3::zeros((2, 2, 2)),
        rhoy: Array3::zeros((2, 2, 2)),
        rhoz: Array3::zeros((2, 2, 2)),
        sensor_data: None,
        previous: None,
        sensor_next_step: 0,
        sensor_expected_steps: 0,
        sensor_record_start_skip: 5,
        recorder_accumulators: None,
        recorder_time_series: None,
        time_series_section_present: true,
    };

    ckpt.save(&ckpt_path).unwrap();
    // Simulate a pre-wave-4 checkpoint by stripping the trailing skip (8 bytes),
    // accumulators presence flag (1 byte), sensor cursor flag (1 byte), and
    // time-series presence flag (1 byte).
    let bytes = std::fs::read(&ckpt_path).unwrap();
    std::fs::write(&ckpt_path, &bytes[..bytes.len() - 11]).unwrap();

    let loaded = PSTDCheckpoint::load(&ckpt_path).unwrap();
    assert_eq!(loaded.sensor_record_start_skip, 0);
    assert!(loaded.recorder_accumulators.is_none());
    assert!(loaded.recorder_time_series.is_none());
    assert!(!loaded.time_series_section_present);

    let _ = std::fs::remove_file(&ckpt_path);
}

#[test]
fn test_checkpoint_loads_legacy_file_without_accumulators() {
    let tmp = std::env::temp_dir();
    let ckpt_path = tmp.join(format!("kwavers_legacy_acc_{}.kwcp", std::process::id()));

    let ckpt = PSTDCheckpoint {
        nx: 2,
        ny: 2,
        nz: 2,
        time_step_index: 1,
        total_steps: 4,
        dt: 1.0e-8,
        p: Array3::zeros((2, 2, 2)),
        ux: Array3::zeros((2, 2, 2)),
        uy: Array3::zeros((2, 2, 2)),
        uz: Array3::zeros((2, 2, 2)),
        rhox: Array3::zeros((2, 2, 2)),
        rhoy: Array3::zeros((2, 2, 2)),
        rhoz: Array3::zeros((2, 2, 2)),
        sensor_data: None,
        previous: None,
        sensor_next_step: 0,
        sensor_expected_steps: 0,
        sensor_record_start_skip: 5,
        recorder_accumulators: None,
        recorder_time_series: None,
        time_series_section_present: true,
    };

    ckpt.save(&ckpt_path).unwrap();
    // Strip the trailing accumulators flag (1 byte), sensor cursor flag (1 byte),
    // and time-series presence flag (1 byte).
    let bytes = std::fs::read(&ckpt_path).unwrap();
    std::fs::write(&ckpt_path, &bytes[..bytes.len() - 3]).unwrap();

    let loaded = PSTDCheckpoint::load(&ckpt_path).unwrap();
    assert_eq!(loaded.sensor_record_start_skip, 5);
    assert!(loaded.recorder_accumulators.is_none());
    assert!(loaded.recorder_time_series.is_none());
    assert!(!loaded.time_series_section_present);

    let _ = std::fs::remove_file(&ckpt_path);
}

#[test]
fn test_checkpoint_validate_restore_contract_accepts_nt_and_nt_plus_one() {
    let mut ckpt = PSTDCheckpoint {
        nx: 2,
        ny: 2,
        nz: 2,
        time_step_index: 1,
        total_steps: 4,
        dt: 1.0e-8,
        p: Array3::zeros((2, 2, 2)),
        ux: Array3::zeros((2, 2, 2)),
        uy: Array3::zeros((2, 2, 2)),
        uz: Array3::zeros((2, 2, 2)),
        rhox: Array3::zeros((2, 2, 2)),
        rhoy: Array3::zeros((2, 2, 2)),
        rhoz: Array3::zeros((2, 2, 2)),
        sensor_data: Some(leto::Array2::zeros([1, 2])),
        previous: None,
        sensor_next_step: 2,
        sensor_expected_steps: 4,
        sensor_record_start_skip: 0,
        recorder_accumulators: None,
        recorder_time_series: None,
        time_series_section_present: true,
    };

    ckpt.validate_restore_contract(2, 2, 2, 4, 1.0e-8)
        .expect("nt capacity must validate");

    ckpt.sensor_expected_steps = 5;
    ckpt.validate_restore_contract(2, 2, 2, 4, 1.0e-8)
        .expect("nt + 1 capacity must validate");

    ckpt.sensor_expected_steps = 6;
    assert!(
        ckpt.validate_restore_contract(2, 2, 2, 4, 1.0e-8).is_err(),
        "nt + 2 capacity must be rejected"
    );
}

#[test]
fn test_checkpoint_preserves_record_start_index_end_to_end() {
    use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};

    const NX: usize = 16;
    const NY: usize = 16;
    const NZ: usize = 16;
    const NT: usize = 10;
    const DT: f64 = 1e-8;
    const SPLIT: usize = 3;
    const RECORD_START_INDEX: usize = 6; // skip steps 0..=4; accumulate starting at step 5

    let make_solver = || {
        let mut solver = build_solver_with_sensor(NX, NY, NZ, NT, DT);
        let mut mask = Array3::<bool>::from_elem([NX, NY, NZ], false);
        mask[[NX / 2, NY / 2, NZ / 2]] = true;
        let spec = SensorRecordSpec::from_fields(&[
            SensorRecordField::Pressure,
            SensorRecordField::PressureMax,
            SensorRecordField::PressureMin,
            SensorRecordField::PressureRms,
            SensorRecordField::PressureFinal,
            SensorRecordField::VelocityMaxX,
            SensorRecordField::VelocityMinX,
            SensorRecordField::VelocityRmsX,
        ]);
        solver.sensor_recorder =
            SensorRecorder::with_spec(Some(&mask), (NX, NY, NZ), NT + 1, spec).unwrap();
        solver.fields.p[[NX / 4, NY / 4, NZ / 4]] = 1.0e5;
        solver.rhox[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
        solver.rhoy[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
        solver.rhoz[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
        solver
    };

    let mut solver_ref = make_solver();
    solver_ref
        .sensor_recorder
        .set_record_start_index(RECORD_START_INDEX);
    let ref_data = solver_ref.run_orchestrated(NT).unwrap().unwrap();
    let ref_stats = solver_ref.sensor_recorder.extract_all_stats().unwrap();
    let ref_vstats = solver_ref
        .sensor_recorder
        .extract_partial_velocity_stats()
        .unwrap();

    let ckpt_path =
        std::env::temp_dir().join(format!("kwavers_test_ckpt_rsi_{}.kwcp", std::process::id()));
    let _ = std::fs::remove_file(&ckpt_path);

    let mut solver_ckpt = make_solver();
    solver_ckpt
        .sensor_recorder
        .set_record_start_index(RECORD_START_INDEX);
    solver_ckpt.run_to_checkpoint(SPLIT, &ckpt_path).unwrap();

    let mut solver_resume = make_solver();
    // Intentionally leave record_start_index at default (1 -> skip=0) on the
    // fresh solver to prove the checkpoint restores skip=5.
    assert_eq!(solver_resume.sensor_recorder.record_start_skip(), 0);
    let resumed_data = solver_resume
        .run_from_checkpoint(&ckpt_path, NT - SPLIT)
        .unwrap()
        .unwrap();
    assert_eq!(
        solver_resume.sensor_recorder.record_start_skip(),
        RECORD_START_INDEX - 1
    );

    assert_eq!(ref_data.shape(), resumed_data.shape());
    for col in 0..ref_data.shape()[1] {
        assert_eq!(
            ref_data[[0, col]].to_bits(),
            resumed_data[[0, col]].to_bits(),
            "pressure mismatch at step {col}"
        );
    }

    let res_stats = solver_resume.sensor_recorder.extract_all_stats().unwrap();
    assert_eq!(ref_stats.p_max[0].to_bits(), res_stats.p_max[0].to_bits());
    assert_eq!(ref_stats.p_min[0].to_bits(), res_stats.p_min[0].to_bits());
    assert_eq!(ref_stats.p_rms[0].to_bits(), res_stats.p_rms[0].to_bits());
    assert_eq!(
        ref_stats.p_final[0].to_bits(),
        res_stats.p_final[0].to_bits()
    );

    let res_vstats = solver_resume
        .sensor_recorder
        .extract_partial_velocity_stats()
        .unwrap();
    assert_eq!(
        ref_vstats.ux_max.unwrap()[0].to_bits(),
        res_vstats.ux_max.unwrap()[0].to_bits()
    );
    assert_eq!(
        ref_vstats.ux_min.unwrap()[0].to_bits(),
        res_vstats.ux_min.unwrap()[0].to_bits()
    );
    assert_eq!(
        ref_vstats.ux_rms.unwrap()[0].to_bits(),
        res_vstats.ux_rms.unwrap()[0].to_bits()
    );
    assert!(res_vstats.uy_max.is_none());
    assert!(res_vstats.uz_max.is_none());
}

#[test]
fn test_checkpoint_split_past_record_start_skip_matches_uninterrupted_nt_capacity() {
    use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};

    const NX: usize = 16;
    const NY: usize = 16;
    const NZ: usize = 16;
    const NT: usize = 10;
    const DT: f64 = 1e-8;
    const SPLIT: usize = 6;
    const RECORD_START_INDEX: usize = 3; // skip=2, so steps 2..=5 are accumulated BEFORE the split

    let make_solver = || {
        let mut solver = build_solver_with_sensor(NX, NY, NZ, NT, DT);
        let mut mask = Array3::<bool>::from_elem([NX, NY, NZ], false);
        mask[[NX / 2, NY / 2, NZ / 2]] = true;
        let spec = SensorRecordSpec::from_fields(&[
            SensorRecordField::Pressure,
            SensorRecordField::PressureMax,
            SensorRecordField::PressureMin,
            SensorRecordField::PressureRms,
            SensorRecordField::PressureFinal,
            SensorRecordField::VelocityMaxX,
            SensorRecordField::VelocityMinX,
            SensorRecordField::VelocityRmsX,
            SensorRecordField::IntensityAvgX,
        ]);
        // Match `dispatch/pstd.rs` and Python `prepare_pstd_solver` capacity = NT.
        solver.sensor_recorder =
            SensorRecorder::with_spec(Some(&mask), (NX, NY, NZ), NT, spec).unwrap();
        solver.fields.p[[NX / 4, NY / 4, NZ / 4]] = 1.0e5;
        solver.rhox[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
        solver.rhoy[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
        solver.rhoz[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
        solver
    };

    let mut solver_ref = make_solver();
    solver_ref
        .sensor_recorder
        .set_record_start_index(RECORD_START_INDEX);
    let ref_data = solver_ref.run_orchestrated(NT).unwrap().unwrap();
    let ref_stats = solver_ref.sensor_recorder.extract_all_stats().unwrap();
    let ref_vstats = solver_ref
        .sensor_recorder
        .extract_partial_velocity_stats()
        .unwrap();
    let ref_iavg_x = solver_ref.sensor_recorder.extract_i_avg_x().unwrap();

    let ckpt_path = std::env::temp_dir().join(format!(
        "kwavers_test_ckpt_past_skip_{}.kwcp",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&ckpt_path);

    let mut solver_ckpt = make_solver();
    solver_ckpt
        .sensor_recorder
        .set_record_start_index(RECORD_START_INDEX);
    solver_ckpt.run_to_checkpoint(SPLIT, &ckpt_path).unwrap();

    let mut solver_resume = make_solver();
    let resumed_data = solver_resume
        .run_from_checkpoint(&ckpt_path, NT - SPLIT)
        .unwrap()
        .unwrap();

    assert_eq!(ref_data.shape(), resumed_data.shape());
    assert_eq!(ref_data.shape()[1], NT);
    for col in 0..NT {
        assert_eq!(
            ref_data[[0, col]].to_bits(),
            resumed_data[[0, col]].to_bits(),
            "pressure mismatch at step {col}"
        );
    }

    let res_stats = solver_resume.sensor_recorder.extract_all_stats().unwrap();
    assert_eq!(ref_stats.p_max[0].to_bits(), res_stats.p_max[0].to_bits());
    assert_eq!(ref_stats.p_min[0].to_bits(), res_stats.p_min[0].to_bits());
    assert_eq!(ref_stats.p_rms[0].to_bits(), res_stats.p_rms[0].to_bits());
    assert_eq!(
        ref_stats.p_final[0].to_bits(),
        res_stats.p_final[0].to_bits()
    );

    let res_vstats = solver_resume
        .sensor_recorder
        .extract_partial_velocity_stats()
        .unwrap();
    assert_eq!(
        ref_vstats.ux_max.unwrap()[0].to_bits(),
        res_vstats.ux_max.unwrap()[0].to_bits()
    );
    assert_eq!(
        ref_vstats.ux_min.unwrap()[0].to_bits(),
        res_vstats.ux_min.unwrap()[0].to_bits()
    );
    assert_eq!(
        ref_vstats.ux_rms.unwrap()[0].to_bits(),
        res_vstats.ux_rms.unwrap()[0].to_bits()
    );

    let res_iavg_x = solver_resume.sensor_recorder.extract_i_avg_x().unwrap();
    assert_eq!(ref_iavg_x[0].to_bits(), res_iavg_x[0].to_bits());
}

#[test]
fn test_checkpoint_rejects_mismatched_recorder_capacity() {
    const NX: usize = 16;
    const NY: usize = 16;
    const NZ: usize = 16;
    const NT: usize = 6;
    const DT: f64 = 1e-8;

    let mut mask = Array3::<bool>::from_elem([NX, NY, NZ], false);
    mask[[NX / 2, NY / 2, NZ / 2]] = true;

    let mut solver_ckpt = build_solver_with_sensor(NX, NY, NZ, NT, DT);
    solver_ckpt.sensor_recorder = SensorRecorder::new(Some(&mask), (NX, NY, NZ), NT).unwrap();
    let ckpt_path = std::env::temp_dir().join(format!(
        "kwavers_test_ckpt_cap_mismatch_{}.kwcp",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&ckpt_path);
    solver_ckpt.run_to_checkpoint(2, &ckpt_path).unwrap();

    // `build_solver_with_sensor` allocates capacity NT + 1, which must reject an NT checkpoint.
    let mut solver_resume = build_solver_with_sensor(NX, NY, NZ, NT, DT);
    let err = solver_resume
        .run_from_checkpoint(&ckpt_path, NT - 2)
        .unwrap_err();
    let _ = std::fs::remove_file(&ckpt_path);
    assert!(
        err.to_string().contains("sensor_expected_steps"),
        "expected sensor_expected_steps mismatch error, got {err}"
    );
}

#[test]
fn test_checkpoint_rejects_mismatched_accumulator_presence() {
    use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};

    const NX: usize = 16;
    const NY: usize = 16;
    const NZ: usize = 16;
    const NT: usize = 6;
    const DT: f64 = 1e-8;

    let mut mask = Array3::<bool>::from_elem([NX, NY, NZ], false);
    mask[[NX / 2, NY / 2, NZ / 2]] = true;

    let spec_with_stats = SensorRecordSpec::from_fields(&[
        SensorRecordField::Pressure,
        SensorRecordField::PressureMax,
        SensorRecordField::PressureRms,
    ]);
    let spec_pressure_only = SensorRecordSpec::from_fields(&[SensorRecordField::Pressure]);

    let mut solver_ckpt = build_solver_with_sensor(NX, NY, NZ, NT, DT);
    solver_ckpt.sensor_recorder =
        SensorRecorder::with_spec(Some(&mask), (NX, NY, NZ), NT, spec_with_stats).unwrap();
    let ckpt_path = std::env::temp_dir().join(format!(
        "kwavers_test_ckpt_acc_mismatch_{}.kwcp",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&ckpt_path);
    solver_ckpt.run_to_checkpoint(2, &ckpt_path).unwrap();

    let mut solver_resume = build_solver_with_sensor(NX, NY, NZ, NT, DT);
    solver_resume.sensor_recorder =
        SensorRecorder::with_spec(Some(&mask), (NX, NY, NZ), NT, spec_pressure_only).unwrap();
    let err = solver_resume
        .run_from_checkpoint(&ckpt_path, NT - 2)
        .unwrap_err();
    let _ = std::fs::remove_file(&ckpt_path);
    assert!(
        err.to_string().contains("pressure_stats presence"),
        "expected pressure_stats presence mismatch error, got {err}"
    );
}

#[test]
fn test_checkpoint_time_varying_source_split_past_record_start_skip() {
    use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};
    use kwavers_source::GridSource;

    const NX: usize = 16;
    const NY: usize = 16;
    const NZ: usize = 16;
    const NT: usize = 12;
    const DT: f64 = 1e-8;
    const SPLIT: usize = 7; // past skip=3
    const RECORD_START_INDEX: usize = 4; // skip=3

    let make_solver = || {
        let grid = Grid::new(NX, NY, NZ, 1e-3, 1e-3, 1e-3).unwrap();
        let medium = HomogeneousMedium::new(
            DENSITY_WATER_NOMINAL,
            SOUND_SPEED_WATER_SIM,
            0.0,
            0.0,
            &grid,
        );
        let mut mask = Array3::<bool>::from_elem([NX, NY, NZ], false);
        mask[[NX / 2, NY / 2, NZ / 2]] = true;

        let mut p_mask = Array3::<f64>::zeros([NX, NY, NZ]);
        p_mask[[NX / 4, NY / 4, NZ / 4]] = 1.0;
        let signal: Vec<f64> = (0..NT).map(|t| (t as f64 * 0.5).sin() * 1.0e5).collect();
        let p_signal = leto::Array2::from_shape_vec([1, NT], signal).unwrap();
        let grid_source = GridSource {
            p_mask: Some(p_mask),
            p_signal: Some(p_signal),
            ..GridSource::new_empty()
        };

        let config = PSTDConfig {
            nt: NT,
            dt: DT,
            sensor_mask: Some(mask.clone()),
            boundary: crate::forward::pstd::config::BoundaryConfig::None,
            ..PSTDConfig::default()
        };
        let mut solver = PSTDSolver::new(config, grid, &medium, grid_source).unwrap();
        let spec = SensorRecordSpec::from_fields(&[
            SensorRecordField::Pressure,
            SensorRecordField::PressureMax,
            SensorRecordField::PressureMin,
            SensorRecordField::PressureRms,
            SensorRecordField::PressureFinal,
            SensorRecordField::VelocityMaxX,
            SensorRecordField::VelocityMinX,
            SensorRecordField::VelocityRmsX,
            SensorRecordField::IntensityAvgX,
        ]);
        solver.sensor_recorder =
            SensorRecorder::with_spec(Some(&mask), (NX, NY, NZ), NT, spec).unwrap();
        solver
    };

    let mut solver_ref = make_solver();
    solver_ref
        .sensor_recorder
        .set_record_start_index(RECORD_START_INDEX);
    let ref_data = solver_ref.run_orchestrated(NT).unwrap().unwrap();
    let ref_stats = solver_ref.sensor_recorder.extract_all_stats().unwrap();
    let ref_vstats = solver_ref
        .sensor_recorder
        .extract_partial_velocity_stats()
        .unwrap();
    let ref_iavg_x = solver_ref.sensor_recorder.extract_i_avg_x().unwrap();

    let ckpt_path = std::env::temp_dir().join(format!(
        "kwavers_test_ckpt_tv_src_rsi_{}.kwcp",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&ckpt_path);

    let mut solver_ckpt = make_solver();
    solver_ckpt
        .sensor_recorder
        .set_record_start_index(RECORD_START_INDEX);
    solver_ckpt.run_to_checkpoint(SPLIT, &ckpt_path).unwrap();

    let mut solver_resume = make_solver();
    let resumed_data = solver_resume
        .run_from_checkpoint(&ckpt_path, NT - SPLIT)
        .unwrap()
        .unwrap();
    let _ = std::fs::remove_file(&ckpt_path);

    assert_eq!(ref_data.shape(), resumed_data.shape());
    for col in 0..NT {
        assert_eq!(
            ref_data[[0, col]].to_bits(),
            resumed_data[[0, col]].to_bits(),
            "pressure mismatch at step {col}"
        );
    }

    let res_stats = solver_resume.sensor_recorder.extract_all_stats().unwrap();
    assert_eq!(ref_stats.p_max[0].to_bits(), res_stats.p_max[0].to_bits());
    assert_eq!(ref_stats.p_min[0].to_bits(), res_stats.p_min[0].to_bits());
    assert_eq!(ref_stats.p_rms[0].to_bits(), res_stats.p_rms[0].to_bits());
    assert_eq!(
        ref_stats.p_final[0].to_bits(),
        res_stats.p_final[0].to_bits()
    );

    let res_vstats = solver_resume
        .sensor_recorder
        .extract_partial_velocity_stats()
        .unwrap();
    assert_eq!(
        ref_vstats.ux_max.unwrap()[0].to_bits(),
        res_vstats.ux_max.unwrap()[0].to_bits()
    );
    assert_eq!(
        ref_vstats.ux_min.unwrap()[0].to_bits(),
        res_vstats.ux_min.unwrap()[0].to_bits()
    );
    assert_eq!(
        ref_vstats.ux_rms.unwrap()[0].to_bits(),
        res_vstats.ux_rms.unwrap()[0].to_bits()
    );

    let res_iavg_x = solver_resume.sensor_recorder.extract_i_avg_x().unwrap();
    assert_eq!(ref_iavg_x[0].to_bits(), res_iavg_x[0].to_bits());
}

#[test]
fn test_checkpoint_loads_legacy_file_without_cursor_and_time_series() {
    let tmp = std::env::temp_dir();
    let ckpt_path = tmp.join(format!(
        "kwavers_legacy_cursor_ts_{}.kwcp",
        std::process::id()
    ));

    let sensor_data = leto::Array2::from_shape_fn((2, 3), |[i, j]| (i * 3 + j) as f64);
    let ckpt = PSTDCheckpoint {
        nx: 2,
        ny: 2,
        nz: 2,
        time_step_index: 3,
        total_steps: 6,
        dt: 1.0e-8,
        p: Array3::zeros((2, 2, 2)),
        ux: Array3::zeros((2, 2, 2)),
        uy: Array3::zeros((2, 2, 2)),
        uz: Array3::zeros((2, 2, 2)),
        rhox: Array3::zeros((2, 2, 2)),
        rhoy: Array3::zeros((2, 2, 2)),
        rhoz: Array3::zeros((2, 2, 2)),
        sensor_data: Some(sensor_data),
        previous: None,
        sensor_next_step: 3,
        sensor_expected_steps: 6,
        sensor_record_start_skip: 2,
        recorder_accumulators: None,
        recorder_time_series: None,
        time_series_section_present: true,
    };

    ckpt.save(&ckpt_path).unwrap();
    // Strip trailing sensor cursor (1 + 8 + 8 = 17 bytes) and time-series flag (1 byte).
    let bytes = std::fs::read(&ckpt_path).unwrap();
    std::fs::write(&ckpt_path, &bytes[..bytes.len() - 18]).unwrap();

    let loaded = PSTDCheckpoint::load(&ckpt_path).unwrap();
    assert_eq!(loaded.sensor_next_step, 3);
    assert_eq!(loaded.sensor_expected_steps, 6);
    assert_eq!(loaded.sensor_record_start_skip, 2);
    assert!(loaded.recorder_time_series.is_none());
    assert!(!loaded.time_series_section_present);

    let _ = std::fs::remove_file(&ckpt_path);
}

#[test]
fn test_checkpoint_roundtrip_time_series_and_independent_cursor() {
    use kwavers_receiver::recorder::simple::RecorderTimeSeriesCheckpoint;

    let tmp = std::env::temp_dir();
    let ckpt_path = tmp.join(format!("kwavers_rt_ts_cursor_{}.kwcp", std::process::id()));
    let _ = std::fs::remove_file(&ckpt_path);

    let make_ts =
        |offset: f64| leto::Array2::from_shape_fn((2, 4), |[i, j]| (i * 4 + j) as f64 + offset);
    let ts = RecorderTimeSeriesCheckpoint {
        ux_data: Some(make_ts(1.0)),
        uy_data: Some(make_ts(2.0)),
        uz_data: Some(make_ts(3.0)),
        ix_data: Some(make_ts(4.0)),
        iy_data: Some(make_ts(5.0)),
        iz_data: Some(make_ts(6.0)),
    };

    let ckpt = PSTDCheckpoint {
        nx: 2,
        ny: 2,
        nz: 2,
        time_step_index: 4,
        total_steps: 10,
        dt: 1.0e-8,
        p: Array3::zeros((2, 2, 2)),
        ux: Array3::zeros((2, 2, 2)),
        uy: Array3::zeros((2, 2, 2)),
        uz: Array3::zeros((2, 2, 2)),
        rhox: Array3::zeros((2, 2, 2)),
        rhoy: Array3::zeros((2, 2, 2)),
        rhoz: Array3::zeros((2, 2, 2)),
        sensor_data: None,
        previous: None,
        sensor_next_step: 4,
        sensor_expected_steps: 10,
        sensor_record_start_skip: 2,
        recorder_accumulators: None,
        recorder_time_series: Some(ts.clone()),
        time_series_section_present: true,
    };

    ckpt.save(&ckpt_path).unwrap();
    let loaded = PSTDCheckpoint::load(&ckpt_path).unwrap();
    let _ = std::fs::remove_file(&ckpt_path);

    assert!(loaded.sensor_data.is_none());
    assert_eq!(loaded.sensor_next_step, 4);
    assert_eq!(loaded.sensor_expected_steps, 10);
    assert_eq!(loaded.sensor_record_start_skip, 2);
    loaded
        .validate_restore_contract(2, 2, 2, 10, 1.0e-8)
        .expect("stats/ts-only checkpoint with independent cursor must validate");

    let loaded_ts = loaded.recorder_time_series.unwrap();
    for (orig, rest) in [
        (ts.ux_data.unwrap(), loaded_ts.ux_data.unwrap()),
        (ts.uy_data.unwrap(), loaded_ts.uy_data.unwrap()),
        (ts.uz_data.unwrap(), loaded_ts.uz_data.unwrap()),
        (ts.ix_data.unwrap(), loaded_ts.ix_data.unwrap()),
        (ts.iy_data.unwrap(), loaded_ts.iy_data.unwrap()),
        (ts.iz_data.unwrap(), loaded_ts.iz_data.unwrap()),
    ] {
        assert_eq!(orig.shape(), rest.shape());
        for (a, b) in orig.iter().zip(rest.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

#[test]
fn test_checkpoint_validate_restore_contract_rejects_invalid_cursor_and_columns() {
    let mut ckpt = PSTDCheckpoint {
        nx: 2,
        ny: 2,
        nz: 2,
        time_step_index: 2,
        total_steps: 4,
        dt: 1.0e-8,
        p: Array3::zeros((2, 2, 2)),
        ux: Array3::zeros((2, 2, 2)),
        uy: Array3::zeros((2, 2, 2)),
        uz: Array3::zeros((2, 2, 2)),
        rhox: Array3::zeros((2, 2, 2)),
        rhoy: Array3::zeros((2, 2, 2)),
        rhoz: Array3::zeros((2, 2, 2)),
        sensor_data: None,
        previous: None,
        sensor_next_step: 2,
        sensor_expected_steps: 4,
        sensor_record_start_skip: 0,
        recorder_accumulators: None,
        recorder_time_series: None,
        time_series_section_present: true,
    };

    ckpt.validate_restore_contract(2, 2, 2, 4, 1.0e-8)
        .expect("stats-only cursor must validate");

    ckpt.sensor_next_step = 5;
    let err = ckpt
        .validate_restore_contract(2, 2, 2, 4, 1.0e-8)
        .unwrap_err();
    assert!(err.to_string().contains("exceeds sensor_expected_steps"));

    ckpt.sensor_next_step = 3;
    ckpt.sensor_data = Some(leto::Array2::zeros([1, 2]));
    let err = ckpt
        .validate_restore_contract(2, 2, 2, 4, 1.0e-8)
        .unwrap_err();
    assert!(err.to_string().contains("columns but sensor_next_step"));
}

#[test]
fn test_checkpoint_stats_only_preserves_cursor_skip_and_i_avg() {
    use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};

    const NX: usize = 16;
    const NY: usize = 16;
    const NZ: usize = 16;
    const NT: usize = 12;
    const DT: f64 = 1e-8;
    const SPLIT: usize = 6; // past skip=3
    const RECORD_START_INDEX: usize = 4; // skip=3

    let make_solver = || {
        let mut solver = build_solver_with_sensor(NX, NY, NZ, NT, DT);
        let mut mask = Array3::<bool>::from_elem([NX, NY, NZ], false);
        mask[[NX / 2, NY / 2, NZ / 2]] = true;
        // Stats-only: NO SensorRecordField::Pressure and NO intensity (which implies pressure).
        let spec = SensorRecordSpec::from_fields(&[
            SensorRecordField::PressureMax,
            SensorRecordField::PressureMin,
            SensorRecordField::PressureRms,
            SensorRecordField::PressureFinal,
            SensorRecordField::VelocityMaxX,
            SensorRecordField::VelocityMinX,
            SensorRecordField::VelocityRmsX,
        ]);
        solver.sensor_recorder =
            SensorRecorder::with_spec(Some(&mask), (NX, NY, NZ), NT, spec).unwrap();
        assert!(solver.sensor_recorder.pressure_data_view().is_none());
        solver.fields.p[[NX / 4, NY / 4, NZ / 4]] = 1.0e5;
        solver.rhox[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
        solver.rhoy[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
        solver.rhoz[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
        solver
    };

    let mut solver_ref = make_solver();
    solver_ref
        .sensor_recorder
        .set_record_start_index(RECORD_START_INDEX);
    assert!(solver_ref.run_orchestrated(NT).unwrap().is_none());
    let ref_count = solver_ref.sensor_recorder.recorded_sample_count();
    let ref_stats = solver_ref.sensor_recorder.extract_all_stats().unwrap();
    let ref_vstats = solver_ref
        .sensor_recorder
        .extract_partial_velocity_stats()
        .unwrap();

    let ckpt_path = std::env::temp_dir().join(format!(
        "kwavers_test_ckpt_stats_only_{}.kwcp",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&ckpt_path);

    let mut solver_ckpt = make_solver();
    solver_ckpt
        .sensor_recorder
        .set_record_start_index(RECORD_START_INDEX);
    solver_ckpt.run_to_checkpoint(SPLIT, &ckpt_path).unwrap();

    let mut solver_resume = make_solver();
    assert!(solver_resume
        .run_from_checkpoint(&ckpt_path, NT - SPLIT)
        .unwrap()
        .is_none());
    let _ = std::fs::remove_file(&ckpt_path);

    assert_eq!(
        solver_resume.sensor_recorder.recorded_sample_count(),
        ref_count
    );
    assert_eq!(
        solver_resume.sensor_recorder.record_start_skip(),
        RECORD_START_INDEX - 1
    );

    let res_stats = solver_resume.sensor_recorder.extract_all_stats().unwrap();
    assert_eq!(ref_stats.p_max[0].to_bits(), res_stats.p_max[0].to_bits());
    assert_eq!(ref_stats.p_min[0].to_bits(), res_stats.p_min[0].to_bits());
    assert_eq!(ref_stats.p_rms[0].to_bits(), res_stats.p_rms[0].to_bits());
    assert_eq!(
        ref_stats.p_final[0].to_bits(),
        res_stats.p_final[0].to_bits()
    );

    let res_vstats = solver_resume
        .sensor_recorder
        .extract_partial_velocity_stats()
        .unwrap();
    assert_eq!(
        ref_vstats.ux_max.unwrap()[0].to_bits(),
        res_vstats.ux_max.unwrap()[0].to_bits()
    );
    assert_eq!(
        ref_vstats.ux_min.unwrap()[0].to_bits(),
        res_vstats.ux_min.unwrap()[0].to_bits()
    );
    assert_eq!(
        ref_vstats.ux_rms.unwrap()[0].to_bits(),
        res_vstats.ux_rms.unwrap()[0].to_bits()
    );
}

#[test]
fn test_checkpoint_velocity_and_intensity_timeseries_bit_exact_past_skip() {
    use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};

    const NX: usize = 16;
    const NY: usize = 16;
    const NZ: usize = 16;
    const NT: usize = 12;
    const DT: f64 = 1e-8;
    const SPLIT: usize = 7; // past skip=3
    const RECORD_START_INDEX: usize = 4; // skip=3

    let make_solver = || {
        let mut solver = build_solver_with_sensor(NX, NY, NZ, NT, DT);
        let mut mask = Array3::<bool>::from_elem([NX, NY, NZ], false);
        mask[[NX / 2, NY / 2, NZ / 2]] = true;
        let spec = SensorRecordSpec::from_fields(&[
            SensorRecordField::Pressure,
            SensorRecordField::VelocityX,
            SensorRecordField::VelocityY,
            SensorRecordField::VelocityZ,
            SensorRecordField::IntensityX,
            SensorRecordField::IntensityY,
            SensorRecordField::IntensityZ,
            SensorRecordField::IntensityAvgX,
            SensorRecordField::IntensityAvgY,
            SensorRecordField::IntensityAvgZ,
        ]);
        solver.sensor_recorder =
            SensorRecorder::with_spec(Some(&mask), (NX, NY, NZ), NT, spec).unwrap();
        solver.fields.p[[NX / 4, NY / 4, NZ / 4]] = 1.0e5;
        solver.rhox[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
        solver.rhoy[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
        solver.rhoz[[NX / 4, NY / 4, NZ / 4]] = 1.0e5 / (3.0 * SOUND_SPEED_WATER_SIM.powi(2));
        solver
    };

    let mut solver_ref = make_solver();
    solver_ref
        .sensor_recorder
        .set_record_start_index(RECORD_START_INDEX);
    let ref_p = solver_ref.run_orchestrated(NT).unwrap().unwrap();
    let ref_ux = solver_ref.sensor_recorder.extract_ux_data().unwrap();
    let ref_uy = solver_ref.sensor_recorder.extract_uy_data().unwrap();
    let ref_uz = solver_ref.sensor_recorder.extract_uz_data().unwrap();
    let ref_ix = solver_ref.sensor_recorder.extract_ix_data().unwrap();
    let ref_iy = solver_ref.sensor_recorder.extract_iy_data().unwrap();
    let ref_iz = solver_ref.sensor_recorder.extract_iz_data().unwrap();
    let ref_iavg_x = solver_ref.sensor_recorder.extract_i_avg_x().unwrap();
    let ref_iavg_y = solver_ref.sensor_recorder.extract_i_avg_y().unwrap();
    let ref_iavg_z = solver_ref.sensor_recorder.extract_i_avg_z().unwrap();

    let ckpt_path = std::env::temp_dir().join(format!(
        "kwavers_test_ckpt_vel_int_ts_{}.kwcp",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&ckpt_path);

    let mut solver_ckpt = make_solver();
    solver_ckpt
        .sensor_recorder
        .set_record_start_index(RECORD_START_INDEX);
    solver_ckpt.run_to_checkpoint(SPLIT, &ckpt_path).unwrap();

    let mut solver_resume = make_solver();
    let res_p = solver_resume
        .run_from_checkpoint(&ckpt_path, NT - SPLIT)
        .unwrap()
        .unwrap();
    let _ = std::fs::remove_file(&ckpt_path);

    let res_ux = solver_resume.sensor_recorder.extract_ux_data().unwrap();
    let res_uy = solver_resume.sensor_recorder.extract_uy_data().unwrap();
    let res_uz = solver_resume.sensor_recorder.extract_uz_data().unwrap();
    let res_ix = solver_resume.sensor_recorder.extract_ix_data().unwrap();
    let res_iy = solver_resume.sensor_recorder.extract_iy_data().unwrap();
    let res_iz = solver_resume.sensor_recorder.extract_iz_data().unwrap();

    for (name, r, c) in [
        ("p", &ref_p, &res_p),
        ("ux", &ref_ux, &res_ux),
        ("uy", &ref_uy, &res_uy),
        ("uz", &ref_uz, &res_uz),
        ("ix", &ref_ix, &res_ix),
        ("iy", &ref_iy, &res_iy),
        ("iz", &ref_iz, &res_iz),
    ] {
        assert_eq!(r.shape(), c.shape(), "{name} shape mismatch");
        for col in 0..NT {
            assert_eq!(
                r[[0, col]].to_bits(),
                c[[0, col]].to_bits(),
                "{name} bit mismatch at step {col}"
            );
        }
    }

    assert_eq!(
        ref_iavg_x[0].to_bits(),
        solver_resume.sensor_recorder.extract_i_avg_x().unwrap()[0].to_bits()
    );
    assert_eq!(
        ref_iavg_y[0].to_bits(),
        solver_resume.sensor_recorder.extract_i_avg_y().unwrap()[0].to_bits()
    );
    assert_eq!(
        ref_iavg_z[0].to_bits(),
        solver_resume.sensor_recorder.extract_i_avg_z().unwrap()[0].to_bits()
    );
}

#[test]
fn test_checkpoint_rejects_mismatched_time_series_presence() {
    use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};

    const NX: usize = 16;
    const NY: usize = 16;
    const NZ: usize = 16;
    const NT: usize = 6;
    const DT: f64 = 1e-8;

    let mut mask = Array3::<bool>::from_elem([NX, NY, NZ], false);
    mask[[NX / 2, NY / 2, NZ / 2]] = true;

    let spec_with_vel =
        SensorRecordSpec::from_fields(&[SensorRecordField::Pressure, SensorRecordField::VelocityX]);
    let spec_pressure_only = SensorRecordSpec::from_fields(&[SensorRecordField::Pressure]);

    let mut solver_ckpt = build_solver_with_sensor(NX, NY, NZ, NT, DT);
    solver_ckpt.sensor_recorder =
        SensorRecorder::with_spec(Some(&mask), (NX, NY, NZ), NT, spec_with_vel).unwrap();
    let ckpt_path = std::env::temp_dir().join(format!(
        "kwavers_test_ckpt_ts_mismatch_{}.kwcp",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&ckpt_path);
    solver_ckpt.run_to_checkpoint(2, &ckpt_path).unwrap();

    let mut solver_resume = build_solver_with_sensor(NX, NY, NZ, NT, DT);
    solver_resume.sensor_recorder =
        SensorRecorder::with_spec(Some(&mask), (NX, NY, NZ), NT, spec_pressure_only).unwrap();
    let err = solver_resume
        .run_from_checkpoint(&ckpt_path, NT - 2)
        .unwrap_err();
    let _ = std::fs::remove_file(&ckpt_path);
    assert!(
        err.to_string().contains("ux_data presence"),
        "expected ux_data presence mismatch error, got {err}"
    );
}

#[test]
fn test_checkpoint_rejects_pressure_only_into_velocity_recorder_and_allows_legacy_eof() {
    use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};

    const NX: usize = 16;
    const NY: usize = 16;
    const NZ: usize = 16;
    const NT: usize = 6;
    const DT: f64 = 1e-8;

    let mut mask = Array3::<bool>::from_elem([NX, NY, NZ], false);
    mask[[NX / 2, NY / 2, NZ / 2]] = true;

    let spec_pressure_only = SensorRecordSpec::from_fields(&[SensorRecordField::Pressure]);
    let spec_with_vel =
        SensorRecordSpec::from_fields(&[SensorRecordField::Pressure, SensorRecordField::VelocityX]);

    let mut solver_ckpt = build_solver_with_sensor(NX, NY, NZ, NT, DT);
    solver_ckpt.sensor_recorder =
        SensorRecorder::with_spec(Some(&mask), (NX, NY, NZ), NT, spec_pressure_only).unwrap();
    let ckpt_path = std::env::temp_dir().join(format!(
        "kwavers_test_ckpt_p_only_into_vel_{}.kwcp",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&ckpt_path);
    solver_ckpt.run_to_checkpoint(2, &ckpt_path).unwrap();

    // 1. Wave 6 pressure-only checkpoint (has_time_series = 0) resumed into a
    //    velocity-recording solver MUST be rejected instead of silently zero-filling.
    let mut solver_resume = build_solver_with_sensor(NX, NY, NZ, NT, DT);
    solver_resume.sensor_recorder =
        SensorRecorder::with_spec(Some(&mask), (NX, NY, NZ), NT, spec_with_vel.clone()).unwrap();
    let err = solver_resume
        .run_from_checkpoint(&ckpt_path, NT - 2)
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("ux_data presence (false) ≠ recorder ux_data presence (true)"),
        "expected asymmetric ux_data presence mismatch error, got {err}"
    );
    // File must remain on disk after a rejected restore.
    assert!(ckpt_path.exists());

    // 2. Legacy EOF checkpoint (missing the trailing has_time_series byte) MUST
    //    still load and resume into a velocity-recording solver for backward compat.
    let bytes = std::fs::read(&ckpt_path).unwrap();
    std::fs::write(&ckpt_path, &bytes[..bytes.len() - 1]).unwrap();
    let mut solver_legacy_resume = build_solver_with_sensor(NX, NY, NZ, NT, DT);
    solver_legacy_resume.sensor_recorder =
        SensorRecorder::with_spec(Some(&mask), (NX, NY, NZ), NT, spec_with_vel).unwrap();
    solver_legacy_resume
        .run_from_checkpoint(&ckpt_path, NT - 2)
        .expect("legacy EOF checkpoint without has_time_series must still resume");
    let _ = std::fs::remove_file(&ckpt_path);
}

#[test]
fn test_restore_time_series_rejects_shape_and_capacity_mismatches() {
    use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};
    use kwavers_receiver::recorder::simple::RecorderTimeSeriesCheckpoint;

    let mut mask = Array3::<bool>::from_elem([8, 8, 8], false);
    mask[[4, 4, 4]] = true;
    let spec =
        SensorRecordSpec::from_fields(&[SensorRecordField::Pressure, SensorRecordField::VelocityX]);
    let mut recorder = SensorRecorder::with_spec(Some(&mask), (8, 8, 8), 4, spec).unwrap();

    // Sensor count mismatch (2 vs 1).
    let wrong_sensors = RecorderTimeSeriesCheckpoint {
        ux_data: Some(leto::Array2::zeros([2, 2])),
        ..Default::default()
    };
    let err = recorder.restore_time_series(&wrong_sensors, 2).unwrap_err();
    assert!(err.to_string().contains("sensor count"));

    // Capacity overflow (next_step 5 > expected_steps 4).
    let overflow = RecorderTimeSeriesCheckpoint {
        ux_data: Some(leto::Array2::zeros([1, 5])),
        ..Default::default()
    };
    let err = recorder.restore_time_series(&overflow, 5).unwrap_err();
    assert!(err.to_string().contains("exceeds recorder capacity"));

    // Column count mismatch (3 != next_step 2).
    let wrong_cols = RecorderTimeSeriesCheckpoint {
        ux_data: Some(leto::Array2::zeros([1, 3])),
        ..Default::default()
    };
    let err = recorder.restore_time_series(&wrong_cols, 2).unwrap_err();
    assert!(err.to_string().contains("has 3 columns but next_step=2"));
}
