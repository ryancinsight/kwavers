use super::SensorRecorder;
use crate::recorder::config::RecordingMode;
use leto::{Array1, Array3};

#[test]
fn pressure_view_exposes_recorded_prefix_without_clone() {
    let mut mask = Array3::from_elem([3, 1, 1], false);
    mask[[1, 0, 0]] = true;
    let mut recorder = SensorRecorder::new(Some(&mask), (3, 1, 1), 2).unwrap();

    let mut p0 = Array3::zeros([3, 1, 1]);
    p0[[1, 0, 0]] = 7.0;
    recorder.record_step(&p0).unwrap();

    let full = recorder.pressure_data_view().unwrap();
    assert_eq!(full.shape(), [1, 2]);
    assert_eq!(full[[0, 0]], 7.0);
    assert_eq!(full[[0, 1]], 0.0);

    let recorded = recorder.recorded_pressure_view().unwrap();
    assert_eq!(recorded.shape(), [1, 1]);
    assert_eq!(recorded[[0, 0]], 7.0);
}

#[test]
fn checkpoint_view_matches_owned_checkpoint_state() {
    let mut mask = Array3::from_elem([3, 1, 1], false);
    mask[[1, 0, 0]] = true;
    let mut recorder = SensorRecorder::new(Some(&mask), (3, 1, 1), 2).unwrap();

    let mut p0 = Array3::zeros([3, 1, 1]);
    p0[[1, 0, 0]] = 13.0;
    recorder.record_step(&p0).unwrap();

    let (view, view_next, view_expected) = recorder.checkpoint_state_view().unwrap();
    let (owned, owned_next, owned_expected) = recorder.checkpoint_state().unwrap();

    assert_eq!(view_next, owned_next);
    assert_eq!(view_expected, owned_expected);
    assert_eq!(view.shape(), owned.shape());
    assert_eq!(view[[0, 0]], owned[[0, 0]]);
}

#[test]
fn checkpoint_resume_preserves_record_start_skip_for_stats() {
    let mut mask = Array3::from_elem([3, 1, 1], false);
    mask[[1, 0, 0]] = true;
    let modes = [RecordingMode::TimeSeries, RecordingMode::AllStatistics];
    let mut original = SensorRecorder::with_modes(Some(&mask), (3, 1, 1), 4, &modes).unwrap();
    // k-Wave 1-based record_start_index=3 -> skip steps 0 and 1.
    original.set_record_start_index(3);
    assert_eq!(original.record_start_skip(), 2);

    let mut p0 = Array3::zeros([3, 1, 1]);
    p0[[1, 0, 0]] = 99.0;
    original.record_step(&p0).unwrap();

    let (ckpt_data, ckpt_next, _ckpt_expected) = original.checkpoint_state().unwrap();
    let ckpt_skip = original.record_start_skip();

    let mut resumed = SensorRecorder::with_modes(Some(&mask), (3, 1, 1), 4, &modes).unwrap();
    resumed.set_record_start_skip(ckpt_skip);
    resumed
        .restore_from_checkpoint(ckpt_data, ckpt_next)
        .unwrap();
    assert_eq!(resumed.record_start_skip(), 2);

    // Step 1 (still < skip=2): excluded from stats.
    let mut p1 = Array3::zeros([3, 1, 1]);
    p1[[1, 0, 0]] = 77.0;
    resumed.record_step(&p1).unwrap();
    // Step 2 (== skip=2): included.
    let mut p2 = Array3::zeros([3, 1, 1]);
    p2[[1, 0, 0]] = 4.0;
    resumed.record_step(&p2).unwrap();
    // Step 3: included.
    let mut p3 = Array3::zeros([3, 1, 1]);
    p3[[1, 0, 0]] = -2.0;
    resumed.record_step(&p3).unwrap();

    let stats = resumed.extract_all_stats().unwrap();
    assert_eq!(stats.p_max[0], 4.0);
    assert_eq!(stats.p_min[0], -2.0);
    assert!((stats.p_rms[0] - (10.0_f64).sqrt()).abs() < 1e-12);
    assert_eq!(stats.p_final[0], -2.0);
}

#[test]
fn pressure_stat_fill_reuses_caller_storage() {
    let mut mask = Array3::from_elem([3, 1, 1], false);
    mask[[0, 0, 0]] = true;
    mask[[2, 0, 0]] = true;
    let modes = [RecordingMode::AllStatistics];
    let mut recorder = SensorRecorder::with_modes(Some(&mask), (3, 1, 1), 2, &modes).unwrap();

    let p0 = Array3::from_vec([3, 1, 1], vec![1.0, 9.0, -2.0]).unwrap();
    let p1 = Array3::from_vec([3, 1, 1], vec![4.0, 8.0, 6.0]).unwrap();
    recorder.record_step(&p0).unwrap();
    recorder.record_step(&p1).unwrap();

    let mut out = Array1::zeros([2]);
    recorder.fill_p_max(&mut out).unwrap();
    assert_eq!(out.as_slice().unwrap(), &[4.0, 6.0]);

    recorder.fill_p_min(&mut out).unwrap();
    assert_eq!(out.as_slice().unwrap(), &[1.0, -2.0]);

    recorder.fill_p_final(&mut out).unwrap();
    assert_eq!(out.as_slice().unwrap(), &[4.0, 6.0]);

    recorder.fill_p_rms(&mut out).unwrap();
    let expected_0 = ((1.0_f64.powi(2) + 4.0_f64.powi(2)) / 2.0).sqrt();
    let expected_1 = ((-2.0_f64).powi(2) + 6.0_f64.powi(2)).sqrt() / 2.0_f64.sqrt();
    assert!((out[0] - expected_0).abs() < 1e-14);
    assert!((out[1] - expected_1).abs() < 1e-14);

    let mut wrong_len = Array1::zeros([1]);
    assert!(recorder.fill_p_max(&mut wrong_len).is_err());
}

#[test]
fn pressure_stat_fill_errors_when_stats_not_requested() {
    let mut mask = Array3::from_elem([1, 1, 1], false);
    mask[[0, 0, 0]] = true;
    let recorder = SensorRecorder::new(Some(&mask), (1, 1, 1), 1).unwrap();

    let mut out = Array1::zeros([1]);
    assert!(recorder.fill_p_max(&mut out).is_err());
    assert_eq!(recorder.extract_p_max(), None);
}

#[test]
fn reset_starts_a_new_record_without_reallocating_or_retaining_samples() {
    use crate::recorder::fields::{SensorRecordField as F, SensorRecordSpec};

    let mask = Array3::from_elem([1, 1, 1], true);
    let spec = SensorRecordSpec::from_fields(&[
        F::Pressure,
        F::PressureMax,
        F::PressureRms,
        F::VelocityX,
        F::VelocityY,
        F::VelocityZ,
        F::VelocityRmsX,
        F::VelocityRmsY,
        F::VelocityRmsZ,
        F::IntensityX,
        F::IntensityY,
        F::IntensityZ,
        F::IntensityAvgX,
        F::IntensityAvgY,
        F::IntensityAvgZ,
    ]);
    let mut recorder = SensorRecorder::with_spec(Some(&mask), (1, 1, 1), 2, spec).unwrap();
    let mut record = |p, u, v, w| {
        recorder
            .record_step(&Array3::from_elem([1, 1, 1], p))
            .unwrap();
        recorder
            .record_velocity_step(
                &Array3::from_elem([1, 1, 1], u),
                &Array3::from_elem([1, 1, 1], v),
                &Array3::from_elem([1, 1, 1], w),
            )
            .unwrap();
    };
    record(23.0, 7.0, 8.0, 9.0);
    record(19.0, 5.0, 6.0, 7.0);
    let pointer = recorder
        .pressure
        .as_ref()
        .unwrap()
        .as_slice()
        .unwrap()
        .as_ptr();

    recorder.reset();

    assert_eq!(recorder.recorded_pressure_view().unwrap().shape(), [1, 0]);
    assert_eq!(recorder.sensor_indices(), &[(0, 0, 0)]);
    assert_eq!(
        recorder
            .pressure
            .as_ref()
            .unwrap()
            .as_slice()
            .unwrap()
            .as_ptr(),
        pointer
    );
    for buffer in [
        &recorder.pressure,
        &recorder.ux_data,
        &recorder.uy_data,
        &recorder.uz_data,
        &recorder.ix_data,
        &recorder.iy_data,
        &recorder.iz_data,
    ] {
        assert_eq!(buffer.as_ref().unwrap().as_slice().unwrap(), &[0.0, 0.0]);
    }
    recorder
        .record_step(&Array3::from_elem([1, 1, 1], 2.0))
        .unwrap();
    let velocity = Array3::from_elem([1, 1, 1], 3.0);
    recorder
        .record_velocity_step(&velocity, &velocity, &velocity)
        .unwrap();

    assert_eq!(recorder.recorded_pressure_view().unwrap().shape(), [1, 1]);
    assert_eq!(recorder.extract_p_max().unwrap()[0], 2.0);
    assert_eq!(recorder.extract_p_rms().unwrap()[0], 2.0);
    assert_eq!(recorder.ux_stats.as_ref().unwrap().global_max(), 3.0);
    assert_eq!(recorder.uy_stats.as_ref().unwrap().global_max(), 3.0);
    assert_eq!(recorder.uz_stats.as_ref().unwrap().global_max(), 3.0);
    assert_eq!(recorder.extract_i_avg_x().unwrap()[0], 6.0);
    assert_eq!(recorder.extract_i_avg_y().unwrap()[0], 6.0);
    assert_eq!(recorder.extract_i_avg_z().unwrap()[0], 6.0);
}

#[test]
fn record_step_values_stores_filtered_values_and_updates_full_grid_stats() {
    let mut mask = Array3::from_elem([2, 1, 1], false);
    mask[[0, 0, 0]] = true;
    mask[[1, 0, 0]] = true;
    let modes = [RecordingMode::TimeSeries, RecordingMode::AllStatistics];
    let mut recorder = SensorRecorder::with_modes(Some(&mask), (2, 1, 1), 2, &modes).unwrap();
    assert!(recorder.will_record_pressure());

    let mut field = Array3::from_elem([2, 1, 1], 4.0);
    field[[1, 0, 0]] = 10.0;

    recorder.record_step_values(&field, &[1.5, -2.5]).unwrap();
    assert_eq!(recorder.recorded_sample_count(), 1);
    let view = recorder.recorded_pressure_view().unwrap();
    assert_eq!(view.shape(), [2, 1]);
    assert_eq!(view[[0, 0]], 1.5);
    assert_eq!(view[[1, 0]], -2.5);
    // Full-grid stats reflect the unfiltered pressure field.
    assert_eq!(recorder.extract_p_max().unwrap()[0], 4.0);
    assert_eq!(recorder.extract_p_max().unwrap()[1], 10.0);

    // Second step saturates expected_steps == 2.
    recorder.record_step_values(&field, &[0.5, 0.25]).unwrap();
    assert_eq!(recorder.recorded_sample_count(), 2);
    assert!(!recorder.will_record_pressure());
}

#[test]
fn record_step_values_rejects_mismatched_length_without_mutating_state() {
    let mut mask = Array3::from_elem([2, 1, 1], false);
    mask[[0, 0, 0]] = true;
    mask[[1, 0, 0]] = true;
    let modes = [RecordingMode::TimeSeries, RecordingMode::MaxPressure];
    let mut recorder = SensorRecorder::with_modes(Some(&mask), (2, 1, 1), 2, &modes).unwrap();
    let field = Array3::from_elem([2, 1, 1], 7.0);

    let err = recorder.record_step_values(&field, &[1.0]).unwrap_err();
    assert!(
        matches!(err, kwavers_core::error::KwaversError::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );
    assert_eq!(recorder.recorded_sample_count(), 0);
    assert_eq!(recorder.extract_p_max().unwrap()[0], f64::NEG_INFINITY);
}

#[test]
fn record_step_values_empty_sensors_and_stats_only_will_not_record_pressure() {
    let modes = [RecordingMode::TimeSeries, RecordingMode::MaxPressure];
    let mut empty = SensorRecorder::with_modes::<Array3<bool>>(None, (1, 1, 1), 2, &modes).unwrap();
    assert!(!empty.will_record_pressure());
    let field = Array3::from_elem([1, 1, 1], 3.0);
    empty.record_step_values(&field, &[]).unwrap();
    assert_eq!(empty.recorded_sample_count(), 1);

    let mut mask = Array3::from_elem([1, 1, 1], false);
    mask[[0, 0, 0]] = true;
    let spec = crate::recorder::fields::SensorRecordSpec::from_fields(&[
        crate::recorder::fields::SensorRecordField::PressureMax,
    ]);
    let stats_only = SensorRecorder::with_spec(Some(&mask), (1, 1, 1), 2, spec).unwrap();
    assert!(!stats_only.will_record_pressure());
}

#[test]
fn saturated_record_step_does_not_overwrite_pressure_statistics() {
    let mut mask = Array3::from_elem([2, 1, 1], false);
    mask[[0, 0, 0]] = true;
    let modes = [RecordingMode::TimeSeries, RecordingMode::AllStatistics];
    let mut recorder = SensorRecorder::with_modes(Some(&mask), (2, 1, 1), 2, &modes).unwrap();

    let s0 = Array3::from_vec([2, 1, 1], vec![1.0, -2.0]).unwrap();
    let s1 = Array3::from_vec([2, 1, 1], vec![3.0, 4.0]).unwrap();
    let extra = Array3::from_vec([2, 1, 1], vec![99.0, -99.0]).unwrap();

    recorder.record_step(&s0).unwrap();
    recorder.record_step(&s1).unwrap();
    // Saturated call beyond expected_steps must not pollute traces or stats.
    recorder.record_step(&extra).unwrap();
    recorder.record_step_values(&extra, &[99.0]).unwrap();

    assert_eq!(recorder.recorded_sample_count(), 2);
    assert_eq!(recorder.extract_p_final().unwrap()[0], 3.0);
    assert_eq!(recorder.extract_p_max().unwrap()[0], 3.0);
    assert_eq!(recorder.extract_p_min().unwrap()[0], 1.0);
    let expected_rms = ((1.0_f64.powi(2) + 3.0_f64.powi(2)) / 2.0).sqrt();
    assert!((recorder.extract_p_rms().unwrap()[0] - expected_rms).abs() < 1e-14);
}

#[test]
fn record_start_index_skips_leading_steps_for_pressure_and_velocity_stats() {
    let mut mask = Array3::from_elem((2, 1, 1), false);
    mask[[0, 0, 0]] = true;
    use crate::recorder::fields::{SensorRecordField, SensorRecordSpec};
    let spec = SensorRecordSpec::from_fields(&[
        SensorRecordField::Pressure,
        SensorRecordField::PressureMax,
        SensorRecordField::PressureMin,
        SensorRecordField::PressureRms,
        SensorRecordField::PressureFinal,
        SensorRecordField::VelocityMaxX,
        SensorRecordField::VelocityMinX,
    ]);
    let mut recorder = SensorRecorder::with_spec(Some(&mask), (2, 1, 1), 4, spec).unwrap();
    // 1-based k-Wave convention: skip the first 2 steps (indices 0 and 1).
    recorder.set_record_start_index(3);

    let p_vals = [100.0, -200.0, 3.0, -4.0];
    let u_vals = [50.0, -60.0, 2.0, -1.0];
    let zero = Array3::zeros([2, 1, 1]);
    for (&pv, &uv) in p_vals.iter().zip(u_vals.iter()) {
        let p = Array3::from_elem((2, 1, 1), pv);
        let u = Array3::from_elem((2, 1, 1), uv);
        recorder.record_step(&p).unwrap();
        recorder.record_velocity_step(&u, &zero, &zero).unwrap();
    }

    // Time-series retains all 4 steps so downstream trimming keeps indices aligned.
    assert_eq!(recorder.recorded_sample_count(), 4);
    let p_trace = recorder.recorded_pressure_view().unwrap();
    assert_eq!(p_trace.shape(), [1, 4]);
    assert_eq!(p_trace[[0, 0]], 100.0);
    assert_eq!(p_trace[[0, 3]], -4.0);

    // Pressure stats reflect only steps 2 and 3 (values 3.0 and -4.0).
    assert_eq!(recorder.extract_p_max().unwrap()[0], 3.0);
    assert_eq!(recorder.extract_p_min().unwrap()[0], -4.0);
    assert_eq!(recorder.extract_p_final().unwrap()[0], -4.0);
    let expected_p_rms = ((3.0_f64.powi(2) + (-4.0_f64).powi(2)) / 2.0).sqrt();
    assert!((recorder.extract_p_rms().unwrap()[0] - expected_p_rms).abs() < 1e-14);

    // Velocity stats reflect only steps 2 and 3 (values 2.0 and -1.0).
    let ux_stats = recorder.ux_stats.as_ref().unwrap();
    assert_eq!(ux_stats.global_max(), 2.0);
    assert_eq!(ux_stats.global_min(), -1.0);
}

#[test]
fn record_start_index_skips_leading_steps_for_intensity_average() {
    let mut mask = Array3::from_elem((2, 1, 1), false);
    mask[[0, 0, 0]] = true;
    use crate::recorder::fields::{SensorRecordField, SensorRecordSpec};
    let spec = SensorRecordSpec::from_fields(&[
        SensorRecordField::Pressure,
        SensorRecordField::IntensityX,
        SensorRecordField::IntensityAvgX,
    ]);
    let mut recorder = SensorRecorder::with_spec(Some(&mask), (2, 1, 1), 4, spec).unwrap();
    // 1-based k-Wave convention: skip the first 2 steps (indices 0 and 1).
    recorder.set_record_start_index(3);

    let p_vals = [100.0, -200.0, 3.0, -4.0];
    let u_vals = [50.0, -60.0, 2.0, -1.0];
    let zero = Array3::zeros([2, 1, 1]);

    // Before reaching record_start_skip, average intensity must be 0 (not divide by 0 or negative).
    for step in 0..2 {
        let p = Array3::from_elem((2, 1, 1), p_vals[step]);
        let u = Array3::from_elem((2, 1, 1), u_vals[step]);
        recorder.record_step(&p).unwrap();
        recorder.record_velocity_step(&u, &zero, &zero).unwrap();
        assert_eq!(recorder.extract_i_avg_x().unwrap()[0], 0.0);
    }

    for step in 2..4 {
        let p = Array3::from_elem((2, 1, 1), p_vals[step]);
        let u = Array3::from_elem((2, 1, 1), u_vals[step]);
        recorder.record_step(&p).unwrap();
        recorder.record_velocity_step(&u, &zero, &zero).unwrap();
    }

    // Time-series retains all 4 steps so downstream trimming keeps indices aligned.
    let ix_trace = recorder.recorded_ix_view().unwrap();
    assert_eq!(ix_trace.shape(), [1, 4]);
    assert_eq!(ix_trace[[0, 0]], 5000.0);
    assert_eq!(ix_trace[[0, 1]], 12000.0);
    assert_eq!(ix_trace[[0, 2]], 6.0);
    assert_eq!(ix_trace[[0, 3]], 4.0);

    // Time-averaged intensity reflects only steps 2 and 3: (3*2 + (-4)*(-1)) / 2 = 5.0.
    assert!((recorder.extract_i_avg_x().unwrap()[0] - 5.0).abs() < 1e-14);
}
