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
fn pressure_mask_reset_is_atomic_and_restores_the_requested_layout() {
    use crate::recorder::fields::{SensorRecordField as F, SensorRecordSpec};

    let mask = Array3::from_elem([2, 1, 1], true);
    let shape = (2, 1, 1);
    let spec = SensorRecordSpec::from_fields(&[F::Pressure, F::VelocityX, F::PressureMax]);
    let mut recorder = SensorRecorder::with_spec(Some(&mask), shape, 3, spec).unwrap();
    let field = Array3::from_elem([2, 1, 1], 4.0);
    recorder.record_step(&field).unwrap();
    let before = recorder.checkpoint_state();
    assert!(recorder
        .reset_pressure_mask(Some(&mask), (3, 1, 1), 3)
        .is_err());
    assert!(recorder
        .reset_pressure_mask(Some(&mask), shape, usize::MAX)
        .is_err());
    assert_eq!(before, recorder.checkpoint_state());
    recorder
        .record_velocity_step(&field, &field, &field)
        .unwrap();
    recorder.reset_pressure_mask(Some(&mask), shape, 3).unwrap();
    assert!(!recorder.needs_velocity());
    assert!(recorder.full_pressure_statistics().is_none());
    recorder.record_step(&field).unwrap();
    let data_ptr = |r: &SensorRecorder| r.pressure.as_ref().unwrap().as_slice().unwrap().as_ptr();
    let original = data_ptr(&recorder);
    recorder.reset_pressure_mask(Some(&mask), shape, 3).unwrap();
    assert_eq!(data_ptr(&recorder), original);
    assert_eq!(recorder.recorded_sample_count(), 0);
    assert_eq!(
        recorder.extract_pressure_data(),
        Some(leto::Array2::zeros([2, 3]))
    );
}
