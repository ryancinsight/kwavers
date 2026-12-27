#[cfg(test)]
mod simulation_contract_tests {
    use super::super::Simulation;
    use crate::array_utils::owned::{into_leto, into_ndarray};
    use crate::grid_py::Grid;
    use crate::medium_py::MediumInner;
    use crate::misc_bindings::time_reversal_reconstruction_impl;
    use crate::sensor_py::Sensor;
    use kwavers_grid::Grid as KwaversGrid;
    use kwavers_medium::HomogeneousMedium;
    use kwavers_receiver::recorder::fields::SensorRecordField;
    use kwavers_solver::forward::pstd::checkpoint::PSTDCheckpoint;
    use kwavers_solver::forward::pstd::config::{CompatibilityMode, PowerLawDispersion};
    use kwavers_source::GridSource;
    use numpy::ndarray::{array, Array2};

    #[test]
    fn trim_initial_recorder_sample_aligns_with_kwave_time_axis() {
        // Default record_start_index=1: keeps cols [0..Nt) → drops the LAST
        // column (post-final-step value), aligning with k-Wave's Nt-sample
        // window indexed by physical times [0, dt, …, (Nt−1)·dt].
        let nt_plus_one = array![[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0]];
        let trimmed = Simulation::trim_initial_recorder_sample(into_leto(nt_plus_one), 3, 1);
        assert_eq!(trimmed.shape(), [2, 3]);
        assert_eq!(trimmed[[0, 0]], 0.0); // p(0) preserved
        assert_eq!(trimmed[[0, 1]], 1.0);
        assert_eq!(trimmed[[0, 2]], 2.0); // p(2dt); p(3dt) dropped
        assert_eq!(trimmed[[1, 0]], 10.0);
        assert_eq!(trimmed[[1, 2]], 12.0);

        // Buffer already Nt cols (e.g. velocity buffers populated only inside
        // step_forward): pass through unchanged at start=1.
        let exact_nt = array![[1.0, 2.0, 3.0], [11.0, 12.0, 13.0]];
        let untouched = Simulation::trim_initial_recorder_sample(into_leto(exact_nt.clone()), 3, 1);
        assert_eq!(into_ndarray(untouched), exact_nt);

        // record_start_index=2: skip col 0, keep cols [1..Nt) → Nt-1 cols.
        let nt_plus_one2 = array![[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0]];
        let trimmed2 = Simulation::trim_initial_recorder_sample(into_leto(nt_plus_one2), 3, 2);
        assert_eq!(trimmed2.shape(), [2, 2]);
        assert_eq!(trimmed2[[0, 0]], 1.0);
        assert_eq!(trimmed2[[0, 1]], 2.0);
        assert_eq!(trimmed2[[1, 1]], 12.0);
    }

    #[test]
    fn trim_initial_recorder_view_aligns_with_kwave_time_axis() {
        let nt_plus_one = array![[0.0, 1.0, 2.0, 3.0], [10.0, 11.0, 12.0, 13.0]];
        let leto_in = into_leto(nt_plus_one);
        let trimmed = Simulation::trim_initial_recorder_view(leto_in.view(), 3, 1);
        assert_eq!(trimmed.shape(), [2, 3]);
        assert_eq!(trimmed[[0, 0]], 0.0);
        assert_eq!(trimmed[[0, 2]], 2.0);
        assert_eq!(trimmed[[1, 2]], 12.0);

        let exact_nt = array![[1.0, 2.0, 3.0], [11.0, 12.0, 13.0]];
        let leto_exact = into_leto(exact_nt.clone());
        let untouched = Simulation::trim_initial_recorder_view(leto_exact.view(), 3, 1);
        assert_eq!(into_ndarray(untouched), exact_nt);
    }

    #[test]
    fn record_modes_to_spec_maps_acoustic_intensity_fields() {
        let modes = vec!["Ix".to_string(), "I_avg_x".to_string()];
        let spec = Simulation::record_modes_to_spec(&modes);

        assert!(spec.contains(SensorRecordField::IntensityX));
        assert!(spec.contains(SensorRecordField::IntensityAvgX));
        assert!(spec.records_pressure());
        assert!(!spec.records_ux());
        assert!(spec.needs_any_velocity());
        assert!(spec.records_intensity_x());
        assert!(!spec.records_intensity_y());
    }

    #[test]
    fn time_reversal_reconstruction_impl_preserves_zero_field_with_pml_crop() {
        let grid = Grid::new(6, 6, 1, 0.1e-3, 0.1e-3, 0.1e-3).unwrap();
        let sensor_data = into_leto(Array2::zeros((3, 8)));
        let sensor_positions = into_leto(array![
            [0.0, 0.0, 0.0],
            [0.0, 0.1e-3, 0.0],
            [0.0, 0.2e-3, 0.0]
        ]);

        let reconstruction = time_reversal_reconstruction_impl(
            sensor_data,
            sensor_positions,
            &grid.inner,
            1500.0,
            1.0e8,
            Some(2),
        )
        .unwrap();

        assert_eq!(reconstruction.shape(), [6, 6, 1]);
        assert!(reconstruction.iter().all(|&value| value == 0.0));
    }

    /// A checkpoint restore whose sensor mask has no true element answers
    /// with the record the PSTD dispatch returns for that request: no rows and
    /// only the columns in the saved recording window.
    #[test]
    fn a_checkpoint_restore_without_sensors_returns_an_empty_record() {
        for (start, width) in [(1, 4), (3, 2), (4, 1)] {
            check_empty_restore(start, width);
        }
    }

    fn check_empty_restore(start: usize, width: usize) {
        let grid = KwaversGrid::new(12, 12, 12, 1.0e-3, 1.0e-3, 1.0e-3).expect("a valid 12^3 grid");
        let medium = MediumInner::Homogeneous(Box::new(HomogeneousMedium::new(
            1000.0, 1500.0, 0.0, 0.0, &grid,
        )));
        let total_steps = 4;
        let checkpoint_steps = 2;
        let dt = 1.0e-7;
        let mut mask = leto::Array3::zeros([12, 12, 12]);
        mask[[6, 6, 6]] = 1.0;
        let grid_source = GridSource {
            p_mask: Some(mask),
            p_signal: Some(
                leto::Array2::from_shape_vec([1, total_steps], vec![0.0, 1.0, 0.0, 0.0])
                    .expect("one signal row of total_steps samples"),
            ),
            ..GridSource::new_empty()
        };
        let mut sensor = Sensor {
            sensor_type: "mask".to_string(),
            position: None,
            mask: Some(leto::Array3::from_elem([12, 12, 12], false)),
            record_modes: Vec::new(),
            record_start_index: start,
            directivity_angle: None,
            directivity_pattern: None,
            directivity_size: None,
        };
        let path = std::env::temp_dir().join(format!(
            "kwavers-no-sensor-restore-{}.checkpoint",
            std::process::id()
        ));

        Simulation::run_pstd_to_checkpoint(
            &grid,
            &medium,
            total_steps,
            checkpoint_steps,
            dt,
            CompatibilityMode::Optimal,
            false,
            0.0,
            1.5,
            PowerLawDispersion::default(),
            grid_source.clone(),
            Vec::new(),
            Some(&sensor),
            None,
            Some(2),
            None,
            true,
            None,
            &path,
            &[],
        )
        .expect("the run to the checkpoint succeeds");
        let checkpoint = PSTDCheckpoint::load(&path).expect("the saved checkpoint loads");

        assert_eq!(checkpoint.sensor_record_start_skip, start - 1);
        sensor.record_start_index = 1;
        let result = Simulation::run_pstd_from_checkpoint_loaded(
            &grid,
            &medium,
            total_steps,
            dt,
            CompatibilityMode::Optimal,
            false,
            0.0,
            1.5,
            PowerLawDispersion::default(),
            grid_source,
            Vec::new(),
            Some(&sensor),
            None,
            Some(2),
            None,
            true,
            None,
            checkpoint,
            total_steps - checkpoint_steps,
            &path,
            &[],
        )
        .expect("a restore without sensors runs");

        assert_eq!(result.sensor_data.shape(), [0, width]);
    }
}
