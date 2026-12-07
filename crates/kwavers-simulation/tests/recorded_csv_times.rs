use kwavers_core::time::Time;
use kwavers_field::indices::{LIGHT_IDX, PRESSURE_IDX};
use kwavers_grid::Grid;
use kwavers_receiver::recorder::{traits::RecorderTrait, Recorder, RecorderConfig};
use kwavers_receiver::{GridPoint, GridSensorSet};
use kwavers_simulation::io::{save_light_data, save_pressure_data};
use leto::Array4;
use std::{fs, io};

const DT: f64 = 1.0 / 1_048_576.0;

fn assert_export(
    export: fn(&Recorder, &Time, &str) -> io::Result<()>,
    field: usize,
    offset: f64,
    name: &str,
) {
    let grid = Grid::new(3, 3, 3, 1e-3, 1e-3, 1e-3).unwrap();
    let mut sensors = GridSensorSet::new();
    sensors.push(GridPoint::new(1, 0, 0));
    sensors.push(GridPoint::new(0, 2, 1));
    let time = Time::new(DT, 16);
    let config = RecorderConfig::create("unused").with_snapshot_interval(1000);
    let mut recorder = Recorder::from_config(config, sensors, &time, &grid);
    recorder.initialize(&grid).unwrap();
    let mut fields = Array4::zeros((3, 3, 3, 3));
    for (step, signal) in [(2, 11.0), (5, 23.0), (9, 47.0)] {
        fields[[field, 1, 0, 0]] = offset + signal;
        fields[[field, 0, 2, 1]] = offset + 2.0 * signal;
        recorder.record(&fields, step).unwrap();
    }
    let file = std::env::temp_dir().join(format!("kwavers-{}-{name}.csv", std::process::id()));
    let expected = [
        [2.0 * DT, offset + 11.0, offset + 22.0],
        [5.0 * DT, offset + 23.0, offset + 46.0],
        [9.0 * DT, offset + 47.0, offset + 94.0],
    ];
    // A caller's time plan can disagree with the recorded trace or be shorter.
    // Neither case changes the physical time of an already recorded sample.
    for supplied_time in [&time, &Time::new(10.0 * DT, 1)] {
        export(&recorder, supplied_time, file.to_str().unwrap()).unwrap();
        let csv = fs::read_to_string(&file).unwrap();
        fs::remove_file(&file).unwrap();
        let mut lines = csv.lines();
        assert_eq!(lines.next(), Some("Time,Sensor1,Sensor2"));
        let rows: Vec<Vec<f64>> = lines
            .map(|line| {
                line.split(',')
                    .map(|value| value.parse().unwrap())
                    .collect()
            })
            .collect();
        assert_eq!(rows, expected);
    }
}

#[test]
fn pressure_csv_pairs_recorded_seconds_with_sensor_values() {
    assert_export(save_pressure_data, PRESSURE_IDX, 0.0, "pressure");
}

#[test]
fn light_csv_pairs_recorded_seconds_with_sensor_values() {
    assert_export(save_light_data, LIGHT_IDX, 100.0, "light");
}
