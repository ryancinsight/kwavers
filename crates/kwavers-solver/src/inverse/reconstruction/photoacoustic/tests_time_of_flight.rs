//! Geometry and adjointness of the shared time-of-flight operator.

use super::super::super::ubp::{project_points, Acquisition, ApproximateWeight, ProjectionTerm};
use super::*;

/// Anisotropic, non-unit grid with an offset origin (kwavers#1450 used a
/// 1 m cube `dx = 1/nx` and ignored both).
fn grid() -> Grid {
    let mut grid = Grid::new(5, 4, 3, 1.0e-4, 2.0e-4, 5.0e-5).unwrap();
    grid.origin = [-2.0e-4, 1.0e-4, 3.0e-4];
    grid
}

const SENSORS: [[f64; 3]; 3] = [
    [-1.0e-3, 0.0, 0.0],
    [0.0, 1.5e-3, 2.0e-4],
    [9.0e-4, 0.0, 1.0e-3],
];
const C: f64 = 1500.0;
const FS: f64 = 2.0e7;

#[test]
fn arrivals_sit_at_physical_distance_on_an_anisotropic_grid() {
    let grid = grid();
    let n_time = 40;
    let tof = TimeOfFlight {
        grid: &grid,
        sensors: &SENSORS,
        sound_speed: C,
        sampling_frequency: FS,
        n_time,
    };
    let model = tof.assemble(|_| 1.0).unwrap();
    assert_eq!(model.shape(), [SENSORS.len() * n_time, 60]);
    for i in 0..5 {
        for j in 0..4 {
            for k in 0..3 {
                let v = (i * 4 + j) * 3 + k;
                let r = [
                    -2.0e-4 + i as f64 * 1.0e-4,
                    1.0e-4 + j as f64 * 2.0e-4,
                    3.0e-4 + k as f64 * 5.0e-5,
                ];
                for (s, p) in SENSORS.iter().enumerate() {
                    let d = ((r[0] - p[0]).powi(2) + (r[1] - p[1]).powi(2) + (r[2] - p[2]).powi(2))
                        .sqrt();
                    let u = d / C * FS;
                    let lo = u.floor() as usize;
                    let f = u - lo as f64;
                    for t in 0..n_time {
                        let want = if t == lo {
                            1.0 - f
                        } else if t == lo + 1 {
                            f
                        } else {
                            0.0
                        };
                        let got = model[[t * SENSORS.len() + s, v]];
                        assert!((got - want).abs() < 1e-9, "v{v} s{s} t{t}: {got} vs {want}");
                    }
                }
            }
        }
    }
}

/// `Aᵀ` with unit amplitude is the pressure back-projection of `ubp.rs`
/// summed over sensors (uniform weights average over `n_sensors`).
#[test]
fn transpose_matches_ubp_pressure_back_projection() {
    let grid = grid();
    let n_time = 40;
    let tof = TimeOfFlight {
        grid: &grid,
        sensors: &SENSORS,
        sound_speed: C,
        sampling_frequency: FS,
        n_time,
    };
    let model = tof.assemble(|_| 1.0).unwrap();
    let record = Array2::from_shape_fn([n_time, SENSORS.len()], |[t, s]| {
        ((t * 7 + s * 3) % 11) as f64 - 4.5
    });
    let ubp = project_points(
        &grid,
        record.view(),
        TraceLayout::TimeSensor,
        &SENSORS,
        Acquisition::from_si(C, FS, 0.0),
        ApproximateWeight::Uniform,
        ProjectionTerm::Pressure,
    )
    .unwrap();
    let flat: Vec<f64> = record.iter().copied().collect();
    for (v, want) in ubp.iter().enumerate() {
        let back: f64 = (0..model.shape()[0]).map(|r| model[[r, v]] * flat[r]).sum();
        assert!(
            (back - SENSORS.len() as f64 * want).abs() < 1e-9,
            "voxel {v}"
        );
    }
}

#[test]
fn integrated_record_follows_layout_and_rejects_mismatched_shapes() {
    let grid = grid();
    let tof = TimeOfFlight {
        grid: &grid,
        sensors: &SENSORS[..2],
        sound_speed: C,
        sampling_frequency: FS,
        n_time: 4,
    };
    let ts = Array2::from_shape_fn([4, 2], |[t, s]| (t + 10 * s) as f64);
    let st = Array2::from_shape_fn([2, 4], |[s, t]| (t + 10 * s) as f64);
    let a = tof
        .integrated_record(ts.view(), TraceLayout::TimeSensor)
        .unwrap();
    let b = tof
        .integrated_record(st.view(), TraceLayout::SensorTime)
        .unwrap();
    assert_eq!(a, b);
    // Sensor 1, t = 2: c²/fs · ((10 + 11)/2 + (11 + 12)/2).
    assert!((a[2 * 2 + 1] - C * C / FS * 22.0).abs() < 1e-9);
    assert_eq!(a[1], 0.0);
    assert!(tof
        .integrated_record(st.view(), TraceLayout::TimeSensor)
        .is_err());
    let short = TimeOfFlight { n_time: 1, ..tof };
    assert!(short.assemble(|_| 1.0).is_err());
}
