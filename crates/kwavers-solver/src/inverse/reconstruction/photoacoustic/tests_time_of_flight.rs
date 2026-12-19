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
    let model = tof.assemble(|_| 1.0).unwrap().to_dense();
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
    let model = tof.assemble(|_| 1.0).unwrap().to_dense();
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

/// Independent dense reference evaluates all time samples rather than
/// reproducing the sparse arrival split or CSR traversal.
fn reference_dense(tof: &TimeOfFlight<'_>) -> Array2<f64> {
    let (nx, ny, nz) = tof.grid.dimensions();
    let ns = tof.sensors.len();
    let (dx, dy, dz) = tof.grid.spacing();
    let origin = tof.grid.origin;
    Array2::from_shape_fn([tof.n_time * ns, nx * ny * nz], |[r, v]| {
        let point = [
            origin[0] + (v / (ny * nz)) as f64 * dx,
            origin[1] + ((v / nz) % ny) as f64 * dy,
            origin[2] + (v % nz) as f64 * dz,
        ];
        let p = tof.sensors[r % ns];
        let distance = (0..3)
            .map(|i| (point[i] - p[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let u = distance / tof.sound_speed * tof.sampling_frequency;
        if u > (tof.n_time - 1) as f64 {
            0.0
        } else {
            (1.0 - (u - (r / ns) as f64).abs()).max(0.0)
        }
    })
}

#[test]
fn sparse_forward_and_transpose_match_independent_dense_reference() {
    // Exact endpoints, fractional arrival, sensor/voxel coincidence,
    // out-of-record sensor and rectangular volume with singleton axes.
    let grid = Grid::new(3, 2, 1, 1.0, 0.5, 1.0).unwrap();
    let sensors = [[0.0, 0.0, 0.0], [-0.25, 0.0, 0.0], [100.0, 0.0, 0.0]];
    let tof = TimeOfFlight {
        grid: &grid,
        sensors: &sensors,
        sound_speed: 1.0,
        sampling_frequency: 1.0,
        n_time: 3,
    };
    let a = tof.assemble(|_| 1.0).unwrap();
    let dense = reference_dense(&tof);
    let [m, n] = a.shape();
    assert!(a.nnz() <= 2 * n * sensors.len());
    assert_eq!(a.row(2).count(), 0);
    assert!(a.row(6).any(|(v, w)| v == 4 && w == 1.0));
    let x = Array1::from_shape_fn([n], |[v]| v as f64 - 2.5);
    let y = Array1::from_shape_fn([m], |[r]| (r % 7) as f64 - 3.0);
    let mut ax = Array1::zeros([m]);
    let mut aty = Array1::zeros([n]);
    a.forward(&x, &mut ax);
    a.transpose(&y, &mut aty);
    let mut expected_ax = Array1::zeros([m]);
    let mut expected_aty = Array1::zeros([n]);
    leto_ops::matvec(&dense.view(), &x.view(), &mut expected_ax.view_mut()).unwrap();
    leto_ops::matvec(
        &dense.transpose([1, 0]).unwrap(),
        &y.view(),
        &mut expected_aty.view_mut(),
    )
    .unwrap();
    for (&got, &want) in ax
        .iter()
        .zip(expected_ax.iter())
        .chain(aty.iter().zip(expected_aty.iter()))
    {
        assert!((got - want).abs() < 1e-12, "{got} != {want}");
    }
    let lhs: f64 = ax.iter().zip(y.iter()).map(|(&a, &b)| a * b).sum();
    let rhs: f64 = x.iter().zip(aty.iter()).map(|(&a, &b)| a * b).sum();
    assert!((lhs - rhs).abs() < 1e-12);
}

/// Same-runner benchmark against the predecessor's voxel/sensor dense
/// assembly. The dense matrix is bounded; no multi-GiB request is made.
/// Print timing and exact matrix payload (not process RSS). No timing
/// assertion: scheduler noise must not become a numerical test failure.
#[test]
fn sparse_same_runner_reference_comparison() {
    use std::hint::black_box;
    use std::mem::size_of;
    use std::time::Instant;

    for side in [8, 16] {
        let grid = Grid::new(side, side, side, 1.0, 1.0, 1.0).unwrap();
        let sensors: Vec<_> = (0..8).map(|s| [-1.25, s as f64, 0.0]).collect();
        let tof = TimeOfFlight {
            grid: &grid,
            sensors: &sensors,
            sound_speed: 1.0,
            sampling_frequency: 1.0,
            n_time: 64,
        };
        let n = side * side * side;
        let m = tof.n_time * sensors.len();
        let start = Instant::now();
        // Original #1894 assembly, retained only as a bounded benchmark.
        let mut dense = Array2::<f64>::zeros([m, n]);
        for v in 0..n {
            let (x, y, z) =
                grid.indices_to_coordinates(v / (side * side), (v / side) % side, v % side);
            for (s, p) in sensors.iter().enumerate() {
                let (rx, ry, rz) = (x - p[0], y - p[1], z - p[2]);
                let u = rz.mul_add(rz, rx.mul_add(rx, ry * ry)).sqrt();
                if u > (tof.n_time - 1) as f64 {
                    continue;
                }
                let lo = (u.floor() as usize).min(tof.n_time - 2);
                let f = u - lo as f64;
                dense[[lo * sensors.len() + s, v]] += 1.0 - f;
                dense[[(lo + 1) * sensors.len() + s, v]] += f;
            }
        }
        let dense_assembly = start.elapsed();
        let start = Instant::now();
        let a = tof.assemble(|_| 1.0).unwrap();
        let sparse_assembly = start.elapsed();
        let x = Array1::from_shape_fn([n], |[v]| (v % 13) as f64);
        let y = Array1::from_shape_fn([m], |[r]| (r % 7) as f64);
        let mut dense_ax = Array1::zeros([m]);
        let mut dense_aty = Array1::zeros([n]);
        let mut sparse_ax = Array1::zeros([m]);
        let mut sparse_aty = Array1::zeros([n]);
        let at = dense.transpose([1, 0]).unwrap();
        // Warm both kernels, then measure the same number of applications.
        leto_ops::matvec(&dense.view(), &x.view(), &mut dense_ax.view_mut()).unwrap();
        leto_ops::matvec(&at, &y.view(), &mut dense_aty.view_mut()).unwrap();
        a.forward(&x, &mut sparse_ax);
        a.transpose(&y, &mut sparse_aty);
        let start = Instant::now();
        for _ in 0..5 {
            leto_ops::matvec(&dense.view(), &x.view(), &mut dense_ax.view_mut()).unwrap();
            leto_ops::matvec(&at, &y.view(), &mut dense_aty.view_mut()).unwrap();
            black_box((&dense_ax, &dense_aty));
        }
        let dense_apply = start.elapsed();
        let start = Instant::now();
        for _ in 0..5 {
            a.forward(&x, &mut sparse_ax);
            a.transpose(&y, &mut sparse_aty);
            black_box((&sparse_ax, &sparse_aty));
        }
        let sparse_apply = start.elapsed();
        for (&got, &want) in sparse_ax
            .iter()
            .zip(dense_ax.iter())
            .chain(sparse_aty.iter().zip(dense_aty.iter()))
        {
            assert!((got - want).abs() <= 1e-10 * want.abs().max(1.0));
        }
        let dense_bytes = m * n * size_of::<f64>();
        let sparse_bytes =
            a.nnz() * (size_of::<f64>() + size_of::<usize>()) + (m + 1) * size_of::<usize>();
        assert!(sparse_bytes < dense_bytes);
        eprintln!("PA #1902 side={side} rows={m} voxels={n} nnz={} dense_payload_bytes={dense_bytes} sparse_payload_bytes={sparse_bytes} dense_assembly={dense_assembly:?} sparse_assembly={sparse_assembly:?} dense_5_pairs={dense_apply:?} sparse_5_pairs={sparse_apply:?}", a.nnz());
    }
}
