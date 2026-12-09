//! Homogeneous-medium photoacoustic back-projection (Xu & Wang, PRE 71, 016706).
//! Explicit surface quadrature is required for quantitative UBP. Position-only
//! weighting is an approximation, not a substitute for detector aperture metadata.

use aequitas::systems::si::quantities::{Area, Frequency, Length, Time, Velocity};
use aequitas::systems::si::units::{Hertz, Meter, MeterPerSecond, Second, SquareMeter};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use leto::{Array3, ArrayView2};
use moirai_parallel::{for_each_chunk_mut_enumerated_with, Adaptive};
use std::sync::atomic::{AtomicBool, Ordering};

/// Logical axes of the recorded pressure array.
#[derive(Debug, Clone, Copy)]
pub enum TraceLayout {
    SensorTime,
    TimeSensor,
}

/// Point detector surface quadrature metadata. Normal points into the domain.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceDetector {
    pub position: [Length<f64>; 3],
    pub inward_normal: [f64; 3],
    pub area: Area<f64>,
}

/// Uniformly sampled signed pressure, in pascals, starting at an absolute time.
#[derive(Debug, Clone, Copy)]
pub struct Acquisition {
    pub sound_speed: Velocity<f64>,
    pub sampling_frequency: Frequency<f64>,
    pub start_time: Time<f64>,
}

impl Acquisition {
    #[must_use]
    pub fn from_si(c: f64, fs: f64, t0: f64) -> Self {
        Self {
            sound_speed: Velocity::from_unit::<MeterPerSecond>(c),
            sampling_frequency: Frequency::from_unit::<Hertz>(fs),
            start_time: Time::from_unit::<Second>(t0),
        }
    }
}

/// Missing samples must not be replaced by the first or last recorded sample.
#[derive(Debug, Clone, Copy)]
pub enum MissingArrival {
    Reject,
    ZeroExtend,
}

/// Position-only quadrature approximations.
#[derive(Debug, Clone, Copy)]
pub enum ApproximateWeight {
    Uniform,
    InverseDistance { power: f64 },
}

#[derive(Clone, Copy)]
pub(crate) enum ProjectionTerm {
    Universal,
    Pressure,
}

#[derive(Clone, Copy)]
enum Geometry {
    Surface {
        position: [f64; 3],
        normal: [f64; 3],
        area: f64,
    },
    Point {
        position: [f64; 3],
        weight: ApproximateWeight,
    },
}

fn invalid(message: &str) -> KwaversError {
    KwaversError::InvalidInput(message.to_owned())
}

impl Geometry {
    fn position(self) -> [f64; 3] {
        match self {
            Self::Surface { position, .. } | Self::Point { position, .. } => position,
        }
    }

    fn weight(self, delta: [f64; 3], distance: f64) -> KwaversResult<f64> {
        let w = match self {
            Self::Surface { normal, area, .. } => {
                if distance == 0.0 {
                    return Err(invalid("UBP voxel coincides with a surface detector"));
                }
                let cosine = normal
                    .iter()
                    .zip(delta)
                    .map(|(n, x)| n * (x / distance))
                    .sum::<f64>();
                (area / distance / distance) * cosine.max(0.0)
            }
            Self::Point {
                weight: ApproximateWeight::Uniform,
                ..
            } => 1.0,
            Self::Point {
                weight: ApproximateWeight::InverseDistance { power },
                ..
            } => {
                // A singular point weight has no defined quadrature at coincidence.
                // Exclude this detector at that voxel in the approximate mode.
                if distance == 0.0 {
                    0.0
                } else {
                    match power {
                        1.0 => 1.0 / distance,
                        2.0 => (1.0 / distance) / distance,
                        _ => distance.powf(-power),
                    }
                }
            }
        };
        if !w.is_finite() || w < 0.0 {
            return Err(invalid("nonfinite UBP weight"));
        }
        Ok(w)
    }
}

/// Quantitative surface-weighted UBP for signed pressure in a homogeneous medium.
/// Requires a valid acquisition surface and adequate sampling; finite aperture
/// response and incomplete angular coverage are not corrected by normalization.
///
/// # Errors
/// Invalid input, singular detector geometry, uncovered voxels, or missing
/// arrivals under the reject policy.
pub fn reconstruct_surface(
    grid: &Grid,
    data: ArrayView2<f64>,
    layout: TraceLayout,
    detectors: &[SurfaceDetector],
    acquisition: Acquisition,
    missing: MissingArrival,
) -> KwaversResult<Array3<f64>> {
    let geometry = detectors
        .iter()
        .map(|d| {
            let position = d.position.map(|v| v.in_unit::<Meter>());
            let area = d.area.in_unit::<SquareMeter>();
            let n2 = d.inward_normal.iter().map(|x| x * x).sum::<f64>();
            if !area.is_finite() || area <= 0.0 || !n2.is_finite() || (n2 - 1.0).abs() > 1e-10 {
                return Err(invalid("invalid UBP detector area or inward unit normal"));
            }
            Ok(Geometry::Surface {
                position,
                normal: d.inward_normal,
                area,
            })
        })
        .collect::<KwaversResult<Vec<_>>>()?;
    reconstruct::<true>(
        grid,
        data,
        layout,
        &geometry,
        acquisition,
        missing,
        ProjectionTerm::Universal,
    )
}

/// Approximate position-only UBP. Uses explicit zero extension and excludes
/// singular inverse-distance detectors. No quantitative surface claim.
///
/// # Errors
/// Invalid grid, acquisition, shape, positions, or nonfinite arithmetic.
pub fn reconstruct_points(
    grid: &Grid,
    data: ArrayView2<f64>,
    layout: TraceLayout,
    positions: &[[f64; 3]],
    acquisition: Acquisition,
    weight: ApproximateWeight,
) -> KwaversResult<Array3<f64>> {
    project_points(
        grid,
        data,
        layout,
        positions,
        acquisition,
        weight,
        ProjectionTerm::Universal,
    )
}

pub(crate) fn project_points(
    grid: &Grid,
    data: ArrayView2<f64>,
    layout: TraceLayout,
    positions: &[[f64; 3]],
    acquisition: Acquisition,
    weight: ApproximateWeight,
    term: ProjectionTerm,
) -> KwaversResult<Array3<f64>> {
    if let ApproximateWeight::InverseDistance { power } = weight {
        if !power.is_finite() {
            return Err(invalid("invalid UBP distance power"));
        }
    }
    let geometry = positions
        .iter()
        .map(|&position| Geometry::Point { position, weight })
        .collect::<Vec<_>>();
    reconstruct(
        grid,
        data,
        layout,
        &geometry,
        acquisition,
        MissingArrival::ZeroExtend,
        term,
    )
}

fn reconstruct<const PARALLEL: bool>(
    grid: &Grid,
    data: ArrayView2<f64>,
    layout: TraceLayout,
    geometry: &[Geometry],
    acquisition: Acquisition,
    missing: MissingArrival,
    term: ProjectionTerm,
) -> KwaversResult<Array3<f64>> {
    let c = acquisition.sound_speed.in_unit::<MeterPerSecond>();
    let fs = acquisition.sampling_frequency.in_unit::<Hertz>();
    let t0 = acquisition.start_time.in_unit::<Second>();
    let start_sample = t0 * fs;
    if !c.is_finite() || c <= 0.0 || !fs.is_finite() || fs <= 0.0 || !start_sample.is_finite() {
        return Err(invalid("invalid UBP acquisition timing"));
    }
    data.layout()
        .validate_storage_len(data.data().len())
        .map_err(|_| invalid("UBP trace layout exceeds backing storage"))?;
    let [a, b] = data.shape();
    let (ns, nt) = match layout {
        TraceLayout::SensorTime => (a, b),
        TraceLayout::TimeSensor => (b, a),
    };
    if ns == 0 || ns != geometry.len() || nt < 3 {
        return Err(invalid(
            "UBP requires matching detectors and at least three samples",
        ));
    }
    grid.prepare_cell_lookup()
        .map_err(|_| invalid("invalid UBP grid"))?;
    let count = grid
        .checked_size()
        .ok_or_else(|| invalid("UBP grid size overflow"))?;
    let len = ns
        .checked_mul(nt)
        .ok_or_else(|| invalid("UBP trace length overflow"))?;
    let mut projected = Vec::new();
    projected
        .try_reserve_exact(len)
        .map_err(|_| invalid("UBP trace allocation failed"))?;
    for (s, det) in geometry.iter().enumerate() {
        if det.position().iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite UBP detector position"));
        }
        let p = |i: usize| match layout {
            TraceLayout::SensorTime => data[[s, i]],
            TraceLayout::TimeSensor => data[[i, s]],
        };
        for i in 0..nt {
            let v = p(i);
            let value = match term {
                ProjectionTerm::Pressure => v,
                ProjectionTerm::Universal => {
                    // Second-order finite differences in sample coordinates.
                    // t dp/dt = (t0 fs + i) dp/di.
                    let slope = if i == 0 {
                        (4.0 * (p(1) - v) - (p(2) - v)) * 0.5
                    } else if i == nt - 1 {
                        (4.0 * (v - p(i - 1)) - (v - p(i - 2))) * 0.5
                    } else {
                        (p(i + 1) - p(i - 1)) * 0.5
                    };
                    2.0 * (-(start_sample + i as f64)).mul_add(slope, v)
                }
            };
            if !v.is_finite() || !value.is_finite() {
                return Err(invalid("nonfinite UBP trace"));
            }
            projected.push(value);
        }
    }
    let (nx, ny, nz) = grid.dimensions();
    let mut output = Vec::new();
    output
        .try_reserve_exact(count)
        .map_err(|_| invalid("UBP volume allocation failed"))?;
    output.resize(count, 0.0);
    let yz = ny * nz;
    let voxel = |idx: usize| -> KwaversResult<f64> {
        let i = idx / yz;
        let j = (idx / nz) % ny;
        let k = idx % nz;
        let (x, y, z) = grid.indices_to_coordinates(i, j, k);
        let mut sum = 0.0;
        let mut weights = 0.0;
        for (s, det) in geometry.iter().enumerate() {
            let pos = det.position();
            let r = [x - pos[0], y - pos[1], z - pos[2]];
            let d = r[0].mul_add(r[0], r[1].mul_add(r[1], r[2] * r[2])).sqrt();
            if !d.is_finite() {
                return Err(invalid("nonfinite UBP distance"));
            }
            let w = det.weight(r, d)?;
            if w == 0.0 {
                continue;
            }
            weights += w;
            let u = (d / c - t0) * fs;
            if !u.is_finite() {
                return Err(invalid("nonfinite UBP arrival"));
            }
            if u < 0.0 || u > (nt - 1) as f64 {
                match missing {
                    MissingArrival::Reject => {
                        return Err(invalid("UBP arrival outside recording"))
                    }
                    MissingArrival::ZeroExtend => continue,
                }
            }
            let lo = (u.floor() as usize).min(nt - 2);
            let f = u - lo as f64;
            let trace = &projected[s * nt..(s + 1) * nt];
            let b = trace[lo].mul_add(1.0 - f, trace[lo + 1] * f);
            sum = b.mul_add(w, sum);
        }
        let value = sum / weights;
        if !value.is_finite() {
            return Err(invalid("UBP voxel has no coverage or nonfinite result"));
        }
        Ok(value)
    };
    if PARALLEL {
        // Only the exceptional path touches the atomic. Recompute the first
        // failing voxel serially to report the same error as the serial route.
        let failed = AtomicBool::new(false);
        const CHUNK: usize = 512;
        for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(
            &mut output,
            CHUNK,
            |chunk_idx, chunk| {
                let base = chunk_idx * CHUNK;
                for (offset, dst) in chunk.iter_mut().enumerate() {
                    match voxel(base + offset) {
                        Ok(value) => *dst = value,
                        Err(_) => {
                            *dst = f64::NAN;
                            failed.store(true, Ordering::Relaxed);
                        }
                    }
                }
            },
        );
        if failed.load(Ordering::Relaxed) {
            if let Some(idx) = output.iter().position(|x| x.is_nan()) {
                voxel(idx)?;
            }
            return Err(invalid("UBP parallel reconstruction failed"));
        }
    } else {
        for (idx, dst) in output.iter_mut().enumerate() {
            *dst = voxel(idx)?;
        }
    }
    Array3::from_shape_vec([nx, ny, nz], output).map_err(|_| invalid("UBP output shape mismatch"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use leto::Array2;

    #[test]
    fn fractional_arrival_derivative_layout_origin_and_area() {
        let mut grid = Grid::new(1, 1, 1, 0.25, 0.5, 0.75).unwrap();
        grid.origin = [2.0, 0.0, 0.0];
        // Both detectors are 1.25 m from the voxel. p(t)=a+b t
        // gives exactly 2a, including nonzero recording start.
        let det = [
            SurfaceDetector {
                position: [0.75, 0.0, 0.0].map(Length::from_unit::<Meter>),
                inward_normal: [1.0, 0.0, 0.0],
                area: Area::from_unit::<SquareMeter>(1.0),
            },
            SurfaceDetector {
                position: [3.25, 0.0, 0.0].map(Length::from_unit::<Meter>),
                inward_normal: [-0.5, 0.75_f64.sqrt(), 0.0],
                area: Area::from_unit::<SquareMeter>(4.0),
            },
        ];
        let a = Acquisition::from_si(1.0, 2.0, 0.5);
        let mut st = Array2::zeros([2, 5]);
        let mut ts = Array2::zeros([5, 2]);
        for s in 0..2 {
            for i in 0..5 {
                let t = 0.5 + i as f64 * 0.5;
                let p = if s == 0 { 1.0 + 3.0 * t } else { 4.0 - 2.0 * t };
                st[[s, i]] = p;
                ts[[i, s]] = p;
            }
        }
        for (data, layout) in [
            (st.view(), TraceLayout::SensorTime),
            (ts.view(), TraceLayout::TimeSensor),
        ] {
            let volume =
                reconstruct_surface(&grid, data, layout, &det, a, MissingArrival::Reject).unwrap();
            // Solid-angle ratio 1:2. Expected (2+2*8)/3=6 Pa.
            assert!((volume[[0, 0, 0]] - 6.0).abs() < 1e-12);
        }
    }

    #[test]
    fn quadratic_trace_requires_fractional_interpolation() {
        let grid = Grid::new(1, 1, 1, 1.0, 1.0, 1.0).unwrap();
        let mut data = Array2::zeros([1, 4]);
        for i in 0..4 {
            data[[0, i]] = (i * i) as f64;
        }
        let output = reconstruct_points(
            &grid,
            data.view(),
            TraceLayout::SensorTime,
            &[[1.25, 0.0, 0.0]],
            Acquisition::from_si(1.0, 1.0, 0.0),
            ApproximateWeight::Uniform,
        )
        .unwrap();
        // b(1)=-2, b(2)=-8. Fractional interpolation at 1.25 => -3.5.
        assert!((output[[0, 0, 0]] + 3.5).abs() < 1e-12);
    }

    #[test]
    fn out_of_record_is_zero_not_endpoint() {
        let grid = Grid::new(1, 1, 1, 1.0, 1.0, 1.0).unwrap();
        let data = Array2::from_shape_vec([1, 3], vec![4.0, 4.0, 4.0]).unwrap();
        let output = reconstruct_points(
            &grid,
            data.view(),
            TraceLayout::SensorTime,
            &[[4.0, 0.0, 0.0]],
            Acquisition::from_si(1.0, 1.0, 0.0),
            ApproximateWeight::Uniform,
        )
        .unwrap();
        assert_eq!(output[[0, 0, 0]], 0.0);
    }

    #[test]
    fn off_center_gaussian_initial_pressure() {
        // Independent analytical 3D radial wave solution for a Gaussian p0.
        // 512 equal-area Fibonacci sphere detectors, 40 MHz.
        let ns = 512;
        let nt = 512;
        let radius = 0.010;
        let sigma = 0.0004;
        let c = 1500.0;
        let fs = 40e6;
        let center = [0.0013, -0.0007, 0.0003];
        let mut grid = Grid::new(81, 81, 1, 0.0001, 0.0001, 0.0001).unwrap();
        grid.origin = [-0.004, -0.004, center[2]];
        let mut data = Array2::zeros([ns, nt]);
        let mut detectors = Vec::with_capacity(ns);
        for s in 0..ns {
            let z = 1.0 - 2.0 * (s as f64 + 0.5) / ns as f64;
            let phi = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt()) * s as f64;
            let radial = (1.0 - z * z).sqrt();
            let n = [radial * phi.cos(), radial * phi.sin(), z];
            let pos = n.map(|x| x * radius);
            let d = pos
                .iter()
                .zip(center)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt();
            detectors.push(SurfaceDetector {
                position: pos.map(Length::from_unit::<Meter>),
                inward_normal: n.map(|x| -x),
                area: Area::from_unit::<SquareMeter>(
                    4.0 * std::f64::consts::PI * radius * radius / ns as f64,
                ),
            });
            for t in 0..nt {
                let ct = c * t as f64 / fs;
                let g = |r: f64| r * (-r * r / (2.0 * sigma * sigma)).exp();
                data[[s, t]] = (g(d - ct) + g(d + ct)) / (2.0 * d);
            }
        }
        // 512 samples at 40 MHz cover 19.2 mm, beyond all detector arrivals.
        let out = reconstruct_surface(
            &grid,
            data.view(),
            TraceLayout::SensorTime,
            &detectors,
            Acquisition::from_si(c, fs, 0.0),
            MissingArrival::Reject,
        )
        .unwrap();
        let mut error = 0.0;
        let mut norm = 0.0;
        let mut peak = (0, 0, f64::NEG_INFINITY);
        for i in 0..81 {
            for j in 0..81 {
                let (x, y, z) = grid.indices_to_coordinates(i, j, 0);
                let d2 =
                    (x - center[0]).powi(2) + (y - center[1]).powi(2) + (z - center[2]).powi(2);
                let expected = (-d2 / (2.0 * sigma * sigma)).exp();
                let actual = out[[i, j, 0]];
                error += (actual - expected).powi(2);
                norm += expected * expected;
                if actual > peak.2 {
                    peak = (i, j, actual);
                }
            }
        }
        assert_eq!((peak.0, peak.1), (53, 33));
        assert!((peak.2 - 1.0).abs() < 0.01, "peak {}", peak.2);
        assert!(
            (error / norm).sqrt() < 0.03,
            "relative L2 {}",
            (error / norm).sqrt()
        );
    }

    #[test]
    fn strided_square_layout_and_parallel_serial_equivalence() {
        let grid = Grid::new(33, 17, 2, 0.01, 0.02, 0.03).unwrap();
        let mut storage = [f64::NAN; 27];
        let mut dense = Array2::zeros([3, 3]);
        for sensor in 0..3 {
            for t in 0..3 {
                let value = (sensor + 1) as f64 + (t * t) as f64;
                dense[[sensor, t]] = value;
                storage[1 + 8 * sensor + 2 * t] = value;
            }
        }
        let layout = leto::Layout::try_new([3, 3], [8, 2], 1).unwrap();
        let view = ArrayView2::try_new(layout, &storage).unwrap();
        let positions = [[-0.2, 0.0, 0.0], [0.0, -0.3, 0.0], [0.0, 0.0, -0.4]];
        let acquisition = Acquisition::from_si(1.0, 2.0, 0.0);
        let geometry = positions.map(|position| Geometry::Point {
            position,
            weight: ApproximateWeight::Uniform,
        });
        let serial = reconstruct::<false>(
            &grid,
            dense.view(),
            TraceLayout::SensorTime,
            &geometry,
            acquisition,
            MissingArrival::ZeroExtend,
            ProjectionTerm::Universal,
        )
        .unwrap();
        let parallel = reconstruct_points(
            &grid,
            view,
            TraceLayout::SensorTime,
            &positions,
            acquisition,
            ApproximateWeight::Uniform,
        )
        .unwrap();
        assert_eq!(parallel, serial);
        let transposed = leto::Layout::try_new([3, 3], [2, 8], 1).unwrap();
        let time_major = ArrayView2::try_new(transposed, &storage).unwrap();
        let result = reconstruct_points(
            &grid,
            time_major,
            TraceLayout::TimeSensor,
            &positions,
            acquisition,
            ApproximateWeight::Uniform,
        )
        .unwrap();
        assert_eq!(result, serial);
    }

    #[test]
    fn parallel_and_serial_report_identical_missing_arrival_error() {
        let grid = Grid::new(32, 32, 2, 1.0, 1.0, 1.0).unwrap();
        let data = Array2::from_elem([1, 3], 1.0);
        let geometry = [Geometry::Point {
            position: [-1.0, 0.0, 0.0],
            weight: ApproximateWeight::Uniform,
        }];
        let acquisition = Acquisition::from_si(1.0, 1.0, 0.0);
        let a = reconstruct::<false>(
            &grid,
            data.view(),
            TraceLayout::SensorTime,
            &geometry,
            acquisition,
            MissingArrival::Reject,
            ProjectionTerm::Universal,
        )
        .unwrap_err();
        let b = reconstruct::<true>(
            &grid,
            data.view(),
            TraceLayout::SensorTime,
            &geometry,
            acquisition,
            MissingArrival::Reject,
            ProjectionTerm::Universal,
        )
        .unwrap_err();
        assert_eq!(a.to_string(), b.to_string());
    }


    // Deliberately not a timing assertion: the same numerical operation is
    // measured in alternating order on one host and the full outputs compared.
    #[test]
    #[ignore = "manual paired throughput benchmark; run with --ignored --nocapture"]
    fn paired_serial_moirai_throughput() {
        use std::time::Instant;

        let grid = Grid::new(64, 64, 4, 0.0001, 0.0001, 0.0002).unwrap();
        let ns = 128;
        let nt = 512;
        let mut data = Array2::zeros([ns, nt]);
        let geometry = (0..ns)
            .map(|s| {
                let phi = std::f64::consts::TAU * s as f64 / ns as f64;
                Geometry::Point {
                    position: [0.003 + 0.01 * phi.cos(), 0.003 + 0.01 * phi.sin(), 0.0],
                    weight: ApproximateWeight::Uniform,
                }
            })
            .collect::<Vec<_>>();
        for s in 0..ns {
            for t in 0..nt {
                data[[s, t]] = (t as f64 * 0.1 + s as f64 * 0.03).sin();
            }
        }
        let acquisition = Acquisition::from_si(1500.0, 20e6, 0.0);
        let run_serial = || {
            reconstruct::<false>(
                &grid,
                data.view(),
                TraceLayout::SensorTime,
                &geometry,
                acquisition,
                MissingArrival::ZeroExtend,
                ProjectionTerm::Universal,
            )
            .unwrap()
        };
        let run_parallel = || {
            reconstruct::<true>(
                &grid,
                data.view(),
                TraceLayout::SensorTime,
                &geometry,
                acquisition,
                MissingArrival::ZeroExtend,
                ProjectionTerm::Universal,
            )
            .unwrap()
        };
        assert_eq!(run_serial(), run_parallel());
        let mut serial = Vec::with_capacity(5);
        let mut parallel = Vec::with_capacity(5);
        for i in 0..5 {
            let (a, b) = if i % 2 == 0 {
                let start = Instant::now();
                let a = run_serial();
                serial.push(start.elapsed());
                let start = Instant::now();
                let b = run_parallel();
                parallel.push(start.elapsed());
                (a, b)
            } else {
                let start = Instant::now();
                let b = run_parallel();
                parallel.push(start.elapsed());
                let start = Instant::now();
                let a = run_serial();
                serial.push(start.elapsed());
                (a, b)
            };
            assert_eq!(a, b);
        }
        serial.sort_unstable();
        parallel.sort_unstable();
        eprintln!(
            "UBP end-to-end serial={:?}, Moirai={:?}, speedup={:.3}x",
            serial,
            parallel,
            serial[2].as_secs_f64() / parallel[2].as_secs_f64()
        );
    }

}
