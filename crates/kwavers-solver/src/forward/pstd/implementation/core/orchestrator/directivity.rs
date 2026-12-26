//! 2D k-space directional sensor filtering for PSTD (k-Wave `kSensorDirectivity`).
//!
//! Groups sensor points by unique `(angle, pattern, size)` profile so that
//! each unique directional response requires only a single 2D inverse FFT
//! filter pass per time step, and the forward 2D FFT of the pressure slice is
//! computed at most once per time step (mirroring k-Wave's
//! `kspaceFirstOrder2D` optimization).
//!
//! # Filter Symmetry
//!
//! - **`DirectivityPattern::Pressure`** uses the real, even sinc response
//!   `D(kx, ky) = sinc(L * k_perp / 2)`, preserving Hermitian symmetry and
//!   zero phase.
//! - **`DirectivityPattern::Gradient`** uses the real, even dipole response
//!   `D(kx, ky) = |cos(phi - theta_0)| = |k . n| / |k|`, matching k-Wave's
//!   zero-phase real-space gradient filter so that `Re(IFFT(D * FFT(p)))`
//!   preserves real plane waves with amplitude `|cos(phi - theta_0)|` rather
//!   than collapsing to zero under an odd real multiplier.

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::fft::{Complex64, Fft2d, Fft2dInOutExt, Shape2D, FFT_CACHE_2D};
use kwavers_receiver::{DirectivityPattern, SensorDirectivity};
use leto::{Array2, Array3};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

/// Canonical hashable key for grouping identical directivity profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DirectivityKey {
    angle_bits: u64,
    pattern: DirectivityPattern,
    size_bits: u64,
}

impl DirectivityKey {
    fn from_profile(profile: SensorDirectivity) -> Self {
        let angle_norm = if profile.angle_rad() == 0.0 {
            0.0
        } else {
            profile.angle_rad()
        };
        let size_norm = match profile.pattern() {
            DirectivityPattern::Pressure => {
                if profile.size_m() == 0.0 {
                    0.0
                } else {
                    profile.size_m()
                }
            }
            // Gradient response is independent of element size.
            DirectivityPattern::Gradient => 0.0,
        };
        Self {
            angle_bits: angle_norm.to_bits(),
            pattern: profile.pattern(),
            size_bits: size_norm.to_bits(),
        }
    }
}

/// Recorder row and in-plane grid coordinates `(row, i, j)`.
type SensorSample = (usize, usize, usize);

/// One unique directional response group and its precomputed 2D k-space filter.
#[derive(Debug)]
struct DirectivityGroup {
    /// `(recorder_row, i, j)` triples sharing this directivity profile.
    sensors: Vec<SensorSample>,
    /// Precomputed even real filter `H(kx, ky)` of shape `[nx, ny]`.
    filter: Array2<f64>,
}

/// Precomputed 2D k-space directional sensor filter with reusable scratch buffers.
pub struct DirectionalSensorFilter {
    nx: usize,
    ny: usize,
    fft: Arc<Fft2d>,
    groups: Vec<DirectivityGroup>,
    /// Omnidirectional sensors `(recorder_row, i, j)` sampled directly (no FFT).
    omni_sensors: Vec<SensorSample>,
    // Reusable scratch buffers (zero per-step allocations).
    slice_buf: Array2<f64>,
    p_hat: Array2<Complex64>,
    filtered_hat: Array2<Complex64>,
    filtered_p: Array2<f64>,
    ifft_scratch: Array2<Complex64>,
    sample_buf: Vec<f64>,
}

impl std::fmt::Debug for DirectionalSensorFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectionalSensorFilter")
            .field("nx", &self.nx)
            .field("ny", &self.ny)
            .field("num_groups", &self.groups.len())
            .field("num_omni_sensors", &self.omni_sensors.len())
            .field("num_sensors", &self.sample_buf.len())
            .finish_non_exhaustive()
    }
}

impl DirectionalSensorFilter {
    /// Build a 2D k-space directional filter for a 2D grid (`nz == 1`).
    ///
    /// Returns `Ok(None)` if every sensor is omnidirectional so callers can
    /// keep the zero-overhead unfiltered path active.
    ///
    /// # Errors
    /// - Returns [`KwaversError::FeatureNotAvailable`] if `nz != 1`.
    /// - Returns [`KwaversError::InvalidInput`] if `sensor_indices.len() != directivities.len()`,
    ///   if `nx == 0 || ny == 0`, or if `dx <= 0 || dy <= 0` (or non-finite).
    pub fn try_new(
        grid_shape: (usize, usize, usize),
        grid_spacing: (f64, f64),
        sensor_indices: &[(usize, usize, usize)],
        directivities: &[SensorDirectivity],
    ) -> KwaversResult<Option<Self>> {
        let (nx, ny, nz) = grid_shape;
        let (dx, dy) = grid_spacing;

        if nz != 1 {
            return Err(KwaversError::FeatureNotAvailable(format!(
                "2D k-space sensor directivity requires a 2D grid (nz == 1), got nz == {nz}"
            )));
        }
        if nx == 0 || ny == 0 {
            return Err(KwaversError::InvalidInput(format!(
                "Grid dimensions must be non-zero for directional filtering, got ({nx}, {ny})"
            )));
        }
        if !dx.is_finite() || dx <= 0.0 || !dy.is_finite() || dy <= 0.0 {
            return Err(KwaversError::InvalidInput(format!(
                "Grid spacings must be finite and positive, got ({dx}, {dy})"
            )));
        }
        if sensor_indices.len() != directivities.len() {
            return Err(KwaversError::InvalidInput(format!(
                "Sensor directivity count ({}) must match sensor count ({})",
                directivities.len(),
                sensor_indices.len()
            )));
        }

        let mut omni_sensors = Vec::new();
        let mut group_map: HashMap<DirectivityKey, usize> = HashMap::new();
        let mut group_specs: Vec<(SensorDirectivity, Vec<SensorSample>)> = Vec::new();

        for (row, (&(i, j, k), &profile)) in
            sensor_indices.iter().zip(directivities.iter()).enumerate()
        {
            if k != 0 || i >= nx || j >= ny {
                return Err(KwaversError::InvalidInput(format!(
                    "Sensor index ({i}, {j}, {k}) out of bounds for 2D grid ({nx}, {ny}, 1)"
                )));
            }
            if profile.is_omnidirectional() {
                omni_sensors.push((row, i, j));
            } else {
                let key = DirectivityKey::from_profile(profile);
                if let Some(&group_idx) = group_map.get(&key) {
                    group_specs[group_idx].1.push((row, i, j));
                } else {
                    let idx = group_specs.len();
                    group_map.insert(key, idx);
                    group_specs.push((profile, vec![(row, i, j)]));
                }
            }
        }

        if group_specs.is_empty() {
            return Ok(None);
        }

        let kx = fft_wavenumbers(nx, dx);
        let ky = fft_wavenumbers(ny, dy);

        let groups = group_specs
            .into_iter()
            .map(|(profile, sensors)| {
                let filter = build_2d_filter(nx, ny, &kx, &ky, profile);
                DirectivityGroup { sensors, filter }
            })
            .collect();

        let shape2d = Shape2D::new(nx, ny).map_err(|e| {
            KwaversError::InvalidInput(format!("Invalid 2D FFT shape ({nx}, {ny}): {e}"))
        })?;
        let fft = FFT_CACHE_2D.get_or_create(shape2d);

        Ok(Some(Self {
            nx,
            ny,
            fft,
            groups,
            omni_sensors,
            slice_buf: Array2::zeros([nx, ny]),
            p_hat: Array2::zeros([nx, ny]),
            filtered_hat: Array2::zeros([nx, ny]),
            filtered_p: Array2::zeros([nx, ny]),
            ifft_scratch: Array2::zeros([nx, ny]),
            sample_buf: vec![0.0; sensor_indices.len()],
        }))
    }

    /// Number of unique non-omnidirectional filter groups (each requires one
    /// 2D inverse FFT per step).
    #[must_use]
    pub fn num_groups(&self) -> usize {
        self.groups.len()
    }

    /// Number of omnidirectional sensors that bypass FFT filtering.
    #[must_use]
    pub fn num_omni_sensors(&self) -> usize {
        self.omni_sensors.len()
    }

    /// Apply directional k-space filtering to `pressure` and return the
    /// borrowed per-sensor sample slice for this time step.
    pub fn apply(&mut self, pressure: &Array3<f64>) -> &[f64] {
        debug_assert_eq!(pressure.shape(), [self.nx, self.ny, 1]);

        // Sample omnidirectional sensors directly without any FFT.
        for &(row, i, j) in &self.omni_sensors {
            self.sample_buf[row] = pressure[[i, j, 0]];
        }

        // Copy the 2D pressure plane once and compute its forward 2D FFT once.
        for i in 0..self.nx {
            for j in 0..self.ny {
                self.slice_buf[[i, j]] = pressure[[i, j, 0]];
            }
        }
        self.fft.forward_into(&self.slice_buf, &mut self.p_hat);

        // One inverse 2D FFT per unique directivity group.
        for group in &self.groups {
            if let (Some(p_hat), Some(filt), Some(out)) = (
                self.p_hat.as_slice(),
                group.filter.as_slice(),
                self.filtered_hat.as_slice_mut(),
            ) {
                for idx in 0..out.len() {
                    out[idx] = p_hat[idx] * filt[idx];
                }
            } else {
                for i in 0..self.nx {
                    for j in 0..self.ny {
                        self.filtered_hat[[i, j]] = self.p_hat[[i, j]] * group.filter[[i, j]];
                    }
                }
            }

            self.fft.inverse_into(
                &self.filtered_hat,
                &mut self.filtered_p,
                &mut self.ifft_scratch,
            );

            for &(row, i, j) in &group.sensors {
                self.sample_buf[row] = self.filtered_p[[i, j]];
            }
        }

        &self.sample_buf
    }
}

/// Standard FFT angular wavenumbers `k = 2π * f` (rad/m).
fn fft_wavenumbers(n: usize, d: f64) -> Vec<f64> {
    let dk = 2.0 * PI / (n as f64 * d);
    let half = n / 2;
    (0..n)
        .map(|i| {
            if i <= half {
                i as f64 * dk
            } else {
                (i as isize - n as isize) as f64 * dk
            }
        })
        .collect()
}

/// Build the real, even 2D k-space filter `H(kx, ky)` for one profile.
fn build_2d_filter(
    nx: usize,
    ny: usize,
    kx: &[f64],
    ky: &[f64],
    profile: SensorDirectivity,
) -> Array2<f64> {
    let mut filter = Array2::zeros([nx, ny]);
    for i in 0..nx {
        let kxi = kx[i];
        for j in 0..ny {
            let r = profile.response_at_wavevector(kxi, ky[j]);
            filter[[i, j]] = match profile.pattern() {
                DirectivityPattern::Pressure => r,
                // Keep the gradient filter strictly even (H(-k) = H(k)) so
                // real fields stay real and zero-phase after IFFT.
                DirectivityPattern::Gradient => r.abs(),
            };
        }
    }
    filter
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::quantities::{Angle, Length};
    use aequitas::systems::si::units::{Degree, Meter, Radian};

    fn rad(v: f64) -> Angle<f64> {
        Angle::from_unit::<Radian>(v)
    }

    fn deg(v: f64) -> Angle<f64> {
        Angle::from_unit::<Degree>(v)
    }

    fn m(v: f64) -> Length<f64> {
        Length::from_unit::<Meter>(v)
    }

    /// Construct a real 2D plane wave `cos(kx_mode * 2πx/Lx + ky_mode * 2πy/Ly)`.
    fn plane_wave(nx: usize, ny: usize, mx: isize, my: isize) -> Array3<f64> {
        let mut p = Array3::zeros([nx, ny, 1]);
        for i in 0..nx {
            for j in 0..ny {
                let phase = 2.0
                    * PI
                    * (mx as f64 * i as f64 / nx as f64 + my as f64 * j as f64 / ny as f64);
                p[[i, j, 0]] = phase.cos();
            }
        }
        p
    }

    #[test]
    fn pressure_broadside_is_unity() {
        let (nx, ny) = (32, 32);
        let (dx, dy) = (1e-3, 1e-3);
        let dir = SensorDirectivity::pressure(rad(0.0), m(4e-3)).unwrap();
        let sensors = vec![(0, 0, 0), (8, 5, 0)];
        let dirs = vec![dir, dir];

        let mut filter = DirectionalSensorFilter::try_new((nx, ny, 1), (dx, dy), &sensors, &dirs)
            .unwrap()
            .unwrap();
        assert_eq!(filter.num_groups(), 1);
        assert_eq!(filter.num_omni_sensors(), 0);

        // Wave propagating along +x (broadside for angle = 0).
        let p = plane_wave(nx, ny, 4, 0);
        let vals = filter.apply(&p);

        for (row, &(i, j, k)) in sensors.iter().enumerate() {
            assert!(
                (vals[row] - p[[i, j, k]]).abs() < 1e-12,
                "row {row}: expected {}, got {}",
                p[[i, j, k]],
                vals[row]
            );
        }
    }

    #[test]
    fn pressure_off_axis_null_suppressed() {
        let (nx, ny) = (32, 32);
        let (dx, dy) = (1e-3, 1e-3);
        // Mode my = 4 has wavelength lambda = (ny * dy) / 4 = 8e-3 m.
        // Element size L = lambda gives first sinc null at 90 deg (propagation along +y).
        let lambda = (ny as f64 * dy) / 4.0;
        let dir = SensorDirectivity::pressure(rad(0.0), m(lambda)).unwrap();
        let sensors = vec![(0, 0, 0), (5, 3, 0)];
        let dirs = vec![dir, dir];

        let mut filter = DirectionalSensorFilter::try_new((nx, ny, 1), (dx, dy), &sensors, &dirs)
            .unwrap()
            .unwrap();

        let p = plane_wave(nx, ny, 0, 4);
        let vals = filter.apply(&p);

        for (row, &val) in vals.iter().enumerate() {
            assert!(
                val.abs() < 1e-12,
                "row {row}: expected null suppression near 0, got {val}"
            );
        }
    }

    #[test]
    fn gradient_cosine_dipole_response() {
        let (nx, ny) = (32, 32);
        let (dx, dy) = (1e-3, 1e-3);
        let sensors = vec![(0, 0, 0), (0, 0, 0), (0, 0, 0)];
        let dirs = vec![
            SensorDirectivity::gradient(deg(0.0)).unwrap(),
            SensorDirectivity::gradient(deg(60.0)).unwrap(),
            SensorDirectivity::gradient(deg(90.0)).unwrap(),
        ];

        let mut filter = DirectionalSensorFilter::try_new((nx, ny, 1), (dx, dy), &sensors, &dirs)
            .unwrap()
            .unwrap();
        assert_eq!(filter.num_groups(), 3);

        // Plane wave along +x with amplitude 1.0 at (0, 0, 0).
        let p = plane_wave(nx, ny, 3, 0);
        let vals = filter.apply(&p);

        assert!((vals[0] - 1.0).abs() < 1e-12, "broadside: got {}", vals[0]);
        assert!((vals[1] - 0.5).abs() < 1e-12, "60 deg: got {}", vals[1]);
        assert!(vals[2].abs() < 1e-12, "grazing 90 deg: got {}", vals[2]);
    }

    #[test]
    fn gradient_backside_and_oblique_angles() {
        let (nx, ny) = (32, 32);
        let (dx, dy) = (1e-3, 1e-3);
        let sensors = vec![(0, 0, 0), (0, 0, 0)];
        let dirs = vec![
            SensorDirectivity::gradient(deg(180.0)).unwrap(),
            SensorDirectivity::gradient(deg(45.0)).unwrap(),
        ];

        let mut filter = DirectionalSensorFilter::try_new((nx, ny, 1), (dx, dy), &sensors, &dirs)
            .unwrap()
            .unwrap();

        let p = plane_wave(nx, ny, 3, 0);
        let vals = filter.apply(&p);

        assert!(
            (vals[0] - 1.0).abs() < 1e-12,
            "180 deg even dipole: got {}",
            vals[0]
        );
        assert!(
            (vals[1] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12,
            "45 deg: got {}",
            vals[1]
        );
    }

    #[test]
    fn grouping_merges_shared_profiles_and_skips_omni() {
        let (nx, ny) = (16, 16);
        let (dx, dy) = (1e-3, 1e-3);
        let p0 = SensorDirectivity::pressure(deg(0.0), m(2e-3)).unwrap();
        let p0_neg_zero = SensorDirectivity::pressure(rad(-0.0), m(2e-3)).unwrap();
        let omni = SensorDirectivity::omnidirectional();
        let g1 = SensorDirectivity::gradient(deg(30.0)).unwrap();

        let sensors = vec![(1, 1, 0), (2, 2, 0), (3, 3, 0), (4, 4, 0), (5, 5, 0)];
        let dirs = vec![p0, omni, p0_neg_zero, g1, g1];

        let mut filter = DirectionalSensorFilter::try_new((nx, ny, 1), (dx, dy), &sensors, &dirs)
            .unwrap()
            .unwrap();
        assert_eq!(filter.num_groups(), 2);
        assert_eq!(filter.num_omni_sensors(), 1);

        let p = plane_wave(nx, ny, 2, 1);
        let vals = filter.apply(&p);
        assert!((vals[1] - p[[2, 2, 0]]).abs() < 1e-15);
    }

    #[test]
    fn all_omnidirectional_returns_none() {
        let omni = SensorDirectivity::omnidirectional();
        let result = DirectionalSensorFilter::try_new(
            (16, 16, 1),
            (1e-3, 1e-3),
            &[(0, 0, 0), (1, 1, 0)],
            &[omni, omni],
        )
        .unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn rejects_3d_grid_and_mismatched_lengths() {
        let dir = SensorDirectivity::gradient(rad(0.0)).unwrap();
        assert!(
            DirectionalSensorFilter::try_new((16, 16, 4), (1e-3, 1e-3), &[(0, 0, 0)], &[dir],)
                .is_err()
        );

        assert!(DirectionalSensorFilter::try_new(
            (16, 16, 1),
            (1e-3, 1e-3),
            &[(0, 0, 0), (1, 1, 0)],
            &[dir],
        )
        .is_err());
    }

    #[test]
    fn non_square_anisotropic_grid_matches_analytic_response() {
        let (nx, ny) = (32, 48);
        let (dx, dy) = (1.0e-3, 1.5e-3);
        let sensors = vec![(0, 0, 0), (0, 0, 0), (0, 0, 0)];
        // Mode (mx=2, my=3): kx = 2*2π/(32*1e-3), ky = 3*2π/(48*1.5e-3)
        let kx = 2.0 * 2.0 * PI / (nx as f64 * dx);
        let ky = 3.0 * 2.0 * PI / (ny as f64 * dy);
        let theta = ky.atan2(kx);

        let dirs = vec![
            SensorDirectivity::gradient(rad(theta)).unwrap(),
            SensorDirectivity::gradient(rad(theta + std::f64::consts::FRAC_PI_2)).unwrap(),
            SensorDirectivity::pressure(rad(theta), m(5e-3)).unwrap(),
        ];

        let mut filter = DirectionalSensorFilter::try_new((nx, ny, 1), (dx, dy), &sensors, &dirs)
            .unwrap()
            .unwrap();
        let p = plane_wave(nx, ny, 2, 3);
        let vals = filter.apply(&p);

        assert!((vals[0] - 1.0).abs() < 1e-12, "broadside grad: {}", vals[0]);
        assert!(vals[1].abs() < 1e-12, "orthogonal grad: {}", vals[1]);
        assert!(
            (vals[2] - 1.0).abs() < 1e-12,
            "broadside press: {}",
            vals[2]
        );
    }

    fn make_2d_pstd_solver(
        kspace_method: crate::forward::pstd::config::KSpaceMethod,
        nt: usize,
        sensor_points: &[(usize, usize, usize)],
    ) -> crate::forward::pstd::PSTDSolver {
        use crate::forward::pstd::config::{BoundaryConfig, PSTDConfig};
        use crate::forward::pstd::PSTDSolver;
        use crate::interface::Solver;
        use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
        use kwavers_grid::Grid;
        use kwavers_medium::HomogeneousMedium;
        use kwavers_receiver::grid_sampling::{GridPoint, GridSensorSet};
        use kwavers_source::GridSource;

        let (nx, ny, nz) = (24, 24, 1);
        let grid = Grid::new(nx, ny, nz, 1e-3, 1e-3, 1e-3).unwrap();
        let medium = HomogeneousMedium::new(
            DENSITY_WATER_NOMINAL,
            SOUND_SPEED_WATER_SIM,
            0.0,
            0.0,
            &grid,
        );
        // Pure +x/-x plane wave (ky = 0 everywhere) on a periodic grid so a
        // 90°-oriented gradient sensor must suppress it to numerical zero.
        let mut p0 = Array3::zeros([nx, ny, nz]);
        for i in 0..nx {
            let val = 1.0e5 * (2.0 * PI * 2.0 * i as f64 / nx as f64).cos();
            for j in 0..ny {
                p0[[i, j, 0]] = val;
            }
        }
        let mut source = GridSource::new_empty();
        source.p0 = Some(p0);
        let config = PSTDConfig {
            nt,
            dt: 1.0e-7,
            kspace_method,
            boundary: BoundaryConfig::None,
            ..PSTDConfig::default()
        };
        let mut solver = PSTDSolver::new(config, grid, &medium, source).unwrap();
        if !sensor_points.is_empty() {
            let points = sensor_points
                .iter()
                .map(|&(i, j, k)| GridPoint::new(i, j, k))
                .collect();
            let set = GridSensorSet::from_points(points);
            solver.add_sensor(&set).unwrap();
        }
        solver
    }

    #[test]
    fn pstd_solver_first_order_directivity_filters_and_clears() {
        use crate::forward::pstd::config::KSpaceMethod;
        use crate::interface::Solver;
        use kwavers_receiver::grid_sampling::{GridPoint, GridSensorSet};

        let sensors = [(16, 12, 0), (16, 12, 0), (16, 12, 0)];
        let nt = 8;

        // Baseline unfiltered run.
        let mut baseline = make_2d_pstd_solver(KSpaceMethod::KSpaceFirstOrder, nt, &sensors);
        baseline.run(nt).unwrap();
        let p_base = baseline.recorded_sensor_pressure().unwrap();

        // Filtered run with mixed omni, pressure, and gradient directivities.
        let mut solver = make_2d_pstd_solver(KSpaceMethod::KSpaceFirstOrder, nt, &sensors);
        let dirs = [
            SensorDirectivity::omnidirectional(),
            SensorDirectivity::pressure(deg(90.0), m(6e-3)).unwrap(),
            SensorDirectivity::gradient(deg(90.0)).unwrap(),
        ];
        solver.set_sensor_directivity(&dirs).unwrap();

        // Adding sensors while directivity is configured must be rejected.
        let extra = GridSensorSet::from_points(vec![GridPoint::new(10, 10, 0)]);
        assert!(solver.add_sensor(&extra).is_err());

        // Clearing then re-configuring before recording starts is allowed.
        solver.clear_sensor_directivity();
        solver.set_sensor_directivity(&dirs).unwrap();

        solver.run(nt).unwrap();
        let p_dir = solver.recorded_sensor_pressure().unwrap();
        assert_eq!(p_dir.shape(), p_base.shape());

        // Omnidirectional row must match the unfiltered baseline exactly.
        for t in 0..p_base.shape()[1] {
            assert!(
                (p_dir[[0, t]] - p_base[[0, t]]).abs() < 1e-12,
                "omni mismatch at t={t}: {} vs {}",
                p_dir[[0, t]],
                p_base[[0, t]]
            );
        }

        // For a pure x-propagating plane wave (ky = 0), a 90°-oriented gradient
        // sensor must suppress the recorded signal to numerical zero.
        let max_base: f64 = (0..p_base.shape()[1])
            .map(|t| p_base[[2, t]].abs())
            .fold(0.0, f64::max);
        let max_grad: f64 = (0..p_dir.shape()[1])
            .map(|t| p_dir[[2, t]].abs())
            .fold(0.0, f64::max);
        assert!(max_base > 0.0, "baseline wave should reach sensor");
        assert!(
            max_grad < max_base * 1e-6,
            "expected off-axis gradient suppression: max_grad={max_grad}, max_base={max_base}"
        );

        // Changing directivity after recording starts must be rejected.
        assert!(solver.set_sensor_directivity(&dirs).is_err());
    }

    #[test]
    fn pstd_solver_second_order_directivity_steps_cleanly() {
        use crate::forward::pstd::config::KSpaceMethod;
        use crate::interface::Solver;

        let sensors = [(16, 12, 0), (16, 12, 0)];
        let nt = 6;
        let mut solver = make_2d_pstd_solver(KSpaceMethod::KSpaceSecondOrder, nt, &sensors);
        let dirs = [
            SensorDirectivity::omnidirectional(),
            SensorDirectivity::gradient(deg(90.0)).unwrap(),
        ];
        solver.set_sensor_directivity(&dirs).unwrap();
        solver.run(nt).unwrap();
        let p = solver.recorded_sensor_pressure().unwrap();
        assert_eq!(p.shape()[0], 2);
        assert!(p.shape()[1] > 0);
        assert!(p.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn pstd_solver_rejects_3d_directivity_and_mismatched_lengths() {
        use crate::forward::pstd::config::PSTDConfig;
        use crate::forward::pstd::PSTDSolver;
        use crate::interface::Solver;
        use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
        use kwavers_grid::Grid;
        use kwavers_medium::HomogeneousMedium;
        use kwavers_receiver::grid_sampling::{GridPoint, GridSensorSet};
        use kwavers_source::GridSource;

        let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
        let medium = HomogeneousMedium::new(
            DENSITY_WATER_NOMINAL,
            SOUND_SPEED_WATER_SIM,
            0.0,
            0.0,
            &grid,
        );
        let config = PSTDConfig {
            nt: 2,
            ..PSTDConfig::default()
        };
        let mut solver3d = PSTDSolver::new(config, grid, &medium, GridSource::new_empty()).unwrap();
        let set = GridSensorSet::from_points(vec![GridPoint::new(2, 2, 2)]);
        solver3d.add_sensor(&set).unwrap();
        assert!(solver3d
            .set_sensor_directivity(&[SensorDirectivity::gradient(rad(0.0)).unwrap()])
            .is_err());

        // Mismatched length on 2D solver.
        let mut solver2d = make_2d_pstd_solver(
            crate::forward::pstd::config::KSpaceMethod::KSpaceFirstOrder,
            2,
            &[(4, 4, 0), (5, 5, 0)],
        );
        assert!(solver2d
            .set_sensor_directivity(&[SensorDirectivity::gradient(rad(0.0)).unwrap()])
            .is_err());
    }

    #[test]
    fn pstd_solver_stats_only_skips_directivity_fft() {
        use crate::forward::pstd::config::KSpaceMethod;
        use crate::interface::Solver;
        use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};
        use kwavers_receiver::recorder::simple::SensorRecorder;

        let sensors = [(16, 12, 0)];
        let nt = 4;
        let mut solver = make_2d_pstd_solver(KSpaceMethod::KSpaceFirstOrder, nt, &sensors);
        let mut mask = Array3::from_elem([24, 24, 1], false);
        mask[[16, 12, 0]] = true;
        let spec = SensorRecordSpec::from_fields(&[SensorRecordField::PressureMax]);
        solver.sensor_recorder =
            SensorRecorder::with_spec(Some(&mask), (24, 24, 1), nt, spec).unwrap();
        assert!(!solver.sensor_recorder.will_record_pressure());
        solver
            .set_sensor_directivity(&[SensorDirectivity::gradient(deg(90.0)).unwrap()])
            .unwrap();
        solver.run(nt).unwrap();
        assert!(solver.sensor_recorder.recorded_sample_count() > 0);
        assert!(solver.sensor_recorder.extract_p_max().is_some());
    }
}
