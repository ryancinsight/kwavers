//! Shared time-of-flight forward operator for model-based (kwavers#1450) and
//! algebraic SIRT/ART/OSEM (kwavers#1452) photoacoustic reconstruction.
//!
//! # Model
//! In a homogeneous lossless medium an initial pressure `p₀` radiates
//! `p(r_s, t) = (1/c²) ∂g/∂t` with the spherical projection
//! `g(r_s, t) = ∫ p₀(r) δ(t − |r − r_s|/c) / (4π|r − r_s|) dV`
//! (Poisson solution; Xu & Wang 2005, Phys. Rev. E 71, 016706, Eq. 2).
//! The time-integrated record `c² ∫₀ᵗ p dt'` therefore equals `g`, which is
//! linear and non-negative in `p₀`; that is the system `y = A x` solved here.
//!
//! # Discretization
//! Voxels sit at `Grid::indices_to_coordinates` (origin and physical spacing
//! included) with volume `ΔV = dx·dy·dz`. `δ(t − τ)` is sampled with the
//! linear hat kernel `f_s·Λ(u − i)` at `u = τ·f_s` (sample 0 at `t = 0`), the adjoint of the
//! linear interpolation with which universal back-projection (`ubp.rs`) reads
//! a trace at the same arrival, so `Aᵀ` with unit amplitude is that
//! back-projection. Rows are time-major, `row = t·n_sensors + s`, matching a
//! C-ordered `[n_time, n_sensors]` record; columns follow the C order of the
//! `[nx, ny, nz]` volume.

use kwavers_core::constants::numerical::FOUR_PI;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use std::borrow::Cow;

use leto::{Array1, Array2, Array3, ArrayView2};
use leto_ops::CsrMatrix;

use super::super::ubp::TraceLayout;

fn invalid(message: &str) -> KwaversError {
    KwaversError::InvalidInput(format!("photoacoustic time-of-flight model: {message}"))
}

/// Shared row-compressed arrival operator. Row order is time-major; every
/// row has strictly increasing voxel indices. No transpose or normal matrix
/// is stored.
#[derive(Clone, Debug)]
pub(crate) struct SparseTof {
    matrix: CsrMatrix<f64>,
}

impl SparseTof {
    pub fn into_csr(self) -> CsrMatrix<f64> {
        self.matrix
    }

    pub fn shape(&self) -> [usize; 2] {
        let (m, n) = self.matrix.shape();
        [m, n]
    }

    pub fn nnz(&self) -> usize {
        self.matrix.nnz()
    }

    /// `|A|`, the same pattern with absolute values. The physical
    /// spherical projector is nonnegative, so it is borrowed without a copy;
    /// only a signed operator is copied once.
    pub fn magnitudes(&self) -> Cow<'_, Self> {
        let (values, _, _) = self.matrix.as_parts();
        if values.iter().all(|value| value.is_sign_positive()) {
            return Cow::Borrowed(self);
        }
        let mut magnitudes = self.clone();
        for value in magnitudes.matrix.values_mut() {
            *value = value.abs();
        }
        Cow::Owned(magnitudes)
    }

    pub fn row(&self, row: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let (values, columns, offsets) = self.matrix.as_parts();
        let range = offsets[row]..offsets[row + 1];
        columns[range.clone()]
            .iter()
            .copied()
            .zip(values[range].iter().copied())
    }

    pub fn forward(&self, x: &Array1<f64>, y: &mut Array1<f64>) {
        leto_ops::spmv_into(
            &self.matrix,
            &x.view(),
            y.as_slice_mut().expect("contiguous PA output"),
        )
        .expect("invariant: sparse PA forward dimensions conform");
    }

    /// Adjoint scatter over the same CSR entries, without allocating Aᵀ.
    pub fn transpose(&self, y: &Array1<f64>, x: &mut Array1<f64>) {
        assert_eq!([y.len(), x.len()], self.shape());
        for value in x.iter_mut() {
            *value = 0.0;
        }
        for (r, &value) in y.iter().enumerate() {
            for (v, a) in self.row(r) {
                x[v] += a * value;
            }
        }
    }

    /// Test fixture: the CSR form of an explicit matrix, keeping only its
    /// nonzero entries, so that arbitrary signed systems exercise the
    /// production sparse solvers.
    #[cfg(test)]
    pub fn from_dense(dense: &Array2<f64>) -> Self {
        let [rows, columns] = dense.shape();
        let (mut values, mut indices, mut offsets) = (Vec::new(), Vec::new(), vec![0]);
        for r in 0..rows {
            for c in 0..columns {
                if dense[[r, c]] != 0.0 {
                    values.push(dense[[r, c]]);
                    indices.push(c);
                }
            }
            offsets.push(values.len());
        }
        let matrix = CsrMatrix::from_parts(values, indices, offsets, rows, columns)
            .expect("test fixture: valid CSR");
        SparseTof { matrix }
    }

    /// Only for the explicitly bounded direct-SVD path and small references.
    pub fn to_dense(&self) -> Array2<f64> {
        let [m, n] = self.shape();
        let mut dense = Array2::zeros([m, n]);
        for r in 0..m {
            for (v, a) in self.row(r) {
                dense[[r, v]] = a;
            }
        }
        dense
    }
}

fn allocate<T: Clone>(len: usize, value: T) -> KwaversResult<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| invalid("sparse allocation failed"))?;
    out.resize(len, value);
    Ok(out)
}

/// Sensor geometry and sampling of a time-resolved photoacoustic record.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TimeOfFlight<'a> {
    pub grid: &'a Grid,
    pub sensors: &'a [[f64; 3]],
    pub sound_speed: f64,
    pub sampling_frequency: f64,
    pub n_time: usize,
}

impl TimeOfFlight<'_> {
    fn validate(&self) -> KwaversResult<()> {
        let (c, fs) = (self.sound_speed, self.sampling_frequency);
        if !(c.is_finite() && c > 0.0 && fs.is_finite() && fs > 0.0) {
            return Err(invalid(
                "sound speed and sampling frequency must be positive",
            ));
        }
        if self.sensors.is_empty() || self.n_time < 2 {
            return Err(invalid("needs a sensor and at least two time samples"));
        }
        if self.sensors.iter().flatten().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite sensor position"));
        }
        if self.grid.checked_size().is_none_or(|n| n == 0)
            || self.grid.origin.iter().any(|x| !x.is_finite())
            || [
                self.grid.spacing().0,
                self.grid.spacing().1,
                self.grid.spacing().2,
            ]
            .iter()
            .any(|&x| !x.is_finite() || x <= 0.0)
        {
            return Err(invalid("invalid reconstruction grid"));
        }
        Ok(())
    }

    /// Visit each nonzero in increasing voxel order. Arrivals beyond the
    /// record contribute nothing; exact zeros are omitted.
    fn arrivals(
        &self,
        n_voxels: usize,
        amplitude: &impl Fn(f64) -> f64,
        mut visit: impl FnMut(usize, usize, f64) -> KwaversResult<()>,
    ) -> KwaversResult<()> {
        let (_, ny, nz) = self.grid.dimensions();
        let n_sensors = self.sensors.len();
        let last = (self.n_time - 1) as f64;
        let samples_per_metre = self.sampling_frequency / self.sound_speed;
        if !samples_per_metre.is_finite() || samples_per_metre <= 0.0 {
            return Err(invalid("unrepresentable samples per metre"));
        }
        for v in 0..n_voxels {
            let (x, y, z) = self
                .grid
                .indices_to_coordinates(v / (ny * nz), (v / nz) % ny, v % nz);
            for (s, p) in self.sensors.iter().enumerate() {
                let (rx, ry, rz) = (x - p[0], y - p[1], z - p[2]);
                let distance = rz.mul_add(rz, rx.mul_add(rx, ry * ry)).sqrt();
                let u = distance * samples_per_metre;
                let weight = amplitude(distance);
                if !(u.is_finite() && weight.is_finite()) {
                    return Err(invalid("nonfinite arrival or amplitude"));
                }
                if u > last {
                    continue;
                }
                let lo = (u.floor() as usize).min(self.n_time - 2);
                let f = u - lo as f64;
                for (t, a) in [(lo, weight * (1.0 - f)), (lo + 1, weight * f)] {
                    if a != 0.0 {
                        visit(t * n_sensors + s, v, a)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Assemble the sampled hat-kernel operator in CSR. A counting pass
    /// determines exact row sizes; a second pass fills sorted rows directly.
    /// Storage is O(rows + nnz), nnz ≤ 2·sensors·voxels.
    ///
    /// # Errors
    /// Invalid geometry or sampling, size overflow, nonfinite arithmetic,
    /// or failed sparse allocation.
    pub fn assemble(&self, amplitude: impl Fn(f64) -> f64) -> KwaversResult<SparseTof> {
        self.validate()?;
        let n_voxels = self
            .grid
            .checked_size()
            .ok_or_else(|| invalid("grid size"))?;
        let rows = self
            .sensors
            .len()
            .checked_mul(self.n_time)
            .ok_or_else(|| invalid("row count overflow"))?;
        let offset_len = rows
            .checked_add(1)
            .ok_or_else(|| invalid("row offset count overflow"))?;
        let mut offsets = allocate(offset_len, 0_usize)?;
        self.arrivals(n_voxels, &amplitude, |r, _, _| {
            offsets[r + 1] = offsets[r + 1]
                .checked_add(1)
                .ok_or_else(|| invalid("row size overflow"))?;
            Ok(())
        })?;
        for r in 0..rows {
            offsets[r + 1] = offsets[r + 1]
                .checked_add(offsets[r])
                .ok_or_else(|| invalid("nonzero count overflow"))?;
        }
        let nnz = offsets[rows];
        let mut columns = allocate(nnz, 0_usize)?;
        let mut values = allocate(nnz, 0.0)?;
        let mut cursor = allocate(rows, 0_usize)?;
        cursor.copy_from_slice(&offsets[..rows]);
        self.arrivals(n_voxels, &amplitude, |r, v, a| {
            let i = cursor[r];
            if i >= offsets[r + 1] {
                return Err(invalid("amplitude changed between assembly passes"));
            }
            columns[i] = v;
            values[i] = a;
            cursor[r] += 1;
            Ok(())
        })?;
        if cursor.as_slice() != &offsets[1..] {
            return Err(invalid("amplitude changed between assembly passes"));
        }
        let matrix = CsrMatrix::from_parts(values, columns, offsets, rows, n_voxels)
            .map_err(|e| invalid(&format!("CSR assembly: {e}")))?;
        Ok(SparseTof { matrix })
    }

    /// Spherical-projection model: amplitude `ΔV·f_s / (4π·R)`, with `R`
    /// floored at the radius of a sphere of volume `ΔV` so a voxel at a
    /// sensor stays finite.
    ///
    /// # Errors
    /// As [`Self::assemble`].
    pub fn spherical_projection(&self) -> KwaversResult<SparseTof> {
        let (dx, dy, dz) = self.grid.spacing();
        let volume = dx * dy * dz;
        let floor = (3.0 * volume / FOUR_PI).cbrt();
        let scale = volume * self.sampling_frequency / FOUR_PI;
        if [volume, floor, scale]
            .iter()
            .any(|&x| !x.is_finite() || x <= 0.0)
        {
            return Err(invalid("unrepresentable spherical-projection amplitude"));
        }
        self.assemble(|distance| scale / distance.max(floor))
    }

    /// Time-integrated record `g = c² ∫₀ᵗ p dt'` (cumulative trapezoid, `g = 0`
    /// at the first sample), flattened in the row order of [`Self::assemble`].
    /// The record must start before any arrival, as a pulsed acquisition does.
    ///
    /// # Errors
    /// A record whose shape does not match the sensors and `n_time`, or a
    /// nonfinite sample.
    pub fn integrated_record(
        &self,
        data: ArrayView2<f64>,
        layout: TraceLayout,
    ) -> KwaversResult<Array1<f64>> {
        self.validate()?;
        let n_sensors = self.sensors.len();
        let expected = match layout {
            TraceLayout::TimeSensor => [self.n_time, n_sensors],
            TraceLayout::SensorTime => [n_sensors, self.n_time],
        };
        if data.shape() != expected {
            return Err(invalid("record shape does not match sensors and samples"));
        }
        let sample = |t: usize, s: usize| match layout {
            TraceLayout::TimeSensor => data[[t, s]],
            TraceLayout::SensorTime => data[[s, t]],
        };
        let half_step = 0.5 * self.sound_speed * self.sound_speed / self.sampling_frequency;
        if !half_step.is_finite() || half_step <= 0.0 {
            return Err(invalid("unrepresentable pressure integration scale"));
        }
        let len = n_sensors
            .checked_mul(self.n_time)
            .ok_or_else(|| invalid("row count overflow"))?;
        let mut g = Array1::from_shape_vec([len], allocate(len, 0.0)?)
            .map_err(|_| invalid("record allocation shape"))?;
        for s in 0..n_sensors {
            let mut acc = 0.0;
            for t in 1..self.n_time {
                acc += half_step * (sample(t - 1, s) + sample(t, s));
                if !acc.is_finite() {
                    return Err(invalid("nonfinite pressure sample"));
                }
                g[t * n_sensors + s] = acc;
            }
        }
        Ok(g)
    }

    /// The linear problem `(A, g)` for a pressure record in `layout`.
    ///
    /// # Errors
    /// As [`Self::spherical_projection`] and [`Self::integrated_record`].
    pub fn linear_problem(
        &self,
        data: ArrayView2<f64>,
        layout: TraceLayout,
    ) -> KwaversResult<(SparseTof, Array1<f64>)> {
        let g = self.integrated_record(data, layout)?;
        Ok((self.spherical_projection()?, g))
    }
}

/// Record length (samples) of a pressure record in `layout`.
pub(crate) fn record_length(data: ArrayView2<f64>, layout: TraceLayout) -> usize {
    match layout {
        TraceLayout::TimeSensor => data.shape()[0],
        TraceLayout::SensorTime => data.shape()[1],
    }
}

/// Reshape voxel values in model column order into the `[nx, ny, nz]` volume.
///
/// # Errors
/// A value count that differs from the grid size.
pub(crate) fn volume_from_voxels(grid: &Grid, values: &Array1<f64>) -> KwaversResult<Array3<f64>> {
    let (nx, ny, nz) = grid.dimensions();
    Array3::from_shape_vec([nx, ny, nz], values.iter().copied().collect())
        .map_err(|_| invalid("solution length does not match the grid"))
}

#[cfg(test)]
#[path = "tests_time_of_flight.rs"]
mod tests;
