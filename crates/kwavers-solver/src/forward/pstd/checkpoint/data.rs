//! `PSTDCheckpoint` struct, serialisation, and IO helpers.
//!
//! # Binary format (little-endian throughout)
//!
//! ```text
//! Offset | Size | Type     | Field
//! -------|------|----------|----------------------------------------------
//! 0      |    4 | [u8; 4]  | Magic: b"KWCP"
//! 4      |    4 | u32      | Format version: 1
//! 8      |    8 | u64      | nx
//! 16     |    8 | u64      | ny
//! 24     |    8 | u64      | nz
//! 32     |    8 | u64      | time_step_index (steps completed)
//! 40     |    8 | u64      | total_steps (config.nt)
//! 48     |    8 | f64      | dt
//! 56     |    1 | u8       | has_sensor_data (0 or 1)
//!
//! [if has_sensor_data == 1]
//! 57     |    8 | u64      | n_sensors
//! 65     |    8 | u64      | n_recorded  (== next_step)
//! 73     |    8 | u64      | expected_steps (config.nt, or config.nt + 1 for legacy checkpoints)
//! 81     |    8*n_sensors*n_recorded | f64[] | pressure[sensor, step] row-major
//!
//! [after sensor block or at byte 57]
//! ...    |    8*nx*ny*nz | f64[] | p   (C-order)
//! ...    |    8*nx*ny*nz | f64[] | ux
//! ...    |    8*nx*ny*nz | f64[] | uy
//! ...    |    8*nx*ny*nz | f64[] | uz
//! ...    |    8*nx*ny*nz | f64[] | rhox
//! ...    |    8*nx*ny*nz | f64[] | rhoy
//! ...    |    8*nx*ny*nz | f64[] | rhoz
//! ...    |    1 | u8       | has_previous (0 or 1). Absent on files written
//!        |      |          | before the second-order pressure level was stored;
//!        |      |          | a missing byte means no previous pressure.
//! [if has_previous == 1]
//! ...    |    8*nx*ny*nz | f64[] | pⁿ⁻¹ of `KSpaceLeapfrog`
//! ...    |    8 | u64      | sensor_record_start_skip. Absent on files written
//!        |      |          | before `record_start_index` was persisted; missing
//!        |      |          | bytes mean `0`.
//! ...    |    1 | u8       | has_accumulators (0 or 1). Absent on files written
//!        |      |          | before running stats/intensity accumulators were
//!        |      |          | persisted; missing byte means `None`.
//! [if has_accumulators == 1]
//! ...    |  ... | ...      | optional pressure_stats (4x Array3 + u64 count),
//!        |      |          | ux/uy/uz_stats (each 3x Array3 + u64 count),
//!        |      |          | ix/iy/iz_sum (each u64 len + f64[len]), each gated
//!        |      |          | by a 1-byte presence flag (0 or 1).
//! ...    |    1 | u8       | has_sensor_cursor (0 or 1). Absent on files written
//!        |      |          | before `sensor_next_step` was persisted independently
//!        |      |          | of pressure time series; missing byte leaves cursor
//!        |      |          | derived from `has_sensor_data`.
//! [if has_sensor_cursor == 1]
//! ...    |    8 | u64      | sensor_next_step
//! ...    |    8 | u64      | sensor_expected_steps
//!
//! [after sensor cursor block (always written by current format)]
//! ...    |    1 | u8       | has_time_series (0 or 1). Absent on files written
//!        |      |          | before velocity/intensity time series were persisted;
//!        |      |          | missing byte means `None` (legacy EOF).
//! [if has_time_series == 1]
//! ...    |  ... | ...      | ux_data, uy_data, uz_data, ix_data, iy_data, iz_data,
//!        |      |          | each gated by a 1-byte presence flag (0 or 1), then
//!        |      |          | u64 n_sensors, u64 n_recorded, f64[n_sensors*n_recorded].
//! ```
//!
//! # Invariants
//! - Grid dimensions in the checkpoint must match the solver that loads it.
//! - `dt` must match to within 1e-20 (bit-exact continuation).
//! - `n_recorded == next_step`: no gaps in the sensor time series.
//! - Field arrays are in C (row-major) order, matching ndarray's default layout.

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_receiver::recorder::pressure_statistics::PressureFieldStatistics;
use kwavers_receiver::recorder::simple::{
    RecorderAccumulatorsCheckpoint, RecorderTimeSeriesCheckpoint,
};
use kwavers_receiver::recorder::velocity_statistics::VelocityComponentStats;
use leto::Array3 as LetoArray3;
use leto::{Array1, Array2, Array3};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Magic bytes identifying a PSTD checkpoint file.
pub(crate) const MAGIC: [u8; 4] = *b"KWCP";
/// Binary format version — increment on incompatible layout changes.
pub(crate) const FORMAT_VERSION: u32 = 1;

/// Complete mutable state required to resume a PSTD simulation bit-exactly.
///
/// The 7 primary acoustic field arrays, the current step counter, and any
/// partial sensor time series accumulated before the checkpoint are sufficient
/// to continue from an arbitrary point in the time loop.  All precomputed
/// spectral operators (kappa, shift operators, absorption kernels) are
/// deterministically rederived from the grid and `PSTDConfig` at construction
/// time and therefore need not be saved.
#[derive(Debug)]
pub struct PSTDCheckpoint {
    /// Grid x-dimension (voxels).
    pub nx: usize,
    /// Grid y-dimension (voxels).
    pub ny: usize,
    /// Grid z-dimension (voxels).
    pub nz: usize,
    /// Number of time steps already completed when the checkpoint was taken.
    pub time_step_index: usize,
    /// Total simulation steps (`config.nt`).
    pub total_steps: usize,
    /// Time step size (s).
    pub dt: f64,
    pub p: LetoArray3<f64>,
    pub ux: LetoArray3<f64>,
    pub uy: LetoArray3<f64>,
    pub uz: LetoArray3<f64>,
    pub rhox: Array3<f64>,
    pub rhoy: Array3<f64>,
    pub rhoz: Array3<f64>,
    /// Sensor pressure time series recorded so far, shape `(n_sensors, n_recorded)`.
    /// `n_recorded == sensor_next_step`. `None` when no sensor mask is active.
    pub sensor_data: Option<Array2<f64>>,
    /// `pⁿ⁻¹` of a second-order leapfrog. `None` for first-order checkpoints
    /// and for a second-order run that has not taken a step.
    pub previous: Option<LetoArray3<f64>>,
    /// Number of recorder columns already written (`SensorRecorder::next_step`).
    pub sensor_next_step: usize,
    /// Total recorder capacity (`config.nt`, or `config.nt + 1` for legacy checkpoints).
    pub sensor_expected_steps: usize,
    /// Leading time steps skipped before statistics accumulation
    /// (`sensor.record_start_index.saturating_sub(1)`).
    pub sensor_record_start_skip: usize,
    /// Optional running pressure/velocity statistics and intensity-sum accumulators.
    /// `None` for checkpoints saved without stats/intensity modes or by older writers.
    pub recorder_accumulators: Option<RecorderAccumulatorsCheckpoint>,
    /// Optional velocity and intensity time-series buffers recorded so far,
    /// each with shape `(n_sensors, sensor_next_step)`.
    /// `None` for checkpoints saved without velocity/intensity time-series modes
    /// or by older writers.
    pub recorder_time_series: Option<RecorderTimeSeriesCheckpoint>,
    /// Whether the trailing `has_time_series` section byte was present in the
    /// checkpoint file (`false` only on legacy pre-Wave-6 checkpoints that hit EOF).
    /// Distinguishes an explicit "no velocity/intensity time series" checkpoint
    /// (`true`, `recorder_time_series == None`) from a legacy file so mismatched
    /// resume configurations are strictly rejected without breaking legacy loads.
    pub time_series_section_present: bool,
}

impl PSTDCheckpoint {
    /// Serialize to a binary file at `path`.
    ///
    /// Prefer [`Self::save_borrowed`] in hot paths — it writes directly from borrowed
    /// field slices without cloning the arrays into a `PSTDCheckpoint` struct first.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn save(&self, path: &Path) -> KwaversResult<()> {
        Self::save_borrowed(
            path,
            self.nx,
            self.ny,
            self.nz,
            self.time_step_index,
            self.total_steps,
            self.dt,
            &self.p,
            &self.ux,
            &self.uy,
            &self.uz,
            &self.rhox,
            &self.rhoy,
            &self.rhoz,
            self.sensor_data.as_ref(),
            self.sensor_next_step,
            self.sensor_expected_steps,
            self.sensor_record_start_skip,
            self.previous.as_ref(),
            self.recorder_accumulators.as_ref(),
            self.recorder_time_series.as_ref(),
        )
    }

    /// Serialize directly from borrowed field references — zero-clone path.
    ///
    /// Writes the KWCP binary header and 7 acoustic field arrays without
    /// allocating intermediate `Array3<f64>` copies.  Accepts all fields as
    /// borrowed references so the caller (e.g. `PSTDSolver::run_to_checkpoint`)
    /// can pass `&self.fields.p`, `&self.fields.ux`, etc. directly.
    ///
    /// # Memory savings
    /// For a 256³ grid, this avoids 7 × 256³ × 8 = 896 MiB of intermediate
    /// allocations and copies per checkpoint vs. the struct-based `save()` path.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    #[allow(clippy::too_many_arguments)]
    pub fn save_borrowed(
        path: &Path,
        nx: usize,
        ny: usize,
        nz: usize,
        time_step_index: usize,
        total_steps: usize,
        dt: f64,
        p: &LetoArray3<f64>,
        ux: &LetoArray3<f64>,
        uy: &LetoArray3<f64>,
        uz: &LetoArray3<f64>,
        rhox: &Array3<f64>,
        rhoy: &Array3<f64>,
        rhoz: &Array3<f64>,
        sensor_data: Option<&Array2<f64>>,
        sensor_next_step: usize,
        sensor_expected_steps: usize,
        sensor_record_start_skip: usize,
        previous: Option<&LetoArray3<f64>>,
        recorder_accumulators: Option<&RecorderAccumulatorsCheckpoint>,
        recorder_time_series: Option<&RecorderTimeSeriesCheckpoint>,
    ) -> KwaversResult<()> {
        let file = std::fs::File::create(path)?;
        let mut w = BufWriter::new(file);

        w.write_all(&MAGIC)?;
        w.write_all(&FORMAT_VERSION.to_le_bytes())?;
        w.write_all(&(nx as u64).to_le_bytes())?;
        w.write_all(&(ny as u64).to_le_bytes())?;
        w.write_all(&(nz as u64).to_le_bytes())?;
        w.write_all(&(time_step_index as u64).to_le_bytes())?;
        w.write_all(&(total_steps as u64).to_le_bytes())?;
        w.write_all(&dt.to_le_bytes())?;

        match sensor_data {
            None => {
                w.write_all(&[0u8])?;
            }
            Some(data) => {
                w.write_all(&[1u8])?;
                let [n_sensors, n_recorded] = data.shape();
                w.write_all(&(n_sensors as u64).to_le_bytes())?;
                w.write_all(&(n_recorded as u64).to_le_bytes())?;
                w.write_all(&(sensor_expected_steps as u64).to_le_bytes())?;
                for &v in data.iter() {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
        }

        write_f64_iter(&mut w, p.iter())?;
        write_f64_iter(&mut w, ux.iter())?;
        write_f64_iter(&mut w, uy.iter())?;
        write_f64_iter(&mut w, uz.iter())?;
        write_f64_iter(&mut w, rhox.iter())?;
        write_f64_iter(&mut w, rhoy.iter())?;
        write_f64_iter(&mut w, rhoz.iter())?;
        match previous {
            None => w.write_all(&[0u8])?,
            Some(field) => {
                w.write_all(&[1u8])?;
                write_f64_iter(&mut w, field.iter())?;
            }
        }
        w.write_all(&(sensor_record_start_skip as u64).to_le_bytes())?;
        write_accumulators(&mut w, recorder_accumulators)?;
        if sensor_data.is_some() || sensor_next_step > 0 || sensor_expected_steps > 0 {
            w.write_all(&[1u8])?;
            w.write_all(&(sensor_next_step as u64).to_le_bytes())?;
            w.write_all(&(sensor_expected_steps as u64).to_le_bytes())?;
        } else {
            w.write_all(&[0u8])?;
        }
        write_time_series(&mut w, recorder_time_series)?;

        w.flush()?;
        Ok(())
    }

    /// Deserialize from a binary file at `path`.
    /// # Errors
    /// - Returns [`crate::KwaversError::InvalidInput`] if the precondition for invalid or out-of-range input parameters is violated.
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn load(path: &Path) -> KwaversResult<Self> {
        let file = std::fs::File::open(path)?;
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if magic != MAGIC {
            return Err(KwaversError::InvalidInput(format!(
                "Invalid checkpoint magic: expected {:?}, got {:?}",
                MAGIC, magic
            )));
        }

        let version: u32 = read_le(&mut r)?;
        if version != FORMAT_VERSION {
            return Err(KwaversError::InvalidInput(format!(
                "Unsupported checkpoint version {version}; expected {FORMAT_VERSION}"
            )));
        }

        let nx = read_le::<u64>(&mut r)? as usize;
        let ny = read_le::<u64>(&mut r)? as usize;
        let nz = read_le::<u64>(&mut r)? as usize;
        let time_step_index = read_le::<u64>(&mut r)? as usize;
        let total_steps = read_le::<u64>(&mut r)? as usize;
        let dt: f64 = read_le(&mut r)?;

        let has_sensor: u8 = read_le(&mut r)?;
        let (sensor_data, sensor_next_step, sensor_expected_steps) = if has_sensor == 1 {
            let n_sensors = read_le::<u64>(&mut r)? as usize;
            let n_recorded = read_le::<u64>(&mut r)? as usize;
            let expected_steps = read_le::<u64>(&mut r)? as usize;
            let mut flat = vec![0.0f64; n_sensors * n_recorded];
            for v in &mut flat {
                *v = read_le(&mut r)?;
            }
            let data = Array2::from_shape_vec([n_sensors, n_recorded], flat)
                .map_err(|e| KwaversError::Shape(e.to_string()))?;
            (Some(data), n_recorded, expected_steps)
        } else {
            (None, 0, 0)
        };

        let n = nx * ny * nz;
        let p = read_leto_array3(&mut r, n, nx, ny, nz)?;
        let ux = read_leto_array3(&mut r, n, nx, ny, nz)?;
        let uy = read_leto_array3(&mut r, n, nx, ny, nz)?;
        let uz = read_leto_array3(&mut r, n, nx, ny, nz)?;
        let rhox = read_array3(&mut r, n, nx, ny, nz)?;
        let rhoy = read_array3(&mut r, n, nx, ny, nz)?;
        let rhoz = read_array3(&mut r, n, nx, ny, nz)?;
        let mut previous_flag = [0u8; 1];
        let previous = match r.read(&mut previous_flag)? {
            0 => None,
            _ if previous_flag[0] == 0 => None,
            _ if previous_flag[0] == 1 => Some(read_leto_array3(&mut r, n, nx, ny, nz)?),
            _ => {
                return Err(KwaversError::InvalidInput(format!(
                    "invalid second-order previous-pressure flag {}",
                    previous_flag[0]
                )))
            }
        };
        let mut skip_buf = [0u8; 8];
        let sensor_record_start_skip = match r.read(&mut skip_buf)? {
            0 => 0,
            n_read => {
                r.read_exact(&mut skip_buf[n_read..])?;
                u64::from_le_bytes(skip_buf) as usize
            }
        };
        let recorder_accumulators = read_accumulators(&mut r, n, nx, ny, nz)?;
        let (sensor_next_step, sensor_expected_steps) =
            read_sensor_cursor(&mut r, (sensor_next_step, sensor_expected_steps))?;
        let (recorder_time_series, time_series_section_present) = read_time_series(&mut r)?;

        Ok(Self {
            nx,
            ny,
            nz,
            time_step_index,
            total_steps,
            dt,
            p,
            ux,
            uy,
            uz,
            rhox,
            rhoy,
            rhoz,
            sensor_data,
            previous,
            sensor_next_step,
            sensor_expected_steps,
            sensor_record_start_skip,
            recorder_accumulators,
            recorder_time_series,
            time_series_section_present,
        })
    }

    /// Validate the checkpoint against a target PSTD solver configuration.
    ///
    /// Returns `Err` if any dimension, step count, or `dt` diverges from expectations.
    /// # Errors
    /// - Returns [`crate::KwaversError::DimensionMismatch`] if the precondition for mismatched array or grid dimensions is violated.
    /// - Returns [`crate::KwaversError::InvalidInput`] if the precondition for invalid or out-of-range input parameters is violated.
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn validate_restore_contract(
        &self,
        expected_nx: usize,
        expected_ny: usize,
        expected_nz: usize,
        expected_total_steps: usize,
        expected_dt: f64,
    ) -> KwaversResult<()> {
        if self.nx != expected_nx || self.ny != expected_ny || self.nz != expected_nz {
            return Err(KwaversError::DimensionMismatch(format!(
                "checkpoint grid ({},{},{}) ≠ solver grid ({},{},{})",
                self.nx, self.ny, self.nz, expected_nx, expected_ny, expected_nz
            )));
        }
        if self.total_steps != expected_total_steps {
            return Err(KwaversError::InvalidInput(format!(
                "checkpoint total_steps {} ≠ solver total_steps {}",
                self.total_steps, expected_total_steps
            )));
        }
        if self.time_step_index > expected_total_steps {
            return Err(KwaversError::InvalidInput(format!(
                "checkpoint time_step_index {} exceeds total_steps {}",
                self.time_step_index, expected_total_steps
            )));
        }
        if (self.dt - expected_dt).abs() > 1e-20 {
            return Err(KwaversError::InvalidInput(format!(
                "checkpoint dt {} ≠ solver dt {}",
                self.dt, expected_dt
            )));
        }
        let has_sensor_cursor = self.sensor_data.is_some()
            || self.sensor_expected_steps != 0
            || self.sensor_next_step != 0;
        if has_sensor_cursor {
            let expected_plus_one = expected_total_steps.checked_add(1).ok_or_else(|| {
                KwaversError::InvalidInput(
                    "expected_total_steps overflow when computing recorder capacity".to_owned(),
                )
            })?;
            if self.sensor_expected_steps != expected_total_steps
                && self.sensor_expected_steps != expected_plus_one
            {
                return Err(KwaversError::InvalidInput(format!(
                    "checkpoint sensor_expected_steps {} ≠ expected {} or {}",
                    self.sensor_expected_steps, expected_total_steps, expected_plus_one
                )));
            }
            if self.sensor_next_step > self.sensor_expected_steps {
                return Err(KwaversError::InvalidInput(format!(
                    "checkpoint sensor_next_step {} exceeds sensor_expected_steps {}",
                    self.sensor_next_step, self.sensor_expected_steps
                )));
            }
        }
        if let Some(data) = self.sensor_data.as_ref() {
            let n_recorded = data.shape()[1];
            if n_recorded != self.sensor_next_step {
                return Err(KwaversError::InvalidInput(format!(
                    "checkpoint sensor_data has {n_recorded} columns but sensor_next_step={}",
                    self.sensor_next_step
                )));
            }
        }
        Ok(())
    }
}

// --- Private IO helpers ---

/// Sealed trait for little-endian wire-format primitives used in the KWCP
/// binary format.  All arithmetic types that appear in checkpoint files
/// implement this trait; the sealed design prevents external callers from
/// accidentally extending it to types whose memory representation does not
/// match the on-disk layout.
mod wire_primitive_seal {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
    impl Sealed for f64 {}
}

trait WirePrimitive: wire_primitive_seal::Sealed + Default + Copy {
    /// Number of bytes occupied by this type in the wire format.
    const WIRE_BYTES: usize;
    /// Decode `bytes[..Self::WIRE_BYTES]` as a little-endian value.
    fn from_le_wire(bytes: &[u8]) -> Self;
}

impl WirePrimitive for u8 {
    const WIRE_BYTES: usize = 1;
    #[inline]
    fn from_le_wire(bytes: &[u8]) -> Self {
        bytes[0]
    }
}

impl WirePrimitive for u32 {
    const WIRE_BYTES: usize = 4;
    #[inline]
    fn from_le_wire(bytes: &[u8]) -> Self {
        u32::from_le_bytes(bytes[..4].try_into().expect("u32 wire slice"))
    }
}

impl WirePrimitive for u64 {
    const WIRE_BYTES: usize = 8;
    #[inline]
    fn from_le_wire(bytes: &[u8]) -> Self {
        u64::from_le_bytes(bytes[..8].try_into().expect("u64 wire slice"))
    }
}

impl WirePrimitive for f64 {
    const WIRE_BYTES: usize = 8;
    #[inline]
    fn from_le_wire(bytes: &[u8]) -> Self {
        f64::from_le_bytes(bytes[..8].try_into().expect("f64 wire slice"))
    }
}

/// Read one little-endian wire primitive from `r`.
fn read_le<T: WirePrimitive>(r: &mut impl Read) -> KwaversResult<T> {
    let mut buf = [0u8; 8]; // 8 bytes covers all WirePrimitive impls (max size = f64/u64)
    let bytes = &mut buf[..T::WIRE_BYTES];
    r.read_exact(bytes)?;
    Ok(T::from_le_wire(bytes))
}

/// Read `n` little-endian `T` values from `r` and reshape into an
/// `(nx, ny, nz)` `Array3<T>`.
fn read_array3<T: WirePrimitive>(
    r: &mut impl Read,
    n: usize,
    nx: usize,
    ny: usize,
    nz: usize,
) -> KwaversResult<Array3<T>> {
    let mut flat = vec![T::default(); n];
    for v in &mut flat {
        *v = read_le(r)?;
    }
    Array3::from_shape_vec([nx, ny, nz], flat).map_err(|e| KwaversError::Shape(e.to_string()))
}

fn write_f64_iter<'a>(
    w: &mut impl Write,
    values: impl IntoIterator<Item = &'a f64>,
) -> KwaversResult<()> {
    for value in values {
        w.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn read_leto_array3(
    r: &mut impl Read,
    n: usize,
    nx: usize,
    ny: usize,
    nz: usize,
) -> KwaversResult<LetoArray3<f64>> {
    let mut flat = vec![0.0_f64; n];
    for v in &mut flat {
        *v = read_le(r)?;
    }
    LetoArray3::from_shape_vec([nx, ny, nz], flat).map_err(|e| KwaversError::Shape(e.to_string()))
}

fn write_velocity_stats_opt(
    w: &mut impl Write,
    stats: Option<&VelocityComponentStats>,
) -> KwaversResult<()> {
    match stats {
        None => w.write_all(&[0u8])?,
        Some(s) => {
            w.write_all(&[1u8])?;
            write_f64_iter(w, s.u_max.iter())?;
            write_f64_iter(w, s.u_min.iter())?;
            write_f64_iter(w, s.u_squared_sum().iter())?;
            w.write_all(&(s.time_step_count as u64).to_le_bytes())?;
        }
    }
    Ok(())
}

fn read_velocity_stats_opt(
    r: &mut impl Read,
    n: usize,
    nx: usize,
    ny: usize,
    nz: usize,
) -> KwaversResult<Option<VelocityComponentStats>> {
    let flag: u8 = read_le(r)?;
    match flag {
        0 => Ok(None),
        1 => {
            let u_max = read_leto_array3(r, n, nx, ny, nz)?;
            let u_min = read_leto_array3(r, n, nx, ny, nz)?;
            let u_squared_sum = read_leto_array3(r, n, nx, ny, nz)?;
            let time_step_count = read_le::<u64>(r)? as usize;
            Ok(Some(VelocityComponentStats::from_parts(
                u_max,
                u_min,
                u_squared_sum,
                time_step_count,
            )?))
        }
        _ => Err(KwaversError::InvalidInput(format!(
            "invalid checkpoint velocity stats flag {flag}"
        ))),
    }
}

fn write_array1_opt(w: &mut impl Write, arr: Option<&Array1<f64>>) -> KwaversResult<()> {
    match arr {
        None => w.write_all(&[0u8])?,
        Some(a) => {
            w.write_all(&[1u8])?;
            w.write_all(&(a.len() as u64).to_le_bytes())?;
            write_f64_iter(w, a.iter())?;
        }
    }
    Ok(())
}

fn read_array1_opt(r: &mut impl Read) -> KwaversResult<Option<Array1<f64>>> {
    let flag: u8 = read_le(r)?;
    match flag {
        0 => Ok(None),
        1 => {
            let len = read_le::<u64>(r)? as usize;
            let mut flat = vec![0.0_f64; len];
            for v in &mut flat {
                *v = read_le(r)?;
            }
            Ok(Some(
                Array1::from_vec([len], flat).map_err(|e| KwaversError::Shape(e.to_string()))?,
            ))
        }
        _ => Err(KwaversError::InvalidInput(format!(
            "invalid checkpoint intensity sum flag {flag}"
        ))),
    }
}

fn write_accumulators(
    w: &mut impl Write,
    accumulators: Option<&RecorderAccumulatorsCheckpoint>,
) -> KwaversResult<()> {
    let Some(acc) = accumulators.filter(|a| !a.is_empty()) else {
        w.write_all(&[0u8])?;
        return Ok(());
    };
    w.write_all(&[1u8])?;
    match acc.pressure_stats.as_ref() {
        None => w.write_all(&[0u8])?,
        Some(s) => {
            w.write_all(&[1u8])?;
            write_f64_iter(w, s.p_max.iter())?;
            write_f64_iter(w, s.p_min.iter())?;
            write_f64_iter(w, s.p_squared_sum.iter())?;
            write_f64_iter(w, s.p_final.iter())?;
            w.write_all(&(s.time_step_count as u64).to_le_bytes())?;
        }
    }
    write_velocity_stats_opt(w, acc.ux_stats.as_ref())?;
    write_velocity_stats_opt(w, acc.uy_stats.as_ref())?;
    write_velocity_stats_opt(w, acc.uz_stats.as_ref())?;
    write_array1_opt(w, acc.ix_sum.as_ref())?;
    write_array1_opt(w, acc.iy_sum.as_ref())?;
    write_array1_opt(w, acc.iz_sum.as_ref())?;
    Ok(())
}

fn read_accumulators(
    r: &mut impl Read,
    n: usize,
    nx: usize,
    ny: usize,
    nz: usize,
) -> KwaversResult<Option<RecorderAccumulatorsCheckpoint>> {
    let mut flag = [0u8; 1];
    match r.read(&mut flag)? {
        0 => return Ok(None),
        _ if flag[0] == 0 => return Ok(None),
        _ if flag[0] == 1 => {}
        _ => {
            return Err(KwaversError::InvalidInput(format!(
                "invalid checkpoint accumulators flag {}",
                flag[0]
            )))
        }
    }
    let p_flag: u8 = read_le(r)?;
    let pressure_stats = match p_flag {
        0 => None,
        1 => {
            let p_max = read_leto_array3(r, n, nx, ny, nz)?;
            let p_min = read_leto_array3(r, n, nx, ny, nz)?;
            let p_squared_sum = read_leto_array3(r, n, nx, ny, nz)?;
            let p_final = read_leto_array3(r, n, nx, ny, nz)?;
            let time_step_count = read_le::<u64>(r)? as usize;
            Some(PressureFieldStatistics::from_parts(
                p_max,
                p_min,
                p_squared_sum,
                p_final,
                time_step_count,
            )?)
        }
        _ => {
            return Err(KwaversError::InvalidInput(format!(
                "invalid checkpoint pressure stats flag {p_flag}"
            )))
        }
    };
    let ux_stats = read_velocity_stats_opt(r, n, nx, ny, nz)?;
    let uy_stats = read_velocity_stats_opt(r, n, nx, ny, nz)?;
    let uz_stats = read_velocity_stats_opt(r, n, nx, ny, nz)?;
    let ix_sum = read_array1_opt(r)?;
    let iy_sum = read_array1_opt(r)?;
    let iz_sum = read_array1_opt(r)?;
    Ok(Some(RecorderAccumulatorsCheckpoint {
        pressure_stats,
        ux_stats,
        uy_stats,
        uz_stats,
        ix_sum,
        iy_sum,
        iz_sum,
    }))
}

fn read_sensor_cursor(
    r: &mut impl Read,
    fallback: (usize, usize),
) -> KwaversResult<(usize, usize)> {
    let mut flag = [0u8; 1];
    match r.read(&mut flag)? {
        0 => Ok(fallback),
        _ if flag[0] == 0 => Ok(fallback),
        _ if flag[0] == 1 => {
            let next_step = read_le::<u64>(r)? as usize;
            let expected_steps = read_le::<u64>(r)? as usize;
            Ok((next_step, expected_steps))
        }
        _ => Err(KwaversError::InvalidInput(format!(
            "invalid checkpoint sensor cursor flag {}",
            flag[0]
        ))),
    }
}

fn write_array2_opt(w: &mut impl Write, arr: Option<&Array2<f64>>) -> KwaversResult<()> {
    match arr {
        None => w.write_all(&[0u8])?,
        Some(a) => {
            let [rows, cols] = a.shape();
            w.write_all(&[1u8])?;
            w.write_all(&(rows as u64).to_le_bytes())?;
            w.write_all(&(cols as u64).to_le_bytes())?;
            write_f64_iter(w, a.iter())?;
        }
    }
    Ok(())
}

fn read_array2_opt(r: &mut impl Read, label: &str) -> KwaversResult<Option<Array2<f64>>> {
    let flag: u8 = read_le(r)?;
    match flag {
        0 => Ok(None),
        1 => {
            let rows = read_le::<u64>(r)? as usize;
            let cols = read_le::<u64>(r)? as usize;
            let len = rows.checked_mul(cols).ok_or_else(|| {
                KwaversError::InvalidInput(format!(
                    "checkpoint {label} shape ({rows}, {cols}) overflows element count"
                ))
            })?;
            let mut flat = vec![0.0_f64; len];
            for v in &mut flat {
                *v = read_le(r)?;
            }
            Ok(Some(
                Array2::from_shape_vec([rows, cols], flat)
                    .map_err(|e| KwaversError::Shape(e.to_string()))?,
            ))
        }
        _ => Err(KwaversError::InvalidInput(format!(
            "invalid checkpoint {label} flag {flag}"
        ))),
    }
}

fn write_time_series(
    w: &mut impl Write,
    time_series: Option<&RecorderTimeSeriesCheckpoint>,
) -> KwaversResult<()> {
    let Some(ts) = time_series.filter(|t| !t.is_empty()) else {
        w.write_all(&[0u8])?;
        return Ok(());
    };
    w.write_all(&[1u8])?;
    write_array2_opt(w, ts.ux_data.as_ref())?;
    write_array2_opt(w, ts.uy_data.as_ref())?;
    write_array2_opt(w, ts.uz_data.as_ref())?;
    write_array2_opt(w, ts.ix_data.as_ref())?;
    write_array2_opt(w, ts.iy_data.as_ref())?;
    write_array2_opt(w, ts.iz_data.as_ref())?;
    Ok(())
}

fn read_time_series(
    r: &mut impl Read,
) -> KwaversResult<(Option<RecorderTimeSeriesCheckpoint>, bool)> {
    let mut flag = [0u8; 1];
    match r.read(&mut flag)? {
        0 => return Ok((None, false)),
        _ if flag[0] == 0 => return Ok((None, true)),
        _ if flag[0] == 1 => {}
        _ => {
            return Err(KwaversError::InvalidInput(format!(
                "invalid checkpoint time series flag {}",
                flag[0]
            )))
        }
    }
    let ux_data = read_array2_opt(r, "ux_data")?;
    let uy_data = read_array2_opt(r, "uy_data")?;
    let uz_data = read_array2_opt(r, "uz_data")?;
    let ix_data = read_array2_opt(r, "ix_data")?;
    let iy_data = read_array2_opt(r, "iy_data")?;
    let iz_data = read_array2_opt(r, "iz_data")?;
    Ok((
        Some(RecorderTimeSeriesCheckpoint {
            ux_data,
            uy_data,
            uz_data,
            ix_data,
            iy_data,
            iz_data,
        }),
        true,
    ))
}
