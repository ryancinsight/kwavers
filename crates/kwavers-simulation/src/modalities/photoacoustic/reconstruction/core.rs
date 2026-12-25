//! Image reconstruction algorithm implementations.
//!
//! ## Universal back-projection (UBP)
//!
//! This module provides [`universal_back_projection`], an implementation of
//! the universal back-projection algorithm of Xu & Wang (2005) operating on
//! pressure snapshots from a forward simulation. It reconstructs the initial
//! pressure `p₀(r)` by summing, over detectors, the detector signal and its
//! time derivative evaluated at the **forward arrival time**
//! `τ = |r − r_d|/c`:
//!
//! ```text
//! p₀(r) = (1/Ω(r)) · Σ_d  ΔΩ_d(r) · [ 2·p_d(τ) − 2τ · ∂p_d/∂t (τ) ],
//! τ = |r − r_d|/c
//! ```
//!
//! where `ΔΩ_d(r) = cos θ_d · ΔS_d / |r − r_d|²` is the solid angle
//! subtended at `r` by detector `d`'s surface patch `ΔS_d`, `θ_d` is the
//! angle between the detector's inward surface normal and `r − r_d`, and
//! `Ω(r) = Σ_d ΔΩ_d(r)` is the total solid angle the detection surface
//! subtends at `r`. The detectors placed by [`compute_detector_positions`]
//! are uniformly spaced on a ring, so every `ΔS_d` is equal and cancels
//! between numerator and denominator; the implementation accumulates
//! `ΔΩ̂_d = cos θ_d / |r − r_d|²` (with the distance clamped below by the
//! grid spacing, as a voxel can sit arbitrarily close to a detector).
//! Detectors whose surface faces away from the voxel (`cos θ_d ≤ 0`) do
//! not contribute.
//!
//! Both `p_d` and `∂p_d/∂t` are evaluated at the fractional sample position
//! `τ/dt` by linear interpolation of the recorded series; the derivative
//! series is the central difference of the recorded samples (one-sided at
//! the series ends), i.e. the derivative is computed at the sensors'
//! native sampling, consistently with the interpolation. Arrivals later
//! than the recording window contribute nothing.
//!
//! ### This is back-projection, not time reversal
//!
//! Despite the name this function previously carried, no wave field is
//! re-propagated here: it is a delay-and-sum back-projection. The previous
//! implementation additionally sampled each detector at the **reversed**
//! time `T − τ`, which images every source at the mirror distance
//! `cT − |r − r_d|` from each detector (issue #1370). Genuine wave-equation
//! time reversal — re-emitting the recorded field — is a different
//! algorithm, implemented by the solver's time-reversal reconstructor.
//!
//! ### References
//!
//! - Xu M, Wang LV (2005). "Universal back-projection algorithm for
//!   photoacoustic computed tomography."
//!   Phys. Rev. E 71, 016706. DOI:10.1103/PhysRevE.71.016706

use eunomia::F64;
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use leto::Array3;
use moirai_parallel::{for_each_chunk_mut_enumerated_with, Adaptive};

/// Reconstruct the initial pressure `p₀(r)` from pressure snapshots by
/// universal back-projection (Xu & Wang 2005).
///
/// Detector signals are sampled from the snapshots at the ring-detector
/// positions given by [`compute_detector_positions`], and each voxel sums
/// the solid-angle-weighted `2p − 2τ·∂p/∂t` contribution of every detector
/// at the forward arrival time `τ = |r − r_d|/c` (see the module docs for
/// the formula and conventions).
///
/// # Arguments
/// * `grid`           – spatial grid
/// * `pressure_fields`– sequence of 3-D pressure snapshots (forward simulation)
/// * `time_points`    – physical times corresponding to each snapshot (s);
///   `time_points[0]` is the recording start and the initial pressure is
///   assumed released at `t = 0`
/// * `speed_of_sound` – homogeneous sound speed `c₀` (m/s)
/// * `n_detectors`    – number of virtual ring detectors
///
/// # Errors
/// Returns `Err` if the output buffer is not contiguous (should never occur
/// for freshly allocated `Array3`).
pub fn universal_back_projection(
    grid: &Grid,
    pressure_fields: &[Array3<f64>],
    time_points: &[f64],
    speed_of_sound: f64,
    n_detectors: usize,
) -> KwaversResult<Array3<f64>> {
    let (nx, ny, nz) = grid.dimensions();
    let mut reconstructed = Array3::<f64>::zeros([nx, ny, nz]);
    let detectors = compute_detector_positions(grid, n_detectors);
    let n_time = time_points.len().min(pressure_fields.len());
    if n_time == 0 {
        return Ok(reconstructed);
    }

    let t0 = time_points[0];
    let dt_time = if n_time >= 2 {
        (time_points[1] - time_points[0]).abs()
    } else {
        0.0
    };

    // Convert detector grid-index positions to physical coordinates (m),
    // including the grid origin so detector and voxel frames match (#1729).
    let (ox, oy, oz) = grid.coords(0, 0, 0);
    let detector_positions_m: Vec<(f64, f64, f64)> = detectors
        .iter()
        .map(|&(dx_idx, dy_idx, dz_idx)| {
            (
                dx_idx.mul_add(grid.dx, ox),
                dy_idx.mul_add(grid.dy, oy),
                dz_idx.mul_add(grid.dz, oz),
            )
        })
        .collect();

    // Ring centre in physical coordinates, matching the placement in
    // `compute_detector_positions` (index centre at n/2 per axis). Each
    // detector's inward surface normal points from the detector toward
    // the ring centre, in the detector plane.
    let ring_center_m = (
        (F64::from_count(nx).0 / 2.0).mul_add(grid.dx, ox),
        (F64::from_count(ny).0 / 2.0).mul_add(grid.dy, oy),
    );
    let detector_normals: Vec<(f64, f64)> = detector_positions_m
        .iter()
        .map(|&(dx, dy, _)| {
            let nx_ = ring_center_m.0 - dx;
            let ny_ = ring_center_m.1 - dy;
            let len = (nx_ * nx_ + ny_ * ny_).sqrt();
            if len > 0.0 {
                (nx_ / len, ny_ / len)
            } else {
                (0.0, 0.0)
            }
        })
        .collect();

    // Sample detector signals from pressure snapshots.
    let mut signals = vec![0.0f64; detectors.len() * n_time];
    for (d_idx, &(dx, dy, dz)) in detectors.iter().enumerate() {
        let base = d_idx * n_time;
        for (t_idx, field) in pressure_fields.iter().take(n_time).enumerate() {
            signals[base + t_idx] = interpolate_detector_signal(grid, field, dx, dy, dz);
        }
    }

    // Time-derivative series per detector: central differences of the
    // recorded samples (one-sided at the ends), so ∂p/∂t is evaluated at
    // the sensors' native sampling.
    let mut derivs = vec![0.0f64; detectors.len() * n_time];
    if n_time >= 2 && dt_time > 0.0 {
        for d_idx in 0..detectors.len() {
            let base = d_idx * n_time;
            derivs[base] = (signals[base + 1] - signals[base]) / dt_time;
            for t_idx in 1..n_time - 1 {
                derivs[base + t_idx] =
                    (signals[base + t_idx + 1] - signals[base + t_idx - 1]) / (2.0 * dt_time);
            }
            derivs[base + n_time - 1] =
                (signals[base + n_time - 1] - signals[base + n_time - 2]) / dt_time;
        }
    }

    let nxy = ny * nz;
    let expected_len = nx * nxy;
    let out = reconstructed.as_slice_mut().ok_or_else(|| {
        KwaversError::InternalError("Reconstruction buffer not contiguous".to_owned())
    })?;
    if out.len() != expected_len {
        return Err(KwaversError::InternalError(
            "Reconstruction buffer length mismatch".to_owned(),
        ));
    }

    const RECONSTRUCTION_CHUNK_LEN: usize = 512;
    for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(
        out,
        RECONSTRUCTION_CHUNK_LEN,
        |chunk_idx, chunk| {
            let base_idx = chunk_idx * RECONSTRUCTION_CHUNK_LEN;
            for (offset, out_cell) in chunk.iter_mut().enumerate() {
                let idx = base_idx + offset;
                let k = idx % nz;
                let j = (idx / nz) % ny;
                let i = idx / nxy;
                let (px, py, pz) = grid.coords(i, j, k);
                let mut weighted_sum = 0.0;
                let mut solid_angle_sum = 0.0;

                for (d_idx, &(dx, dy, dz)) in detector_positions_m.iter().enumerate() {
                    let rx = px - dx;
                    let ry = py - dy;
                    let rz = pz - dz;
                    let dist = rz.mul_add(rz, rx.mul_add(rx, ry * ry)).sqrt();
                    if dist <= 0.0 {
                        continue;
                    }

                    // Solid angle of the detector patch at this voxel,
                    // ΔΩ̂ = cos θ / R² (uniform patch area ΔS cancels in
                    // the normalisation). Voxels behind the detector
                    // surface (cos θ ≤ 0) receive no contribution.
                    let (nx_, ny_) = detector_normals[d_idx];
                    let cos_theta = (nx_ * rx + ny_ * ry) / dist;
                    if cos_theta <= 0.0 {
                        continue;
                    }
                    let dist_w = dist.max(grid.dx);
                    let weight = cos_theta / (dist_w * dist_w);

                    // Forward arrival time τ = R/c and its fractional
                    // sample position in the recorded series.
                    let tau = dist / speed_of_sound;
                    let base = d_idx * n_time;
                    let (p_tau, dp_tau) = if n_time >= 2 && dt_time > 0.0 {
                        let fwd_pos = (tau - t0) / dt_time;
                        if fwd_pos < 0.0 || fwd_pos > F64::from_count(n_time - 1).0 {
                            // Arrival outside the recording window.
                            continue;
                        }
                        (
                            sample_series(&signals[base..base + n_time], fwd_pos),
                            sample_series(&derivs[base..base + n_time], fwd_pos),
                        )
                    } else {
                        // Degenerate single-snapshot input: only p at the
                        // first sample is available and ∂p/∂t = 0.
                        (signals[base], 0.0)
                    };

                    weighted_sum += weight * (2.0 * p_tau - 2.0 * tau * dp_tau);
                    solid_angle_sum += weight;
                }
                *out_cell = if solid_angle_sum > 0.0 {
                    weighted_sum / solid_angle_sum
                } else {
                    0.0
                };
            }
        },
    );
    Ok(reconstructed)
}

/// Linear interpolation of a recorded series at fractional position `pos`
/// (caller guarantees `0 ≤ pos ≤ len − 1`).
fn sample_series(series: &[f64], pos: f64) -> f64 {
    let i0 = pos.floor() as usize;
    if i0 + 1 >= series.len() {
        return series[series.len() - 1];
    }
    let frac = pos - F64::from_count(i0).0;
    series[i0].mul_add(1.0 - frac, series[i0 + 1] * frac)
}

#[must_use]
pub fn interpolate_detector_signal(
    _grid: &Grid,
    field: &Array3<f64>,
    x_det: f64,
    y_det: f64,
    z_det: f64,
) -> f64 {
    let [nx, ny, nz] = field.shape();
    let x_clamp = x_det.clamp(0.0, F64::from_count(nx - 1).0);
    let y_clamp = y_det.clamp(0.0, F64::from_count(ny - 1).0);
    let z_clamp = z_det.clamp(0.0, F64::from_count(nz - 1).0);
    let x_floor = x_clamp.floor() as usize;
    let y_floor = y_clamp.floor() as usize;
    let z_floor = z_clamp.floor() as usize;
    let x_ceil = (x_floor + 1).min(nx - 1);
    let y_ceil = (y_floor + 1).min(ny - 1);
    let z_ceil = (z_floor + 1).min(nz - 1);
    let x_weight = x_clamp - F64::from_count(x_floor).0;
    let y_weight = y_clamp - F64::from_count(y_floor).0;
    let z_weight = z_clamp - F64::from_count(z_floor).0;
    let c000 = field[[x_floor, y_floor, z_floor]];
    let c001 = field[[x_floor, y_floor, z_ceil]];
    let c010 = field[[x_floor, y_ceil, z_floor]];
    let c011 = field[[x_floor, y_ceil, z_ceil]];
    let c100 = field[[x_ceil, y_floor, z_floor]];
    let c101 = field[[x_ceil, y_floor, z_ceil]];
    let c110 = field[[x_ceil, y_ceil, z_floor]];
    let c111 = field[[x_ceil, y_ceil, z_ceil]];
    (c111 * x_weight * y_weight).mul_add(
        z_weight,
        (c110 * x_weight * y_weight).mul_add(
            1.0 - z_weight,
            (c101 * x_weight * (1.0 - y_weight)).mul_add(
                z_weight,
                (c100 * x_weight * (1.0 - y_weight)).mul_add(
                    1.0 - z_weight,
                    (c011 * (1.0 - x_weight) * y_weight).mul_add(
                        z_weight,
                        (c010 * (1.0 - x_weight) * y_weight).mul_add(
                            1.0 - z_weight,
                            (c000 * (1.0 - x_weight) * (1.0 - y_weight)).mul_add(
                                1.0 - z_weight,
                                c001 * (1.0 - x_weight) * (1.0 - y_weight) * z_weight,
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
}

pub fn compute_detector_positions(grid: &Grid, n_detectors: usize) -> Vec<(f64, f64, f64)> {
    let (nx, ny, nz) = grid.dimensions();
    let center_x = F64::from_count(nx).0 / 2.0;
    let center_y = F64::from_count(ny).0 / 2.0;
    let center_z = F64::from_count(nz).0 / 2.0;
    let radius = (F64::from_count(nx.min(ny)).0 / 2.0) * 0.4;
    let mut positions = Vec::with_capacity(n_detectors);
    for i in 0..n_detectors {
        let angle = TWO_PI * F64::from_count(i).0 / F64::from_count(n_detectors).0;
        let x = center_x + radius * angle.cos();
        let y = center_y + radius * angle.sin();
        positions.push((x, y, center_z));
    }
    positions
}
