//! CPU Minimum Variance Distortionless Response (MVDR) beamformer for 3D ultrasound.
//!
//! ## Theorem: MVDR (Capon) Beamformer
//!
//! Given an M-element receive array, let **x**`N` ∈ ℝ^M be the snapshot of
//! delay-aligned RF samples at time n after applying receive delays for voxel
//! **r**_v.  The spatial covariance matrix is
//!
//! ```text
//!   R = (1/N) Σ_{n=0}^{N-1} x`N` x`N`^T  ∈ ℝ^{M×M}.
//! ```
//!
//! To ensure positive-definiteness under finite data, diagonal loading is applied:
//!
//! ```text
//!   R_δ = R + δ · (tr(R)/M) · I_M
//! ```
//!
//! where δ > 0 is the relative loading factor.  The MVDR weight vector **w** is
//!
//! ```text
//!   w = R_δ^{−1} 1 / (1^T R_δ^{−1} 1)
//! ```
//!
//! where **1** is the all-ones steering vector (the delays have already been
//! absorbed into **x**`N`).  The MVDR beamformed signal is
//!
//! ```text
//!   y`N` = w^T x`N`   with output power   P = 1 / (1^T R_δ^{−1} 1).
//! ```
//!
//! ## Proof of Distortionless Response
//!
//! Minimising E[|w^T x|^2] = w^T R w subject to w^T 1 = 1 by Lagrange
//! multipliers gives w* = R^{-1}1 / (1^T R^{-1}1).  The constraint 1^T w* = 1
//! is satisfied by construction, so the power from the look-direction is
//! preserved while interference power is minimised.
//!
//! ## Spatial Smoothing
//!
//! Full covariance estimation of an M-element array requires O(M²·N) operations.
//! Spatial smoothing (Shan & Kailath 1985) divides the aperture into Q overlapping
//! subarrays of size L:
//!
//! ```text
//!   R̂ = (1/Q) Σ_{q=1}^{Q} R_q,   Q = M − L + 1   (1-D case)
//! ```
//!
//! This reduces matrix size from M×M to L×L and decorrelates coherent arrivals.
//! The 3-D extension uses overlapping 3-D sub-apertures indexed by (qx, qy, qz).
//!
//! ## References
//! - Capon J. (1969): "High-resolution frequency-wavenumber spectrum analysis."
//!   *Proc. IEEE* 57(8), 1408–1418.
//! - Synnevåg J.F., Austeng A., Holm S. (2007): "Adaptive beamforming applied to
//!   medical ultrasound imaging." *IEEE Trans. Ultrason. Ferroelectr. Freq. Control*
//!   54(8), 1606–1613.
//! - Shan T.J., Kailath T. (1985): "Adaptive beamforming for coherent signals and
//!   interference." *IEEE Trans. Acoust. Speech Signal Process.* 33(3), 527–536.

use leto::{Array3, Array4};
use moirai_parallel::{map_collect_index_with, Adaptive};

use crate::signal_processing::beamforming::three_dimensional::config::BeamformingConfig3D;
use kwavers_core::error::{KwaversError, KwaversResult};

/// Execute CPU MVDR beamforming for a single 3D volume.
///
/// # Algorithm
/// For each voxel **r**_v:
/// 1. Apply element-wise receive delays (fractional-delay linear interpolation).
/// 2. Build the spatially-smoothed covariance matrix over overlapping sub-apertures
///    of size `subarray_size` using all N time samples.
/// 3. Add relative diagonal loading: R_δ = R + δ·(tr(R)/L)·I.
/// 4. Solve the symmetric positive-definite system R_δ **u** = **1** via
///    Cholesky factorisation (O(L³)).
/// 5. Compute output power P = 1/(1^T **u**) and accumulate the average
///    beamformed amplitude |P·u^T x̄| where x̄ = (1/N) Σ_n x`N`.
///
/// # Arguments
/// - `rf_data`        : Shape `[frames, channels, samples, 1]`
/// - `config`         : Array/volume geometry and acquisition parameters
/// - `diagonal_loading`: Relative loading factor δ (typical: 1/L to 100/L)
/// - `subarray_size`  : Sub-aperture dimensions (Lx, Ly, Lz); product L = Lx·Ly·Lz
///
/// # Returns
/// 3D volume of MVDR output amplitude, shape `config.volume_dims`.
///
/// # Errors
/// - `KwaversError::InvalidInput` if the channel count mismatches the array config.
/// - `KwaversError::InvalidInput` if any subarray dimension exceeds the array size.
// Authoritative CPU MVDR kernel: active production path under default features
// and the test reference. Under `gpu`, its only non-test caller
// (`processing::algorithms`) is `cfg(not(gpu))`; keep it, silence dead_code on gpu.
#[cfg_attr(feature = "gpu", allow(dead_code))]
pub fn mvdr_cpu(
    rf_data: &Array4<f32>,
    config: &BeamformingConfig3D,
    diagonal_loading: f32,
    subarray_size: [usize; 3],
) -> KwaversResult<Array3<f32>> {
    let [frames, channels, samples, _] = rf_data.shape();
    let (nel_x, nel_y, nel_z) = config.num_elements_3d;
    let (vol_x, vol_y, vol_z) = config.volume_dims;
    let expected_channels = nel_x * nel_y * nel_z;

    if channels != expected_channels {
        return Err(KwaversError::InvalidInput(format!(
            "MVDR CPU: channel count {channels} ≠ element count {expected_channels}"
        )));
    }
    let [lx, ly, lz] = subarray_size;
    if lx > nel_x || ly > nel_y || lz > nel_z {
        return Err(KwaversError::InvalidInput(format!(
            "MVDR CPU: subarray size [{lx},{ly},{lz}] exceeds array [{nel_x},{nel_y},{nel_z}]"
        )));
    }
    if samples == 0 {
        return Err(KwaversError::InvalidInput(
            "MVDR CPU: RF data must have at least one sample".to_owned(),
        ));
    }

    let l = lx * ly * lz; // sub-aperture element count
    let fs = config.sampling_frequency as f32;
    let c = config.sound_speed as f32;
    let (dx, dy, dz) = (
        config.voxel_spacing.0 as f32,
        config.voxel_spacing.1 as f32,
        config.voxel_spacing.2 as f32,
    );
    let (sx, sy, sz) = (
        config.element_spacing_3d.0 as f32,
        config.element_spacing_3d.1 as f32,
        config.element_spacing_3d.2 as f32,
    );

    // Element (ex, ey, ez) → flat channel index and physical position.
    // Channel index: ch = ex * nel_y * nel_z + ey * nel_z + ez
    let nel_x_half = (nel_x as f32 - 1.0) * -0.5;
    let nel_y_half = (nel_y as f32 - 1.0) * -0.5;
    let nel_z_half = (nel_z as f32 - 1.0) * -0.5;
    let elem_pos: Vec<[f32; 3]> = (0..nel_x)
        .flat_map(|ex| {
            (0..nel_y).flat_map(move |ey| {
                (0..nel_z).map(move |ez| {
                    [
                        nel_x_half.mul_add(1.0, ex as f32) * sx,
                        nel_y_half.mul_add(1.0, ey as f32) * sy,
                        nel_z_half.mul_add(1.0, ez as f32) * sz,
                    ]
                })
            })
        })
        .collect();

    // Linear interpolation accessor — returns 0 outside the recorded window.
    let rf_get = |frame: usize, ch: usize, tau_s: f32| -> f32 {
        if tau_s < 0.0 {
            return 0.0;
        }
        let n0 = tau_s as usize;
        if n0 + 1 >= samples {
            return 0.0;
        }
        let alpha = tau_s - n0 as f32;
        alpha.mul_add(
            rf_data[[frame, ch, n0 + 1, 0]] - rf_data[[frame, ch, n0, 0]],
            rf_data[[frame, ch, n0, 0]],
        )
    };

    // Number of overlapping sub-apertures in each dimension.
    let n_sub_x = nel_x - lx + 1;
    let n_sub_y = nel_y - ly + 1;
    let n_sub_z = nel_z - lz + 1;
    let n_subarrays = n_sub_x * n_sub_y * n_sub_z;

    let n_voxels = vol_x * vol_y * vol_z;
    let vol_x_half = (vol_x as f32 - 1.0) * -0.5;
    let vol_y_half = (vol_y as f32 - 1.0) * -0.5;
    let vol_z_half = (vol_z as f32 - 1.0) * -0.5;
    let flat: Vec<f32> = map_collect_index_with::<Adaptive, _, _>(n_voxels, |v_idx| {
        let vx = v_idx / (vol_y * vol_z);
        let vy = (v_idx / vol_z) % vol_y;
        let vz = v_idx % vol_z;

        let pv = [
            vol_x_half.mul_add(1.0, vx as f32) * dx,
            vol_y_half.mul_add(1.0, vy as f32) * dy,
            vol_z_half.mul_add(1.0, vz as f32) * dz,
        ];

        // Pre-compute receive delays (in samples) for every element.
        let rx_delays_s: Vec<f32> = elem_pos
            .iter()
            .map(|ep| {
                let d = [pv[0] - ep[0], pv[1] - ep[1], pv[2] - ep[2]];
                let dist = d[2].mul_add(d[2], d[0].mul_add(d[0], d[1] * d[1])).sqrt();
                dist / c * fs
            })
            .collect();

        // Pre-compute plane-wave transmit delays (in samples) per frame, matching `cpu/das.rs`.
        let tx_delays_s: Vec<f32> = (0..frames)
            .map(|frame| {
                let u = config.transmit_direction_for_frame(frame);
                (pv[0] * u[0] as f32 + pv[1] * u[1] as f32 + pv[2] * u[2] as f32) / c * fs
            })
            .collect();

        // Spatially-smoothed covariance accumulator (L×L, real symmetric).
        let mut r_accum_flat = vec![0.0_f64; l * l];
        // Scratch reused across sub-apertures; fully rewritten each iteration.
        let mut sub_channels = vec![0_usize; l];
        let mut x_mat = vec![0.0_f64; l * samples];

        for qx in 0..n_sub_x {
            for qy in 0..n_sub_y {
                for qz in 0..n_sub_z {
                    // Map sub-aperture element indices → global channel indices
                    // (dx outer, dy, dz inner — same order as the former collect).
                    let mut sc = 0;
                    for dx_ in 0..lx {
                        for dy_ in 0..ly {
                            for dz_ in 0..lz {
                                let ex = qx + dx_;
                                let ey = qy + dy_;
                                let ez = qz + dz_;
                                sub_channels[sc] = ex * nel_y * nel_z + ey * nel_z + ez;
                                sc += 1;
                            }
                        }
                    }

                    // Build L×N delay-aligned data matrix X (averaged over frames)
                    // and accumulate unbiased covariance R_q = (1/n_valid) Σ_n x_n x_n^T
                    // over snapshots that lie within the recorded window.
                    let inv_frames = 1.0 / frames.max(1) as f64;
                    let mut n_valid = 0usize;
                    for n in 0..samples {
                        let mut any_in_bounds = false;
                        for (i, &ch) in sub_channels.iter().enumerate() {
                            let rx_tau = rx_delays_s[ch];
                            let mut sample_sum = 0.0_f64;
                            for (f, &tx_tau) in tx_delays_s.iter().enumerate() {
                                let tau = tx_tau + rx_tau + n as f32;
                                if tau >= 0.0 && (tau as usize) + 1 < samples {
                                    any_in_bounds = true;
                                }
                                sample_sum += rf_get(f, ch, tau) as f64;
                            }
                            x_mat[i * samples + n] = sample_sum * inv_frames;
                        }
                        if any_in_bounds {
                            n_valid += 1;
                        }
                    }

                    // R_q = X X^T / max(n_valid, 1) — accumulate into r_accum_flat.
                    let denom_n = n_valid.max(1) as f64;
                    for row in 0..l {
                        for col in 0..l {
                            let mut dot = 0.0_f64;
                            for k in 0..samples {
                                dot += x_mat[row * samples + k] * x_mat[col * samples + k];
                            }
                            r_accum_flat[row * l + col] += dot / denom_n;
                        }
                    }
                }
            }
        }

        // Spatially-smoothed covariance: divide by number of sub-arrays.
        let inv_n = 1.0 / n_subarrays as f64;
        for v in &mut r_accum_flat {
            *v *= inv_n;
        }

        // Diagonal loading: R_δ = R + δ · (tr(R)/L) · I
        let l_f64 = l as f64;
        let trace: f64 = (0..l).map(|i| r_accum_flat[i * l + i]).sum();
        let loading = diagonal_loading as f64 * trace / l_f64;
        for i in 0..l {
            r_accum_flat[i * l + i] += loading;
        }

        // Solve R_δ u = 1 via Cholesky (fall back to LU if not SPD).
        let r_loaded = leto::Array2::from_shape_vec([l, l], r_accum_flat)
            .expect("MVDR: covariance matrix shape");
        let ones_flat: Vec<f64> = vec![1.0_f64; l];
        let ones = leto::Array1::from_vec([l], ones_flat).expect("MVDR: ones vector");

        let u = match leto_ops::application::linalg::cholesky_decompose(&r_loaded.view()) {
            Ok(chol) => match chol.solve(&ones.view()) {
                Ok(sol) => sol,
                Err(_) => return 0.0,
            },
            Err(_) => {
                // Fall back to LU if Cholesky fails (e.g. insufficient loading).
                match leto_ops::application::linalg::lu_decompose(&r_loaded.view()) {
                    Ok(lu) => match lu.solve(&ones.view()) {
                        Ok(sol) => sol,
                        Err(_) => return 0.0,
                    },
                    Err(_) => return 0.0,
                }
            }
        };

        // MVDR output power P = 1 / (1^T u).
        let denom: f64 = (0..l)
            .map(|i| *ones.get([i]).unwrap() * *u.get([i]).unwrap())
            .sum();
        if denom.abs() < f64::EPSILON {
            return 0.0;
        }
        let p = 1.0_f64 / denom;

        // Beamformed signal: spatially smoothed average over all sub-arrays,
        // matching the covariance matrix construction: y = P · u^T x_bar.
        let mut x_bar = vec![0.0_f64; l];
        let inv_frames = 1.0 / frames.max(1) as f64;
        for qx in 0..n_sub_x {
            for qy in 0..n_sub_y {
                for qz in 0..n_sub_z {
                    let mut sc = 0;
                    for dx_ in 0..lx {
                        for dy_ in 0..ly {
                            for dz_ in 0..lz {
                                let ch =
                                    (qx + dx_) * nel_y * nel_z + (qy + dy_) * nel_z + (qz + dz_);
                                let rx_tau = rx_delays_s[ch];
                                let mean_sample: f64 = tx_delays_s
                                    .iter()
                                    .enumerate()
                                    .map(|(f, &tx_tau)| rf_get(f, ch, tx_tau + rx_tau) as f64)
                                    .sum::<f64>()
                                    * inv_frames;
                                x_bar[sc] += mean_sample;
                                sc += 1;
                            }
                        }
                    }
                }
            }
        }
        for v in &mut x_bar {
            *v *= inv_n;
        }

        let dot_u_xbar: f64 = (0..l).map(|i| *u.get([i]).unwrap() * x_bar[i]).sum();
        (p * dot_u_xbar).abs() as f32
    });

    Array3::from_shape_vec((vol_x, vol_y, vol_z), flat).map_err(|e| {
        KwaversError::InvalidInput(format!("MVDR CPU: output volume shape error: {e}"))
    })
}

#[cfg(test)]
mod tests;
