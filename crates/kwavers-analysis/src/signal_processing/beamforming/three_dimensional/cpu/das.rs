//! CPU Delay-and-Sum (DAS) beamformer for 3D volumetric ultrasound.
//!
//! ## Theorem: Coherent DAS Image Formation
//!
//! Let M receive elements be located at positions {**r**_i}_{i=1}^{M}, and let a
//! voxel be located at **r**_v. For a plane-wave transmit event, element i
//! receives the echo from **r**_v with the round-trip time-of-flight
//!
//! ```text
//!   τ_i(r_v) = τ_tx(r_v) + |r_v − r_i| / c,
//!   τ_tx(r_v) = (r_v · u) / c,
//!   u = (sin θ_xz · cos θ_yz, sin θ_yz, cos θ_xz · cos θ_yz)
//! ```
//!
//! where `u` is the transmit steering direction for the frame (see
//! [`BeamformingConfig3D::transmit_steering_angles`]) and time zero is the
//! plane wave crossing the array reference plane through the array centre.
//! For steering in the x–z plane only (θ_yz = 0) this reduces to
//! `τ_tx = (z_v · cos θ + x_v · sin θ) / c`; broadside gives `τ_tx = z_v / c`.
//! Omitting `τ_tx` ranges every reflector at twice its depth (and mirrors
//! it about the array plane), so the transmit leg is not optional.
//!
//! The DAS estimate of the back-scattered pressure at **r**_v from N_f compounded
//! frames is
//!
//! ```text
//!   I_DAS(r_v) = (1/N_f) Σ_{f=1}^{N_f} Σ_{i=1}^{M} w_i · x_i^f(n_i)
//! ```
//!
//! where `n_i = τ_i · f_s` (fractional delay, linearly interpolated),
//! w_i ∈ [0,1] is the apodization weight, and x_i^f is the i-th channel
//! RF signal from frame f.
//!
//! ## Proof of Coherence
//!
//! Under the far-field assumption |**r**_v − **r**_i| ≫ λ the wave from **r**_v
//! arrives at element i as a spherical wavefront with the stated delay. Applying
//! the inverse delay and summing over elements constructively interferes the
//! mainlobe while incoherently averaging sidelobes. The coherent gain is M (linear),
//! or 20 log10 M dB.  Apodization trades mainlobe width for sidelobe suppression.
//!
//! ## References
//! - Thomenius K.E. (1996): "Evolution of ultrasound beamformers."
//!   Proc. IEEE Ultrasonics Symposium, pp. 1615–1622.
//! - Jeong M.K., Kwon S. (2013): "A comparison study of beamforming techniques
//!   for 3D ultrasound." *J. Med. Ultrason.* 40, 395–408.

use leto::{Array3, Array4};
use moirai_parallel::{map_collect_index_with, Adaptive};

use crate::signal_processing::beamforming::three_dimensional::apodization::create_apodization_weights;
use crate::signal_processing::beamforming::three_dimensional::config::{
    Beamforming3dApodizationWindow, BeamformingConfig3D,
};
use kwavers_core::error::{KwaversError, KwaversResult};

/// Execute CPU delay-and-sum for a single 3D volume.
///
/// # Arguments
/// - `rf_data`     : RF array, shape `[frames, channels, samples, 1]`
/// - `config`      : Beamforming parameters
/// - `apodization` : Window function applied per-element
///
/// # Returns
/// 3D volume of DAS amplitude values, shape `config.volume_dims`,
/// coherently averaged over all frames (plane-wave compounding).
///
/// # Errors
/// Returns `KwaversError::InvalidInput` if the channel count does not match
/// `config.num_elements_3d`.
// Authoritative CPU DAS kernel: the active production path under default
// features and the differential-test reference baseline. Under `gpu`, the only
// non-test caller (`processing::algorithms`) is `cfg(not(gpu))`, so the lib
// build sees no caller; tests still use it. Keep it, silence dead_code on gpu.
#[cfg_attr(feature = "gpu", allow(dead_code))]
pub fn delay_and_sum_cpu(
    rf_data: &Array4<f32>,
    config: &BeamformingConfig3D,
    apodization: &Beamforming3dApodizationWindow,
) -> KwaversResult<Array3<f32>> {
    let [frames, channels, samples, _] = rf_data.shape();
    config.validate_transmit_frames(frames)?;
    let (vol_x, vol_y, vol_z) = config.volume_dims;
    let (nel_x, nel_y, nel_z) = config.num_elements_3d;
    let expected_channels = nel_x * nel_y * nel_z;

    if channels != expected_channels {
        return Err(KwaversError::InvalidInput(format!(
            "DAS CPU: channel count {channels} ≠ element count {expected_channels} \
             ({nel_x}×{nel_y}×{nel_z})"
        )));
    }
    if samples == 0 {
        return Err(KwaversError::InvalidInput(
            "DAS CPU: RF data must have at least one sample".to_owned(),
        ));
    }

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

    // Element positions, centred at the array origin.
    // Element (ex, ey, ez) → physical (x, y, z).
    let elem_pos: Vec<[f32; 3]> = (0..nel_x)
        .flat_map(|ex| {
            (0..nel_y).flat_map(move |ey| {
                (0..nel_z).map(move |ez| {
                    [
                        (nel_x as f32 - 1.0).mul_add(-0.5, ex as f32) * sx,
                        (nel_y as f32 - 1.0).mul_add(-0.5, ey as f32) * sy,
                        (nel_z as f32 - 1.0).mul_add(-0.5, ez as f32) * sz,
                    ]
                })
            })
        })
        .collect();

    // Apodization weights — flat, indexed by channel (same order as elem_pos).
    let apod_3d = create_apodization_weights((nel_x, nel_y, nel_z), apodization);
    let apod_flat: Vec<f32> = apod_3d.iter().copied().collect();

    // Safe RF accessor: returns the linearly interpolated value at fractional
    // sample index `tau_s` for channel `ch` in `frame`.  Returns 0.0 if the
    // delay falls outside the recorded window (no wrap-around — echoes from
    // very shallow voxels or elements at the boundary are silently zeroed).
    let rf_get = |frame: usize, ch: usize, tau_s: f32| -> f32 {
        if tau_s < 0.0 {
            return 0.0;
        }
        let n0 = tau_s as usize;
        let alpha = tau_s - n0 as f32;
        if n0 + 1 >= samples {
            return 0.0;
        }
        let s0 = rf_data[[frame, ch, n0, 0]];
        let s1 = rf_data[[frame, ch, n0 + 1, 0]];
        alpha.mul_add(s1 - s0, s0)
    };

    // Schedule independent voxel evaluations through the Atlas provider seam.
    let n_voxels = vol_x * vol_y * vol_z;
    let flat: Vec<f32> = map_collect_index_with::<Adaptive, _, _>(n_voxels, |v_idx| {
        let vx = v_idx / (vol_y * vol_z);
        let vy = (v_idx / vol_z) % vol_y;
        let vz = v_idx % vol_z;

        // Voxel centre in physical coordinates (origin at array centre).
        let pv = [
            (vol_x as f32 - 1.0).mul_add(-0.5, vx as f32) * dx,
            (vol_y as f32 - 1.0).mul_add(-0.5, vy as f32) * dy,
            (vol_z as f32 - 1.0).mul_add(-0.5, vz as f32) * dz,
        ];

        let mut coherent_sum = 0.0_f32;

        for frame in 0..frames {
            // Plane-wave transmit leg for this frame's steering direction:
            // τ_tx = (r_v · u) / c, shared by all receive elements.
            let u = config.transmit_direction_for_frame(frame);
            let tau_tx_s =
                (pv[0] * u[0] as f32 + pv[1] * u[1] as f32 + pv[2] * u[2] as f32) / c * fs;

            for (ch, ep) in elem_pos.iter().enumerate() {
                // Euclidean distance from element to voxel.
                let dx_ = pv[0] - ep[0];
                let dy_ = pv[1] - ep[1];
                let dz_ = pv[2] - ep[2];
                let dist = (dx_ * dx_ + dy_ * dy_ + dz_ * dz_).sqrt();

                // Round-trip delay: transmit leg + one-way receive leg.
                let tau_s = tau_tx_s + dist / c * fs;
                coherent_sum += apod_flat[ch] * rf_get(frame, ch, tau_s);
            }
        }

        // Coherent compounding average.
        coherent_sum / frames.max(1) as f32
    });

    Array3::from_shape_vec((vol_x, vol_y, vol_z), flat)
        .map_err(|e| KwaversError::InvalidInput(format!("DAS CPU: output volume shape error: {e}")))
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
#[cfg(test)]
mod tests;
