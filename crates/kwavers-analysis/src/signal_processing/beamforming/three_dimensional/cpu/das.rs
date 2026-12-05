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
mod tests {
    use super::*;
    use crate::signal_processing::beamforming::three_dimensional::config::{
        Beamforming3dApodizationWindow, BeamformingConfig3D,
    };
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
    use kwavers_core::constants::numerical::MHZ_TO_HZ;
    use leto::Array4;

    fn make_config(
        nel: (usize, usize, usize),
        elem_spacing: (f64, f64, f64),
        vol: (usize, usize, usize),
        sound_speed: f64,
        sampling_frequency: f64,
    ) -> BeamformingConfig3D {
        BeamformingConfig3D {
            num_elements_3d: nel,
            element_spacing_3d: elem_spacing,
            volume_dims: vol,
            voxel_spacing: (1e-3, 1e-3, 1e-3),
            sound_speed,
            sampling_frequency,
            ..BeamformingConfig3D::default()
        }
    }

    /// ## Theorem: Zero-delay passthrough
    ///
    /// For a 1-element array with the element at the origin and a single voxel
    /// also at the origin, the one-way receive delay τ = dist(0,0) / c = 0.
    /// With Rectangular apodization (w = 1), the DAS output equals rf[0,0,0,0].
    ///
    /// ## Proof
    /// dist(origin, origin) = 0 → τ_s = 0 · fs / c = 0.
    /// `rf_get(0, 0, 0.0)` returns rf[0,0,0,0] (alpha = 0 → no interpolation).
    /// coherent_sum = 1.0 × rf[0,0,0,0].  Division by frames = 1 gives
    /// output = rf[0,0,0,0].
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn das_single_element_zero_delay_passthrough() {
        let config = make_config(
            (1, 1, 1),
            (1e-3, 1e-3, 1e-3),
            (1, 1, 1),
            SOUND_SPEED_WATER_SIM,
            MHZ_TO_HZ,
        );
        let mut rf = Array4::<f32>::zeros((1, 1, 4, 1));
        rf[[0, 0, 0, 0]] = 7.0;

        let vol =
            delay_and_sum_cpu(&rf, &config, &Beamforming3dApodizationWindow::Rectangular).unwrap();
        assert!(
            (vol[[0, 0, 0]] - 7.0_f32).abs() < 1e-5_f32,
            "DAS zero-delay passthrough: expected 7.0, got {}",
            vol[[0, 0, 0]]
        );
    }

    /// ## Theorem: Channel-count mismatch rejected
    ///
    /// `delay_and_sum_cpu` returns `KwaversError::InvalidInput` when the RF
    /// channel axis ≠ nel_x × nel_y × nel_z.
    ///
    /// ## Proof
    /// The guard at the top of `delay_and_sum_cpu` checks `channels ==
    /// expected_channels` and short-circuits with an error otherwise.
    /// # Panics
    /// - Panics with `"expected InvalidInput, got {other:?}"`.
    ///
    #[test]
    fn das_channel_mismatch_returns_error() {
        let config = make_config(
            (1, 1, 1), // expects 1 channel
            (1e-3, 1e-3, 1e-3),
            (1, 1, 1),
            SOUND_SPEED_WATER_SIM,
            MHZ_TO_HZ,
        );
        // RF supplies 5 channels; config expects 1.
        let rf = Array4::<f32>::zeros((1, 5, 4, 1));
        let result = delay_and_sum_cpu(&rf, &config, &Beamforming3dApodizationWindow::Rectangular);
        match result.expect_err("DAS must reject channel count mismatch") {
            KwaversError::InvalidInput(msg) => {
                assert!(
                    msg.contains("channel") || msg.contains("element"),
                    "error must reference channel/element mismatch; got: {msg}"
                );
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    /// ## Theorem: Linear coherent gain
    ///
    /// With M elements all co-located at the origin and a voxel at the origin,
    /// every element contributes sample[0] with zero delay.  The DAS output equals
    /// M × rf[0,ch,0,0] / frames = M (coherent gain M, linear in element count).
    ///
    /// ## Proof
    /// element_spacing = 0 → all element positions = (0,0,0).
    /// τ_i = dist(origin, origin) / c = 0 for all i.
    /// coherent_sum = Σ_{i=0}^{M-1} 1.0 × rf[0,i,0,0] = M × 1.0 = M.
    /// output = M / frames = M.
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn das_coherent_gain_co_located_elements() {
        const M: usize = 4;
        let config = make_config(
            (1, M, 1),
            (0.0, 0.0, 0.0), // all elements co-located at origin
            (1, 1, 1),
            SOUND_SPEED_WATER_SIM,
            MHZ_TO_HZ,
        );
        let mut rf = Array4::<f32>::zeros((1, M, 4, 1));
        for ch in 0..M {
            rf[[0, ch, 0, 0]] = 1.0;
        }
        let vol =
            delay_and_sum_cpu(&rf, &config, &Beamforming3dApodizationWindow::Rectangular).unwrap();
        let expected = M as f32;
        assert!(
            (vol[[0, 0, 0]] - expected).abs() < 1e-5_f32,
            "DAS coherent gain: expected {expected}, got {}",
            vol[[0, 0, 0]]
        );
    }

    /// ## Theorem: Receive delay is geometrically correct
    ///
    /// For a 2-element z-axis array (nel_z = 2) with spacing sz, the receive
    /// delay to the origin voxel is τ = (sz/2) / c × fs.  Choosing sz such that
    /// τ is an exact integer validates that the fractional-delay interpolator
    /// reads from the correct sample and that the DAS output equals the coherent
    /// sum of two aligned pulses.
    ///
    /// ## Proof
    /// Element positions (centred): ez=0 → z = −sz/2; ez=1 → z = +sz/2.
    /// dist(origin, (0,0,−sz/2)) = sz/2.
    /// τ_s = (sz/2) / c × fs.  Set sz = 3 mm, c = 1500 m/s, fs = 1 MHz:
    /// τ_s = 1.5e-3 / 1500 × 1e6 = 1.0 (exact integer).
    /// RF: ch0[1] = ch1[1] = 5.0; all other samples = 0.
    /// DAS output = (5.0 + 5.0) / 1 frame = 10.0.
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn das_receive_delay_is_geometrically_correct() {
        let sz = 3e-3_f64; // 3 mm element z-spacing
        let c = SOUND_SPEED_WATER_SIM;
        let fs = MHZ_TO_HZ;
        // Precondition: τ is exactly 1.0 sample.
        let tau_exact = 0.5 * sz / c * fs;
        assert!(
            (tau_exact - 1.0).abs() < 1e-12,
            "test precondition: τ must equal 1.0 sample; got {tau_exact}"
        );

        let config = make_config((1, 1, 2), (1e-3, 1e-3, sz), (1, 1, 1), c, fs);
        let mut rf = Array4::<f32>::zeros((1, 2, 4, 1));
        // Pulse at sample index 1 in both channels.
        rf[[0, 0, 1, 0]] = 5.0;
        rf[[0, 1, 1, 0]] = 5.0;

        let vol =
            delay_and_sum_cpu(&rf, &config, &Beamforming3dApodizationWindow::Rectangular).unwrap();
        assert!(
            (vol[[0, 0, 0]] - 10.0_f32).abs() < 1e-4_f32,
            "DAS delay geometry: expected 10.0, got {}",
            vol[[0, 0, 0]]
        );
    }

    /// Synthesize receive RF for one point reflector INDEPENDENTLY of the
    /// beamformer: explicit time zero at the transmit event, the plane wave
    /// crossing the array reference plane (z = 0 through the array centre) at
    /// t = 0, and the true two-way travel time
    /// `t_i = (r · u)/c + |r − e_i|/c` computed here from first principles.
    ///
    /// The pulse is a Gaussian in the sample domain (σ = 1 sample) deposited
    /// around the exact fractional arrival sample. Element positions follow
    /// the documented centring convention (array centre at the origin,
    /// channel order ex-major, then ey, then ez).
    fn synthesize_point_reflector_rf(
        config: &BeamformingConfig3D,
        reflector: [f64; 3],
        direction: [f64; 3],
        n_samples: usize,
    ) -> Array4<f32> {
        let (nel_x, nel_y, nel_z) = config.num_elements_3d;
        let (sx, sy, sz) = config.element_spacing_3d;
        let c = config.sound_speed;
        let fs = config.sampling_frequency;
        let channels = nel_x * nel_y * nel_z;
        let mut rf = Array4::<f32>::zeros((1, channels, n_samples, 1));
        let tau_tx = (reflector[0] * direction[0]
            + reflector[1] * direction[1]
            + reflector[2] * direction[2])
            / c;
        let mut ch = 0_usize;
        for ex in 0..nel_x {
            for ey in 0..nel_y {
                for ez in 0..nel_z {
                    let ep = [
                        (ex as f64 - (nel_x as f64 - 1.0) / 2.0) * sx,
                        (ey as f64 - (nel_y as f64 - 1.0) / 2.0) * sy,
                        (ez as f64 - (nel_z as f64 - 1.0) / 2.0) * sz,
                    ];
                    let dist = ((reflector[0] - ep[0]).powi(2)
                        + (reflector[1] - ep[1]).powi(2)
                        + (reflector[2] - ep[2]).powi(2))
                    .sqrt();
                    let s = (tau_tx + dist / c) * fs;
                    let centre = s.round() as isize;
                    for n in (centre - 3)..=(centre + 3) {
                        if n >= 0 && (n as usize) < n_samples {
                            let g = (-((n as f64 - s).powi(2)) / 2.0).exp();
                            rf[[0, ch, n as usize, 0]] += g as f32;
                        }
                    }
                    ch += 1;
                }
            }
        }
        rf
    }

    fn argmax_voxel(vol: &Array3<f32>) -> (usize, usize, usize) {
        let [nx, ny, nz] = vol.shape();
        let mut best = (0_usize, 0_usize, 0_usize);
        let mut best_val = f32::NEG_INFINITY;
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    if vol[[x, y, z]] > best_val {
                        best_val = vol[[x, y, z]];
                        best = (x, y, z);
                    }
                }
            }
        }
        best
    }

    /// ## Acceptance: two-way time-of-flight places the reflector at its true depth
    ///
    /// A point reflector at (0, 0, +10 mm) insonified by a broadside plane
    /// wave (default configuration) must reconstruct at voxel (15, 15, 35)
    /// of a 31×31×51 volume with 1 mm voxels centred on the array (z from
    /// −25 mm to +25 mm). A receive-only delay law places the coherent peak
    /// at twice the depth (z ≈ +20 mm, voxel index ≈ 45), so this test
    /// fails on the pre-fix code by the 2× depth displacement.
    /// # Panics
    /// - Panics if the reconstructed peak is more than one voxel from the
    ///   true reflector position.
    ///
    #[test]
    fn das_point_reflector_images_at_true_depth_broadside() {
        let config = make_config(
            (5, 5, 1),
            (1e-3, 1e-3, 1e-3),
            (31, 31, 51),
            1500.0,
            10.0 * MHZ_TO_HZ,
        );
        // Reflector at (0, 0, +10 mm); broadside transmit direction +z.
        let rf = synthesize_point_reflector_rf(&config, [0.0, 0.0, 10e-3], [0.0, 0.0, 1.0], 256);
        let vol =
            delay_and_sum_cpu(&rf, &config, &Beamforming3dApodizationWindow::Rectangular).unwrap();
        let peak = argmax_voxel(&vol);
        assert!(
            peak.0.abs_diff(15) <= 1 && peak.1.abs_diff(15) <= 1 && peak.2.abs_diff(35) <= 1,
            "broadside reflector must image at voxel (15, 15, 35) ± 1, got {peak:?} \
             (z = {} mm)",
            peak.2 as f64 - 25.0
        );
    }

    /// ## Acceptance: steered plane wave images at the true position
    ///
    /// A point reflector at (6 mm, 0, +12 mm) insonified by a plane wave
    /// steered θ = 20° in the x–z plane must reconstruct at voxel
    /// (21, 15, 37). The transmit delay `(z·cos θ + x·sin θ)/c` is computed
    /// independently in the synthesis helper from θ itself. Without the
    /// transmit leg the peak is displaced axially by the missing
    /// `τ_tx ≈ 8.9 µs` (≈ 13 mm of range) and mirrored laterally.
    /// # Panics
    /// - Panics if the reconstructed peak is more than one voxel from the
    ///   true reflector position.
    ///
    #[test]
    fn das_point_reflector_images_at_true_position_steered() {
        let theta = 20.0_f64.to_radians();
        let mut config = make_config(
            (5, 5, 1),
            (1e-3, 1e-3, 1e-3),
            (31, 31, 51),
            1500.0,
            10.0 * MHZ_TO_HZ,
        );
        config.transmit_steering_angles = vec![(theta, 0.0)];
        // Reflector at (6 mm, 0, +12 mm); direction (sin θ, 0, cos θ).
        let rf = synthesize_point_reflector_rf(
            &config,
            [6e-3, 0.0, 12e-3],
            [theta.sin(), 0.0, theta.cos()],
            256,
        );
        let vol =
            delay_and_sum_cpu(&rf, &config, &Beamforming3dApodizationWindow::Rectangular).unwrap();
        let peak = argmax_voxel(&vol);
        assert!(
            peak.0.abs_diff(21) <= 1 && peak.1.abs_diff(15) <= 1 && peak.2.abs_diff(37) <= 1,
            "steered reflector must image at voxel (21, 15, 37) ± 1, got {peak:?}"
        );
    }

    #[test]
    fn compound_distinct_transmit_frames_at_the_same_reflector() {
        let theta = 20.0_f64.to_radians();
        let phi = -25.0_f64.to_radians();
        let mut config = make_config(
            (5, 5, 1),
            (1e-3, 1e-3, 1e-3),
            (31, 31, 51),
            1500.0,
            10.0 * MHZ_TO_HZ,
        );
        let reflector = [6e-3, -4e-3, 12e-3];
        config.transmit_steering_angles = vec![(0.0, 0.0), (theta, 0.0), (0.0, phi)];
        let directions = [
            [0.0, 0.0, 1.0],
            [theta.sin(), 0.0, theta.cos()],
            [0.0, phi.sin(), phi.cos()],
        ];
        let mut rf = Array4::<f32>::zeros((3, 25, 256, 1));
        for (frame, direction) in directions.into_iter().enumerate() {
            let single = synthesize_point_reflector_rf(&config, reflector, direction, 256);
            for ch in 0..25 {
                for sample in 0..256 {
                    rf[[frame, ch, sample, 0]] = single[[0, ch, sample, 0]];
                }
            }
        }
        let window = Beamforming3dApodizationWindow::Rectangular;
        let volume = delay_and_sum_cpu(&rf, &config, &window).unwrap();
        let peak = argmax_voxel(&volume);
        assert!(
            peak.0.abs_diff(21) <= 1 && peak.1.abs_diff(11) <= 1 && peak.2.abs_diff(37) <= 1,
            "compounded reflector peak: {peak:?}"
        );
        // With all 25 channels aligned in all three frames, interpolation
        // of the unit Gaussian pulses must preserve most of the coherent gain.
        assert!(volume[[21, 11, 37]] > 18.0);
        config.transmit_steering_angles.pop();
        assert!(delay_and_sum_cpu(&rf, &config, &window).is_err());
        config.transmit_steering_angles = vec![(f64::NAN, 0.0)];
        assert!(delay_and_sum_cpu(&rf, &config, &window).is_err());
    }
}
