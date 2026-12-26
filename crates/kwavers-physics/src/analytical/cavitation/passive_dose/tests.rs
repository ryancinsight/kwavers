use super::*;
use crate::acoustics::bubble_dynamics::acoustic_pressure::PressureAmplitude;

// ─── emission ────────────────────────────────────────────────────────────────

#[test]
fn emission_constant_radius_is_silent() {
    // Ṙ = 0 ⇒ R̈ = 0 ⇒ p_sc = 0 at every sample.
    let r = vec![2e-6_f64; 8];
    let rdot = vec![0.0_f64; 8];
    let p = bubble_acoustic_emission_pressure(&r, &rdot, 1e-8, 998.0, 0.05);
    assert_eq!(p.len(), 8);
    assert!(
        p.iter().all(|&x| x == 0.0),
        "silent bubble must emit nothing"
    );
}

#[test]
fn emission_matches_closed_form() {
    // Exact check of p = ρR/r_obs·(2Ṙ² + R·R̈) with hand-chosen arrays.
    // dt=1, ρ=1, r_obs=1; rdot ramps by 1 ⇒ central-diff R̈ = 1 (interior),
    // forward/backward R̈ = 1 at the ends.
    let r = vec![2.0_f64; 5];
    let rdot = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let p = bubble_acoustic_emission_pressure(&r, &rdot, 1.0, 1.0, 1.0);
    // i=0: R̈=1, Ṙ=0 → 1·2·(0 + 2·1) = 4
    assert!((p[0] - 4.0).abs() < 1e-12, "p[0]={}", p[0]);
    // i=2: R̈=1, Ṙ=2 → 1·2·(2·4 + 2·1) = 20
    assert!((p[2] - 20.0).abs() < 1e-12, "p[2]={}", p[2]);
    // i=4 (backward diff R̈=(4-3)/1=1), Ṙ=4 → 2·(2·16 + 2) = 68
    assert!((p[4] - 68.0).abs() < 1e-12, "p[4]={}", p[4]);
}

#[test]
fn emission_rejects_bad_input() {
    assert!(bubble_acoustic_emission_pressure(&[1.0], &[0.0], 1.0, 1.0, 1.0).is_empty());
    assert!(bubble_acoustic_emission_pressure(&[1.0, 2.0], &[0.0], 1.0, 1.0, 1.0).is_empty());
    assert!(bubble_acoustic_emission_pressure(&[1.0, 2.0], &[0.0, 1.0], 0.0, 1.0, 1.0).is_empty());
}

// ─── spectral band decomposition ─────────────────────────────────────────────

fn line_spectrum() -> (Vec<f64>, Vec<f64>, f64) {
    // f0 = 1 MHz, Δf = 0.1 MHz, bins 0..2.0 MHz.
    let f0 = 1.0e6;
    let freqs: Vec<f64> = (0..=20).map(|k| k as f64 * 0.1e6).collect();
    let mut psd = vec![0.0_f64; freqs.len()];
    // subharmonic 0.5 MHz (idx 5), fundamental 1.0 MHz (idx 10),
    // ultraharmonic 1.5 MHz (idx 15), harmonic 2.0 MHz (idx 20),
    // broadband 0.7 MHz (idx 7).
    psd[5] = 3.0; // sub
    psd[10] = 10.0; // fundamental
    psd[20] = 4.0; // 2f0 harmonic
    psd[15] = 2.0; // ultra
    psd[7] = 1.0; // broadband
    (freqs, psd, f0)
}

#[test]
fn bands_classify_lines_exactly() {
    let (freqs, psd, f0) = line_spectrum();
    let df = 0.1e6;
    let b = decompose_emission_spectrum(&freqs, &psd, f0, 0.04, 0.0);
    assert!(
        (b.subharmonic - 3.0 * df).abs() < 1e-3,
        "sub={}",
        b.subharmonic
    );
    assert!(
        (b.fundamental - (10.0 + 4.0) * df).abs() < 1e-3,
        "fund={}",
        b.fundamental
    );
    assert!(
        (b.ultraharmonic - 2.0 * df).abs() < 1e-3,
        "ultra={}",
        b.ultraharmonic
    );
    assert!(
        (b.broadband - 1.0 * df).abs() < 1e-3,
        "broad={}",
        b.broadband
    );
}

#[test]
fn bands_are_additive() {
    let (freqs, psd, f0) = line_spectrum();
    let b = decompose_emission_spectrum(&freqs, &psd, f0, 0.04, 0.0);
    let total_above_floor: f64 = psd.iter().sum::<f64>() * (freqs[1] - freqs[0]);
    let sum = b.fundamental + b.subharmonic + b.ultraharmonic + b.broadband;
    assert!(
        (sum - total_above_floor).abs() < 1e-6,
        "bands sum {sum} ≠ total {total_above_floor}"
    );
}

#[test]
fn bands_subtract_noise_floor() {
    let (freqs, psd, f0) = line_spectrum();
    // Floor at 10.5 exceeds every bin ⇒ all bands vanish.
    let b = decompose_emission_spectrum(&freqs, &psd, f0, 0.04, 10.5);
    assert_eq!(b.subharmonic, 0.0);
    assert_eq!(b.fundamental, 0.0);
    assert_eq!(b.ultraharmonic, 0.0);
    assert_eq!(b.broadband, 0.0);
}

#[test]
fn bands_stable_and_inertial_helpers() {
    let (freqs, psd, f0) = line_spectrum();
    let df = 0.1e6;
    let b = decompose_emission_spectrum(&freqs, &psd, f0, 0.04, 0.0);
    assert!((b.stable_emission() - (3.0 + 2.0) * df).abs() < 1e-3);
    assert!((b.inertial_emission() - 1.0 * df).abs() < 1e-3);
}

#[test]
fn bands_reject_bad_input() {
    let z = decompose_emission_spectrum(&[], &[], 1e6, 0.05, 0.0);
    assert_eq!(z.fundamental, 0.0);
    assert_eq!(z.broadband, 0.0);
}

#[test]
fn normalized_emission_spectrum_has_unit_peak() {
    let f0 = 1.0e6;
    let freqs: Vec<f64> = (10..=550).map(|k| k as f64 * 1.0e4).collect();
    let psd =
        normalized_cavitation_emission_spectrum(&freqs, f0, CavitationEmissionRegime::Stable, 30.0);
    assert_eq!(psd.len(), freqs.len());
    let peak = psd.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        (peak - 1.0).abs() < 1e-12,
        "normalized peak must be one, got {peak}"
    );
}

#[test]
fn inertial_emission_spectrum_elevates_interharmonic_floor() {
    let f0 = 1.0e6;
    let freqs: Vec<f64> = (10..=550).map(|k| k as f64 * 1.0e4).collect();
    let stable =
        normalized_cavitation_emission_spectrum(&freqs, f0, CavitationEmissionRegime::Stable, 30.0);
    let inertial = normalized_cavitation_emission_spectrum(
        &freqs,
        f0,
        CavitationEmissionRegime::Inertial,
        30.0,
    );
    let interharmonic = freqs
        .iter()
        .position(|&frequency| (frequency - 4.75e6).abs() < 1.0)
        .expect("frequency grid contains the 4.75 MHz interharmonic bin");
    assert!(
        inertial[interharmonic] > 10.0 * stable[interharmonic],
        "inertial floor {} must exceed stable floor {}",
        inertial[interharmonic],
        stable[interharmonic]
    );
}

#[test]
fn normalized_emission_spectrum_rejects_invalid_input() {
    assert!(normalized_cavitation_emission_spectrum(
        &[],
        1.0e6,
        CavitationEmissionRegime::Stable,
        30.0,
    )
    .is_empty());
    assert!(normalized_cavitation_emission_spectrum(
        &[1.0e6],
        0.0,
        CavitationEmissionRegime::Stable,
        30.0,
    )
    .is_empty());
    assert!(normalized_cavitation_emission_spectrum(
        &[f64::NAN],
        1.0e6,
        CavitationEmissionRegime::Stable,
        30.0,
    )
    .is_empty());
}

// ─── dose accumulation ───────────────────────────────────────────────────────

#[test]
fn cumulative_dose_of_constant_power_is_linear() {
    // Constant P=2 over 5 samples at dt=0.5: trapezoid is exact ⇒ D[m]=P·m·dt.
    let d = cumulative_cavitation_dose(&[2.0; 5], 0.5);
    assert_eq!(d[0], 0.0);
    for (m, &dm) in d.iter().enumerate() {
        let expected = 2.0 * m as f64 * 0.5;
        assert!((dm - expected).abs() < 1e-12, "D[{m}]={dm} ≠ {expected}");
    }
}

#[test]
fn cumulative_dose_clamps_negative_power() {
    let d = cumulative_cavitation_dose(&[0.0, -5.0, -5.0], 1.0);
    assert!(
        d.iter().all(|&x| x == 0.0),
        "negative power must not accumulate"
    );
}

#[test]
fn cumulative_dose_monotone_nondecreasing() {
    let d = cumulative_cavitation_dose(&[1.0, 3.0, 0.0, 4.0, 2.0], 0.1);
    for k in 1..d.len() {
        assert!(d[k] >= d[k - 1], "dose must not decrease at {k}");
    }
}

#[test]
fn passive_cavitation_dose_fixture_is_normalized_and_seeded() {
    let time_s = [0.0, 0.5, 1.0, 2.0, 4.0];

    let trace = passive_cavitation_dose_fixture(&time_s, 1.0, 0.1, 2.0, 7)
        .expect("valid dose fixture parameters");
    let repeated = passive_cavitation_dose_fixture(&time_s, 1.0, 0.1, 2.0, 7)
        .expect("valid dose fixture parameters");
    let shifted_seed = passive_cavitation_dose_fixture(&time_s, 1.0, 0.1, 2.0, 8)
        .expect("valid dose fixture parameters");

    assert_eq!(trace.time_s, time_s);
    assert_eq!(trace, repeated);
    assert_ne!(
        trace.inertial_trial1_dose,
        shifted_seed.inertial_trial1_dose
    );
    for (&observed, expected) in trace.stable_dose.iter().zip([0.25, 0.25, 0.5, 0.75, 1.0]) {
        assert!((observed - expected).abs() <= 1.0e-15);
    }
    assert_eq!(trace.inertial_trial1_dose.last().copied(), Some(1.0));
    assert_eq!(trace.inertial_trial2_dose.last().copied(), Some(1.0));
    for dose in [
        &trace.stable_dose,
        &trace.inertial_trial1_dose,
        &trace.inertial_trial2_dose,
    ] {
        assert!(dose.windows(2).all(|w| w[1] >= w[0]));
        assert!(dose.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }
}

#[test]
fn passive_cavitation_dose_fixture_rejects_invalid_inputs() {
    assert!(passive_cavitation_dose_fixture(&[0.0], 1.0, 0.1, 0.3, 0).is_err());
    assert!(passive_cavitation_dose_fixture(&[0.0, 1.0], 0.0, 0.1, 0.3, 0).is_err());
    assert!(passive_cavitation_dose_fixture(&[0.0, 1.0], 1.0, -0.1, 0.3, 0).is_err());
    assert!(passive_cavitation_dose_fixture(&[0.0, 1.0], 1.0, 0.1, -0.3, 0).is_err());
    assert!(passive_cavitation_dose_fixture(&[0.0, f64::NAN], 1.0, 0.1, 0.3, 0).is_err());
    assert!(passive_cavitation_dose_fixture(&[1.0, 0.0], 1.0, 0.1, 0.3, 0).is_err());
}

#[test]
fn van_cittert_zernike_coherence_matches_first_zero() {
    let source_extent_m = 1.0e-3;
    let depth_m = 40.0e-3;
    let wavelength_m = 1_500.0 / 1.0e6;
    let first_zero_m = wavelength_m * depth_m / source_extent_m;
    let coherence = van_cittert_zernike_coherence(
        &[0.0, 0.5 * first_zero_m, first_zero_m],
        source_extent_m,
        depth_m,
        wavelength_m,
    )
    .expect("valid VCZ geometry");

    assert_eq!(coherence.len(), 3);
    assert_eq!(coherence[0], 1.0);
    assert!(
        (coherence[1] - (2.0 / std::f64::consts::PI)).abs() <= 1.0e-15,
        "midpoint sinc={} expected {}",
        coherence[1],
        2.0 / std::f64::consts::PI
    );
    assert!(
        coherence[2].abs() <= 1.0e-15,
        "first-zero coherence must vanish, got {}",
        coherence[2]
    );
}

#[test]
fn van_cittert_zernike_coherence_rejects_invalid_inputs() {
    assert!(van_cittert_zernike_coherence(&[0.0], 0.0, 1.0, 1.0).is_err());
    assert!(van_cittert_zernike_coherence(&[0.0], 1.0, 0.0, 1.0).is_err());
    assert!(van_cittert_zernike_coherence(&[0.0], 1.0, 1.0, 0.0).is_err());
    assert!(van_cittert_zernike_coherence(&[f64::NAN], 1.0, 1.0, 1.0).is_err());
}

#[test]
fn therapeutic_window_indices_match_ratio_crossings() {
    let harmonic = [10.0, 10.0, 10.0, 10.0, 10.0];
    let stable = [0.0, 0.05, 0.2, 0.5, 1.0];
    let inertial = [0.0, 0.1, 0.3, 0.5, 1.2];

    let window = cavitation_therapeutic_window_indices(
        &harmonic, &stable, &inertial, 0.01, 0.1, 0.04, 1e-30,
    );

    assert_eq!(window.stable_onset_index, 2);
    assert_eq!(window.controller_cap_index, 3);
    assert_eq!(window.inertial_onset_index, 4);
}

#[test]
fn therapeutic_window_indices_use_documented_fallbacks() {
    let harmonic = [10.0, 10.0, 10.0];
    let stable = [0.0, 0.0, 0.0];
    let inertial = [0.0, 0.0, 0.0];

    let window = cavitation_therapeutic_window_indices(
        &harmonic, &stable, &inertial, 0.01, 0.1, 0.04, 1e-30,
    );

    assert_eq!(window.stable_onset_index, 0);
    assert_eq!(window.inertial_onset_index, 2);
    assert_eq!(window.controller_cap_index, 2);
}

#[test]
fn therapeutic_window_indices_ignore_invalid_samples_and_empty_inputs() {
    let harmonic = [10.0, f64::NAN, 10.0, 10.0];
    let stable = [0.0, 10.0, f64::NAN, 0.2];
    let inertial = [0.0, 10.0, f64::NAN, 0.5];

    let window = cavitation_therapeutic_window_indices(
        &harmonic, &stable, &inertial, 0.01, 0.1, 0.04, 1e-30,
    );

    assert_eq!(window.stable_onset_index, 3);
    assert_eq!(window.controller_cap_index, 3);
    assert_eq!(window.inertial_onset_index, 3);

    assert_eq!(
        cavitation_therapeutic_window_indices(&[], &[], &[], 0.01, 0.1, 0.04, 1e-30),
        CavitationTherapeuticWindow {
            stable_onset_index: 0,
            inertial_onset_index: 0,
            controller_cap_index: 0,
        }
    );
}

#[test]
fn inertial_fraction_onset_index_matches_first_total_fraction_crossing() {
    let harmonic = [10.0, 10.0, 10.0, 10.0];
    let stable = [1.0, 1.0, 1.0, 1.0];
    let inertial = [0.0, 2.0, 8.0, 20.0];

    let onset =
        cavitation_inertial_fraction_onset_index(&harmonic, &stable, &inertial, 0.4, 1e-30, 1);

    assert_eq!(onset, 2);
}

#[test]
fn inertial_fraction_onset_index_uses_fallback_and_minimum_index() {
    let harmonic = [10.0, 10.0, 10.0];
    let stable = [1.0, 1.0, 1.0];
    let inertial = [0.0, 1.0, 2.0];

    assert_eq!(
        cavitation_inertial_fraction_onset_index(&harmonic, &stable, &inertial, 0.95, 1e-30, 1,),
        2
    );
    assert_eq!(
        cavitation_inertial_fraction_onset_index(
            &harmonic[..1],
            &stable[..1],
            &inertial[..1],
            0.4,
            1e-30,
            1,
        ),
        0
    );
    assert_eq!(
        cavitation_inertial_fraction_onset_index(&[], &[], &[], 0.4, 1e-30, 1),
        0
    );
}

#[test]
fn inertial_fraction_onset_index_skips_invalid_samples() {
    let harmonic = [10.0, f64::NAN, 10.0, 10.0];
    let stable = [1.0, 1.0, f64::INFINITY, 1.0];
    let inertial = [0.0, 20.0, 20.0, 20.0];

    assert_eq!(
        cavitation_inertial_fraction_onset_index(&harmonic, &stable, &inertial, 0.4, 1e-30, 1,),
        3
    );
}

// ─── controller ──────────────────────────────────────────────────────────────

#[test]
fn controller_backs_off_on_inertial() {
    // Inertial emission over the limit ⇒ multiplicative back-off, safety first
    // even though stable is also below target.
    let next = cavitation_controller_pressure(100.0, 0.0, 5.0, 10.0, 1.0, 0.1, 10.0, 1000.0);
    assert!((next - 90.0).abs() < 1e-9, "expected 90, got {next}");
}

#[test]
fn controller_recruits_when_under_target_and_safe() {
    let next = cavitation_controller_pressure(100.0, 2.0, 0.5, 10.0, 1.0, 0.1, 10.0, 1000.0);
    assert!((next - 110.0).abs() < 1e-9, "expected 110, got {next}");
}

#[test]
fn controller_holds_inside_window() {
    let next = cavitation_controller_pressure(100.0, 12.0, 0.5, 10.0, 1.0, 0.1, 10.0, 1000.0);
    assert!(
        (next - 100.0).abs() < 1e-9,
        "expected hold at 100, got {next}"
    );
}

#[test]
fn controller_respects_pressure_clamp() {
    // Recruiting from 995 with +10% would exceed p_max=1000 ⇒ clamps.
    let next = cavitation_controller_pressure(995.0, 0.0, 0.0, 10.0, 1.0, 0.1, 10.0, 1000.0);
    assert!(
        (next - 1000.0).abs() < 1e-9,
        "expected clamp at 1000, got {next}"
    );
}

// ─── receiver / volume integration ───────────────────────────────────────────

#[test]
fn passive_point_source_rf_matches_closed_form_sample() {
    let receivers = [0.0, 0.0, 0.01];
    let out = passive_cavitation_point_source_rf(
        &receivers,
        [0.0, 0.0, 0.0],
        3,
        100_000.0,
        1_000.0,
        1_000.0,
        3.0,
    );
    assert_eq!(out.len(), 3);
    let centered_time_s: f64 = -0.01 / 1_000.0;
    let envelope_scale_s: f64 = 3.0 / (2.0 * 1_000.0);
    let envelope = (-0.5 * (centered_time_s / envelope_scale_s).powi(2)).exp();
    let expected = envelope * (std::f64::consts::TAU * 1_000.0 * centered_time_s).sin() / 0.01;
    assert!(
        (out[0] - expected).abs() < 1.0e-12,
        "p[0]={} expected {expected}",
        out[0]
    );
}

#[test]
fn passive_point_source_rf_rejects_bad_input() {
    assert!(passive_cavitation_point_source_rf(
        &[0.0, 0.0],
        [0.0, 0.0, 0.0],
        8,
        40.0e6,
        1_500.0,
        1.0e6,
        3.0,
    )
    .is_empty());
    assert!(passive_cavitation_point_source_rf(
        &[0.0, 0.0, 0.01],
        [0.0, 0.0, 0.0],
        0,
        40.0e6,
        1_500.0,
        1.0e6,
        3.0,
    )
    .is_empty());
}

#[test]
fn receiver_array_incoherent_power_sum() {
    // 2 channels × 3 bins, row-major.
    let ch = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let s = integrate_receiver_array_psd(&ch, 2, 3);
    assert_eq!(s, vec![5.0, 7.0, 9.0]);
}

#[test]
fn receiver_array_rejects_shape_mismatch() {
    assert!(integrate_receiver_array_psd(&[1.0, 2.0, 3.0], 2, 3).is_empty());
    assert!(integrate_receiver_array_psd(&[], 0, 3).is_empty());
}

#[test]
fn volume_integration_counts_masked_voxels() {
    // 4 voxels, mask selects voxels 0 and 2; source all = 2; dv = 0.5.
    let source = vec![2.0, 2.0, 2.0, 2.0];
    let mask = vec![1.0, 0.0, 1.0, 0.0];
    let e = emission_energy_in_volume(&source, &mask, 0.5);
    assert!((e - (2.0 + 2.0) * 0.5).abs() < 1e-12, "E={e}");
}

#[test]
fn volume_integration_clamps_negative_source() {
    let source = vec![-3.0, 5.0];
    let mask = vec![1.0, 1.0];
    let e = emission_energy_in_volume(&source, &mask, 1.0);
    assert!((e - 5.0).abs() < 1e-12, "negative source must clamp: E={e}");
}

#[test]
fn volume_integration_rejects_bad_input() {
    assert_eq!(emission_energy_in_volume(&[1.0], &[1.0, 2.0], 1.0), 0.0);
    assert_eq!(emission_energy_in_volume(&[1.0], &[1.0], 0.0), 0.0);
}

// ─── true adaptive Keller–Miksis emission simulation ─────────────────────────

fn base_drive(drive_amp_pa: PressureAmplitude, r0_m: f64) -> BubbleDriveConfig {
    BubbleDriveConfig {
        r0_m,
        p0_pa: 101_325.0,
        rho: 998.0,
        c_liquid: 1481.0,
        mu: 1.0e-3,
        sigma: 0.0725,
        pv: 2330.0,
        gamma: 1.4,
        drive_freq_hz: 1.0e6,
        drive_amp_pa,
        n_cycles: 8.0,
        n_out: 1024,
        r_obs_m: 5.0e-2,
        thermal_effects: false,
    }
}

#[test]
fn simulate_low_drive_is_finite_and_near_equilibrium() {
    // Gentle drive: bubble oscillates mildly, stays finite, no violent collapse.
    let tr = simulate_bubble_emission(&base_drive(PressureAmplitude::from_pascals(20.0e3), 2.0e-6));
    assert!(tr.converged, "low-drive sim should converge");
    assert_eq!(tr.time.len(), tr.emission.len());
    assert!(tr.emission.iter().all(|x| x.is_finite()));
    assert!(tr.radius.iter().all(|&r| r > 0.0 && r.is_finite()));
    // Mild drive ⇒ modest compression.
    assert!(
        tr.max_compression < 5.0,
        "low drive over-compressed: {}",
        tr.max_compression
    );
}

#[test]
fn simulate_survives_strong_inertial_drive() {
    // Strong drive that blows up a fixed-step RK4: the adaptive solver must
    // keep R(t) finite and positive (it may report non-convergence at the
    // stiffest collapse, but must not return NaN/Inf samples).
    let tr = simulate_bubble_emission(&base_drive(
        PressureAmplitude::from_pascals(800.0e3),
        2.0e-6,
    ));
    assert!(
        tr.time.len() >= 2,
        "should produce at least the seed samples"
    );
    assert!(
        tr.radius.iter().all(|&r| r.is_finite() && r > 0.0),
        "radii must stay finite/positive under adaptive stepping"
    );
    assert!(
        tr.emission.iter().all(|x| x.is_finite()),
        "emission must stay finite"
    );
}

#[test]
fn simulate_stronger_drive_increases_compression_and_emission() {
    let weak =
        simulate_bubble_emission(&base_drive(PressureAmplitude::from_pascals(40.0e3), 2.0e-6));
    let strong = simulate_bubble_emission(&base_drive(
        PressureAmplitude::from_pascals(150.0e3),
        2.0e-6,
    ));
    let energy = |t: &BubbleEmissionTrace| t.emission.iter().map(|x| x * x).sum::<f64>();
    assert!(
        strong.max_compression >= weak.max_compression,
        "stronger drive should compress at least as much"
    );
    assert!(
        energy(&strong) > energy(&weak),
        "stronger drive should radiate more emission energy"
    );
}

#[test]
fn simulate_rejects_bad_input() {
    let bad = simulate_bubble_emission(&base_drive(PressureAmplitude::from_pascals(50e3), -1.0e-6));
    assert!(!bad.converged);
}

#[test]
fn thermal_effects_no_runaway_expansion() {
    // Regression (KW-PHYS-002): with full gas thermodynamics + mass transfer
    // enabled, a 3 µm bubble at 800 kPa previously blew up to ~mm scale
    // (Rmax/R0 = 125 over 8 cycles). The cause was the saturation pressure
    // in update_mass_transfer being evaluated at the bulk gas temperature:
    // during collapse T exceeds the critical temperature, p_sat clamps at
    // the critical pressure (22.06 MPa), and the flux drives evaporation
    // instead of condensation. The fix evaluates p_sat at the liquid wall
    // temperature (Kreider et al. 2011, JASA 130:3511, Eq. 15); the
    // bubble now stays periodic at Rmax/R0 ≈ 4 (see the four-way
    // regression test below). A real inertial expansion is at most
    // ~10–20× R₀.
    let mut cfg = base_drive(PressureAmplitude::from_pascals(800.0e3), 3.0e-6);
    cfg.thermal_effects = true;
    cfg.n_cycles = 8.0;
    let tr = simulate_bubble_emission(&cfg);
    let rmax = tr.radius.iter().cloned().fold(0.0_f64, f64::max);
    assert!(
        rmax.is_finite() && rmax < 100.0 * cfg.r0_m,
        "thermal mass-transfer runaway: Rmax={rmax:.3e} m (R0={:.1e})",
        cfg.r0_m
    );
}

/// Diagnostic harness for KW-PHYS-002: drive one bubble with independent
/// thermal / mass-transfer flags and report, per cycle, Rmax/R0, the peak gas
/// temperature, and the vapor molecule count (n_gas is constant — only vapor
/// changes). Returns (per-cycle Rmax/R0, per-cycle T_max [K], per-cycle
/// n_vapor at cycle end, n_gas, converged).
fn four_way_run(thermal: bool, mass: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, bool) {
    use crate::acoustics::bubble_dynamics::adaptive_integration::{
        AdaptiveBubbleConfig, AdaptiveBubbleIntegrator,
    };
    use crate::acoustics::bubble_dynamics::bubble_state::{BubbleParameters, BubbleState};
    use crate::acoustics::bubble_dynamics::keller_miksis::KellerMiksisModel;
    use kwavers_core::constants::numerical::TWO_PI;

    let r0 = 3.0e-6;
    let freq = 1.0e6;
    let amp = 800.0e3;
    let period = 1.0 / freq;
    let omega = TWO_PI * freq;
    let params = BubbleParameters {
        r0,
        p0: 101_325.0,
        rho_liquid: 998.0,
        c_liquid: 1481.0,
        mu_liquid: 1.0e-3,
        sigma: 0.0725,
        pv: 2330.0,
        gamma: 1.4,
        driving_frequency: freq,
        driving_amplitude: PressureAmplitude::from_pascals(amp),
        initial_gas_pressure: 101_325.0,
        use_compressibility: true,
        use_thermal_effects: thermal,
        use_mass_transfer: mass,
        ..BubbleParameters::default()
    };
    let model = KellerMiksisModel::new(params.clone());
    let base_cfg = AdaptiveBubbleConfig::default();
    let int_cfg = AdaptiveBubbleConfig {
        dt_max: (period / 200.0)
            .min(base_cfg.dt_max)
            .max(base_cfg.dt_min * 10.0),
        ..base_cfg
    };
    let mut integrator = AdaptiveBubbleIntegrator::new(&model, int_cfg);
    let mut state = BubbleState::new(&params);
    let dt_main = period / 200.0;
    let mut rmax_cycles = Vec::new();
    let mut tmax_cycles = Vec::new();
    let mut nvapor_cycles = Vec::new();
    let n_gas = state.n_gas;
    let mut converged = true;
    for cycle in 0..8 {
        let mut rmax = 0.0f64;
        let mut tmax = 0.0f64;
        for step in 0..200 {
            let t = (cycle * 200 + step) as f64 * dt_main;
            let (p_ac, dp_dt) = PressureAmplitude::from_pascals(amp).sample(omega, t, 0.0);
            if integrator
                .integrate_adaptive(&mut state, p_ac, dp_dt, dt_main, t)
                .is_err()
                || !state.radius.is_finite()
            {
                converged = false;
                break;
            }
            rmax = rmax.max(state.radius);
            tmax = tmax.max(state.temperature);
        }
        rmax_cycles.push(rmax / r0);
        tmax_cycles.push(tmax);
        nvapor_cycles.push(state.n_vapor);
        if !converged {
            break;
        }
    }
    (rmax_cycles, tmax_cycles, nvapor_cycles, n_gas, converged)
}

#[test]
fn kw_phys_002_four_way_split_no_runaway() {
    // KW-PHYS-002 regression: the thermal + mass-transfer coupling must
    // stay bounded at (3 µm, 800 kPa, 1 MHz, 8 cycles) in all four
    // combinations. Before the fix the both-on case grew linearly at
    // ~+16 R0 per cycle to Rmax/R0 = 125.1 with vapour accumulating
    // 9.2e13 → 7.1e16 molecules; after the fix (p_sat evaluated at the
    // liquid wall temperature — Kreider et al. 2011, JASA 130:3511,
    // Eq. 15) the both-on case is periodic at Rmax/R0 ≈ 4.0 with vapour
    // oscillating at ~1e9 molecules (molar fraction ~20%, cf. the
    // ~14% trapped vapour in Storey & Szeri 2000). Measured post-fix
    // maxima: off/off 4.2, on/off 4.0, off/on 4.2, on/on 4.0.
    //
    // NOTE: the integrator truncates the non-runaway cases at the stiff
    // inertial collapse (converged = false after cycle 2–3); that is
    // pre-existing behaviour, not part of this regression — the maxima
    // are captured before truncation, and no assertion is made on
    // convergence here.
    let mut maxima = [0.0f64; 4];
    let mut both_on_vapor: Vec<f64> = Vec::new();
    let mut both_on_gas = 0.0f64;
    for (i, (thermal, mass)) in [(false, false), (true, false), (false, true), (true, true)]
        .iter()
        .enumerate()
    {
        let (rmax, _tmax, nvap, n_gas, _converged) = four_way_run(*thermal, *mass);
        assert!(
            rmax.iter().all(|x| x.is_finite()),
            "thermal={thermal} mass={mass}: non-finite Rmax"
        );
        maxima[i] = rmax.iter().cloned().fold(0.0_f64, f64::max);
        if *thermal && *mass {
            both_on_vapor = nvap;
            both_on_gas = n_gas;
        }
        eprintln!(
            "KW-PHYS-002 thermal={thermal} mass={mass}: Rmax/R0 max = {:.1}",
            maxima[i]
        );
    }
    // Adiabatic reference (both off) for the factor-of-two bound.
    let adiabatic = maxima[0];
    for (i, m) in maxima.iter().enumerate() {
        assert!(
            *m < 20.0,
            "combination {i}: Rmax/R0 = {m:.1}, expected ≲ 20 (KW-PHYS-002)"
        );
    }
    assert!(
        maxima[3] < 2.0 * adiabatic,
        "both-on Rmax/R0 = {:.1}, expected within 2× of adiabatic {:.1}",
        maxima[3],
        adiabatic
    );
    // No secular vapour accumulation in the both-on case: the final
    // cycle-end vapour count must stay within 3× of the first cycle's.
    assert!(
        !both_on_vapor.is_empty() && both_on_vapor[0] > 0.0,
        "both-on case must evaporate vapour in the first cycle"
    );
    let first = both_on_vapor[0];
    let last = *both_on_vapor.last().unwrap();
    assert!(
        last < 3.0 * first,
        "both-on vapour accumulated: first cycle {first:.3e}, last {last:.3e} (KW-PHYS-002)"
    );
    // Trapped vapour fraction at the final cycle end stays in the
    // literature range (~14–33% molar at collapse, Storey & Szeri
    // 2000; Toegel et al. 2000) — well below a runaway-dominated
    // composition.
    let frac = last / (both_on_gas + last);
    assert!(
        frac < 0.5,
        "both-on trapped vapour fraction {frac:.2}, expected < 0.5 (KW-PHYS-002)"
    );
}

fn base_shell(drive_amp_pa: PressureAmplitude, r0_m: f64) -> ShellDriveConfig {
    ShellDriveConfig {
        r0_m,
        p0_pa: 101_325.0,
        rho: 998.0,
        c_liquid: 1481.0,
        mu: 1.0e-3,
        gamma: 1.4,
        drive_freq_hz: 1.0e6,
        drive_amp_pa,
        n_cycles: 10.0,
        steps_per_cycle: 2000,
        n_out: 4096,
        r_obs_m: 5.0e-2,
        chi: 0.5,
        shell_viscosity: 0.5,
        shell_thickness: 3.0e-9,
        sigma_initial: 0.04,
    }
}

#[test]
fn undriven_coated_bubble_stays_at_rest() {
    // The gas pressure balances ambient and capillary pressure at R0, so
    // nothing may move the wall, integration error included.
    for sigma_initial in [0.0, 0.04, 0.07] {
        let mut cfg = base_shell(PressureAmplitude::from_pascals(0.0), 2.0e-6);
        cfg.sigma_initial = sigma_initial;
        let tr = simulate_coated_bubble_emission(&cfg);
        assert!(tr.converged);
        let drift = tr
            .radius
            .iter()
            .map(|r| (r / cfg.r0_m - 1.0).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            drift < 1e-12,
            "sigma_initial={sigma_initial}: |R/R0 - 1| reached {drift:e}"
        );
    }
}

#[test]
fn coated_bubble_trajectory_matches_reference_through_collapse() {
    // Reference R/R0 for the Marmottant (2005, eq. 3) balance WITH the
    // acoustic radiation-damping factor (1 − 3γṘ/c) multiplying p_gas
    // (R0 = 2 µm, 300 kPa at 1 MHz, χ = 0.5, σ_initial = 0.04, κ_s = 3μ_s·d,
    // c = 1481 m/s). Independently verified against a fixed-step RK4 solve at
    // Δt = 0.05 ns (and scipy Radau in #2274: R_min/R0 = 0.125668 at 4.519 µs,
    // R_max/R0 = 3.7308, max |Ṙ| = 695.2 m/s = Mach 0.469, R/R0(3 µs) = 3.2376).
    let cfg = base_shell(PressureAmplitude::from_pascals(300.0e3), 2.0e-6);
    let tr = simulate_coated_bubble_emission(&cfg);
    assert!(tr.converged, "trace ended at {:?} s", tr.time.last());
    // 10 cycles × 2000 grid points at stride 4: a 2 ns sample spacing.
    assert_eq!(tr.time.len(), 5001);
    for (index, expected) in [
        (125, 0.738_400_82),
        (250, 0.912_336_37),
        (500, 2.607_454_80),
        (690, 0.542_140_18),
        (750, 1.451_302_93),
        (1000, 2.942_492_19),
        (1500, 3.237_603_50),
        (2500, 3.402_720_11),
    ] {
        let ratio = tr.radius[index] / cfg.r0_m;
        assert!(
            (ratio - expected).abs() < 1e-4 * expected,
            "R/R0 at {:.3} µs: {ratio}, reference {expected}",
            tr.time[index] * 1e6
        );
    }
    let r_min_over_r0 = tr.radius.iter().copied().fold(f64::INFINITY, f64::min) / cfg.r0_m;
    let r_max_over_r0 = tr.radius.iter().copied().fold(0.0_f64, f64::max) / cfg.r0_m;
    assert!(
        (r_min_over_r0 - 0.153_324).abs() < 1e-3,
        "2 ns-sampled R_min/R0 = {r_min_over_r0}, expected ~0.1533 (continuous min 0.1257 at 4.519 µs)"
    );
    assert!(
        (r_max_over_r0 - 3.730_8).abs() < 2e-2,
        "R_max/R0 = {r_max_over_r0}, expected ~3.7308 (Marmottant 2005 eq. 3)"
    );
    assert!(
        tr.max_mach < 0.6,
        "radiation-damped wall Mach should stay subsonic (~0.469), got {}",
        tr.max_mach
    );
}

#[test]
fn sparse_output_of_a_long_drive_completes() {
    // 1000 cycles between samples take more than 100 000 integrator steps.
    let mut cfg = base_shell(PressureAmplitude::from_pascals(100.0e3), 2.0e-6);
    cfg.n_cycles = 2000.0;
    cfg.steps_per_cycle = 10;
    cfg.n_out = 2;
    let tr = simulate_coated_bubble_emission(&cfg);
    assert!(tr.converged, "trace ended at {:?} s", tr.time.last());
    assert_eq!(tr.time.len(), 3);
    // With the Marmottant (2005, eq. 3) radiation-damping factor (1 − 3γṘ/c),
    // the motion settles to one cycle per drive period with R/R0 = 1.26112212
    // at the start of every cycle (verified at 40 and 50 cycles with Δt = 0.5 ns RK4).
    for (time, radius) in tr.time.iter().zip(&tr.radius).skip(1) {
        let ratio = radius / cfg.r0_m;
        assert!(
            (ratio - 1.261_122_12).abs() < 1e-5,
            "R/R0 at {time:e} s: {ratio}"
        );
    }
}

#[test]
fn simulate_coated_bubble_emission_honors_cfg_gamma() {
    // Issue #2275: cfg.gamma was previously written to BubbleParameters.gamma
    // and silently ignored because EncapsulatedShellModel::acceleration read
    // state.gas_species.gamma() (defaulting to Air = 1.4).
    let mut cfg_air = base_shell(PressureAmplitude::from_pascals(100.0e3), 2.0e-6);
    cfg_air.gamma = 1.4;
    let mut cfg_pfc = cfg_air;
    cfg_pfc.gamma = 1.07;

    let tr_air = simulate_coated_bubble_emission(&cfg_air);
    let tr_pfc = simulate_coated_bubble_emission(&cfg_pfc);
    assert!(tr_air.converged && tr_pfc.converged);

    let r_min_air = tr_air.radius.iter().copied().fold(f64::INFINITY, f64::min) / cfg_air.r0_m;
    let r_min_pfc = tr_pfc.radius.iter().copied().fold(f64::INFINITY, f64::min) / cfg_pfc.r0_m;
    assert!(
        r_min_pfc < r_min_air - 0.05,
        "lower γ (1.07) must compress deeper than air (1.4): r_min_pfc={r_min_pfc}, r_min_air={r_min_air}"
    );
}

#[test]
fn simulate_bubble_emission_honors_cfg_gamma() {
    // Issue #2275: simulate_bubble_emission must honor cfg.gamma rather than
    // silently integrating with GasSpecies::Air (1.4).
    let cfg_air = BubbleDriveConfig {
        r0_m: 2.0e-6,
        p0_pa: 101_325.0,
        rho: 998.0,
        c_liquid: 1481.0,
        mu: 1.0e-3,
        sigma: 0.0728,
        pv: 2338.8,
        gamma: 1.4,
        drive_freq_hz: 1.0e6,
        drive_amp_pa: PressureAmplitude::from_pascals(100.0e3),
        n_cycles: 3.0,
        n_out: 300,
        r_obs_m: 5.0e-2,
        thermal_effects: false,
    };
    let cfg_pfc = BubbleDriveConfig {
        gamma: 1.07,
        ..cfg_air
    };

    let tr_air = simulate_bubble_emission(&cfg_air);
    let tr_pfc = simulate_bubble_emission(&cfg_pfc);
    assert!(tr_air.converged && tr_pfc.converged);

    let r_min_air = tr_air.radius.iter().copied().fold(f64::INFINITY, f64::min) / cfg_air.r0_m;
    let r_min_pfc = tr_pfc.radius.iter().copied().fold(f64::INFINITY, f64::min) / cfg_pfc.r0_m;
    assert!(
        r_min_pfc < r_min_air - 0.02,
        "lower γ (1.07) must compress deeper than air (1.4): r_min_pfc={r_min_pfc}, r_min_air={r_min_air}"
    );
}

#[test]
fn simulate_bubble_emission_thermal_with_isothermal_gamma_is_finite() {
    let cfg = BubbleDriveConfig {
        r0_m: 2.0e-6,
        p0_pa: 101_325.0,
        rho: 998.0,
        c_liquid: 1481.0,
        mu: 1.0e-3,
        sigma: 0.0728,
        pv: 2338.8,
        gamma: 1.0,
        drive_freq_hz: 1.0e6,
        drive_amp_pa: PressureAmplitude::from_pascals(100.0e3),
        n_cycles: 3.0,
        n_out: 300,
        r_obs_m: 5.0e-2,
        thermal_effects: true,
    };
    let tr = simulate_bubble_emission(&cfg);
    assert!(tr.converged, "thermal + gamma=1.0 should converge");
    assert!(
        tr.radius.iter().all(|r| r.is_finite() && *r > 0.0)
            && tr.emission.iter().all(|e| e.is_finite()),
        "thermal + gamma=1.0 must produce finite radius and emission"
    );
}

#[test]
fn emission_simulators_reject_invalid_gamma() {
    let good_shell = base_shell(PressureAmplitude::from_pascals(100.0e3), 2.0e-6);
    let good_free = BubbleDriveConfig {
        r0_m: 2.0e-6,
        p0_pa: 101_325.0,
        rho: 998.0,
        c_liquid: 1481.0,
        mu: 1.0e-3,
        sigma: 0.0728,
        pv: 2338.8,
        gamma: 1.4,
        drive_freq_hz: 1.0e6,
        drive_amp_pa: PressureAmplitude::from_pascals(100.0e3),
        n_cycles: 3.0,
        n_out: 300,
        r_obs_m: 5.0e-2,
        thermal_effects: false,
    };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.4] {
        let mut s_cfg = good_shell;
        s_cfg.gamma = bad;
        let tr_s = simulate_coated_bubble_emission(&s_cfg);
        assert!(
            !tr_s.converged && tr_s.time.is_empty(),
            "coated accepted gamma = {bad} (converged={}, len={})",
            tr_s.converged,
            tr_s.time.len()
        );
        let mut f_cfg = good_free;
        f_cfg.gamma = bad;
        let tr_f = simulate_bubble_emission(&f_cfg);
        assert!(
            !tr_f.converged && tr_f.time.is_empty(),
            "free accepted gamma = {bad} (converged={}, len={})",
            tr_f.converged,
            tr_f.time.len()
        );
    }
}

#[test]
fn coated_emission_rejects_an_unusable_drive() {
    let good = base_shell(PressureAmplitude::from_pascals(100.0e3), 2.0e-6);
    let rejects = |what: &str, cfg: ShellDriveConfig| {
        let tr = simulate_coated_bubble_emission(&cfg);
        assert!(!tr.converged && tr.time.is_empty(), "{what} accepted");
    };
    for bad in [f64::INFINITY, f64::NAN, 0.0, -1.0] {
        let mut cfg = good;
        cfg.drive_freq_hz = bad;
        rejects(&format!("drive_freq_hz = {bad}"), cfg);
        cfg = good;
        cfg.n_cycles = bad;
        rejects(&format!("n_cycles = {bad}"), cfg);
        cfg = good;
        cfg.r0_m = bad;
        rejects(&format!("r0_m = {bad}"), cfg);
        cfg = good;
        cfg.r_obs_m = bad;
        rejects(&format!("r_obs_m = {bad}"), cfg);
    }
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let mut cfg = good;
        cfg.drive_amp_pa = PressureAmplitude::from_pascals(bad);
        rejects(&format!("drive_amp_pa = {bad}"), cfg);
    }
}

// Measured 2026-08-22: 3.7 s — fits the default suite; the previous bare
// ignore predates the nextest budget. Re-enabled.
#[test]
fn probe_coated_subharmonic() {
    let f0 = 1.0e6;
    let frac = |emit: &[f64], dt: f64| -> (f64, f64, f64) {
        let (fr, psd) = hann_windowed_power_spectrum(emit, dt, emit.len());
        let b = decompose_emission_spectrum(&fr, &psd, f0, 0.1, 0.0);
        let tot = b.fundamental + b.subharmonic + b.ultraharmonic + b.broadband + 1e-30;
        (
            b.subharmonic / tot,
            b.ultraharmonic / tot,
            b.broadband / tot,
        )
    };
    for r0u in [1.0, 2.0, 3.0, 4.0] {
        for pa in [80e3, 150e3, 300e3, 500e3] {
            for chi in [0.25, 0.5, 1.0] {
                let mut c = base_shell(PressureAmplitude::from_pascals(pa), r0u * 1e-6);
                c.chi = chi;
                let tr = simulate_coated_bubble_emission(&c);
                let dt = tr.time[1] - tr.time[0];
                let (s, u, b) = frac(&tr.emission, dt);
                eprintln!(
                    "r0={r0u}um pa={:.0}kPa chi={chi} -> sub={:.1}% ultra={:.1}% broad={:.1}% maxC={:.1}",
                    pa / 1e3, s * 100.0, u * 100.0, b * 100.0, tr.max_compression
                );
            }
        }
    }
}

#[test]
fn coated_bubble_emission_is_finite() {
    let tr = simulate_coated_bubble_emission(&base_shell(
        PressureAmplitude::from_pascals(100.0e3),
        2.0e-6,
    ));
    assert!(tr.converged, "shell sim should converge at clinical drive");
    assert_eq!(tr.time.len(), tr.emission.len());
    assert!(tr.emission.iter().all(|x| x.is_finite()));
    assert!(tr.radius.iter().all(|&r| r > 0.0 && r.is_finite()));
}

/// Shell buckling lowers the subharmonic threshold: Sijl et al. (2010), J.
/// Acoust. Soc. Am. 128(5), 3239–3252, measured f₀/2 oscillation from
/// lipid-coated bubbles at a few kPa when driven near twice their resonance,
/// and explained it with Marmottant's elasticity change at the buckling radius.
///
/// A 3.8 µm bubble at 2.4 MHz and 40 kPa is in that regime. A shell that rests
/// at its buckling radius (σ(R₀) = 0) period-doubles there. The same shell
/// resting mid-way between buckling and rupture (σ(R₀) = σ_water/2) stays on
/// the linear elastic branch, and a free bubble is below its own threshold.
#[test]
fn buckling_shell_emits_subharmonic_above_tense_shell_and_free_bubble() {
    let f0 = 2.4e6;
    let r0 = 3.8e-6;
    let drive = PressureAmplitude::from_pascals(40.0e3);
    let subharmonic_fraction = |trace: &BubbleEmissionTrace| -> f64 {
        assert!(trace.converged);
        let dt = trace.time[1] - trace.time[0];
        let (freqs, psd) = hann_windowed_power_spectrum(&trace.emission, dt, trace.emission.len());
        let bands = decompose_emission_spectrum(&freqs, &psd, f0, 0.1, 0.0);
        bands.subharmonic
            / (bands.fundamental + bands.subharmonic + bands.ultraharmonic + bands.broadband)
    };
    let coated = |sigma_initial: f64| {
        let mut config = base_shell(drive, r0);
        config.drive_freq_hz = f0;
        config.n_cycles = 40.0;
        config.steps_per_cycle = 1000;
        config.chi = 2.5;
        // Shell dilatational viscosity κ_s = 3·μ_s·d = 6e-9 kg/s.
        config.shell_viscosity = 6.0e-9 / (3.0 * config.shell_thickness);
        config.sigma_initial = sigma_initial;
        subharmonic_fraction(&simulate_coated_bubble_emission(&config))
    };
    let mut free = base_drive(drive, r0);
    free.drive_freq_hz = f0;
    free.n_cycles = 40.0;
    free.n_out = 4096;

    let buckling = coated(0.0);
    let tense = coated(0.036);
    let free = subharmonic_fraction(&simulate_bubble_emission(&free));
    // Measured 0.30, 2.0e-3 and 3.3e-3. The margins state the regime, not the
    // digits.
    assert!(buckling > 0.1, "buckling shell fraction {buckling}");
    assert!(
        buckling > 10.0 * free,
        "buckling shell {buckling} against free bubble {free}"
    );
    assert!(
        buckling > 50.0 * tense,
        "buckling shell {buckling} against tense shell {tense}"
    );
}

#[test]
fn population_emission_returns_finite_band_spectrum() {
    let result = simulate_population_emission(PopulationEmissionInput {
        drive_pa: 80.0e3,
        f0_hz: 1.0e6,
        n_bubbles: 2,
        seed: 7,
        r0_median_m: 2.0e-6,
        r0_sigma_ln: 0.05,
        n_cycles: 2.0,
        n_out: 96,
        r_obs_m: 5.0e-2,
        rel_halfwidth: 0.12,
        noise_floor: 0.0,
        thermal_effects: false,
        medium: PopulationMedium {
            p0_pa: 101_325.0,
            rho: 998.0,
            c_liquid: 1481.0,
            mu: 1.0e-3,
            sigma: 0.0725,
            pv: 2330.0,
            gamma: 1.4,
        },
        shell: PopulationShell {
            coated: true,
            chi: 0.5,
            shell_viscosity: 0.5,
            shell_thickness: 3.0e-9,
            sigma_initial: 0.04,
            steps_per_cycle: 160,
        },
    })
    .expect("finite population-emission input is valid");

    assert!(result.n_active > 0);
    assert_eq!(result.freqs_hz.len(), result.psd.len());
    assert!(result.freqs_hz.len() > 1);
    assert!(result.freqs_hz.windows(2).all(|w| w[0] < w[1]));
    assert!(result
        .psd
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0));
    assert!(
        result.bands.fundamental
            + result.bands.subharmonic
            + result.bands.ultraharmonic
            + result.bands.broadband
            > 0.0
    );
    assert!(result.max_compression >= 1.0);
    assert!(result.max_mach >= 0.0);
}

#[test]
fn population_emission_rejects_invalid_distribution() {
    assert_eq!(
        simulate_population_emission(PopulationEmissionInput {
            drive_pa: 80.0e3,
            f0_hz: 1.0e6,
            n_bubbles: 0,
            seed: 7,
            r0_median_m: 2.0e-6,
            r0_sigma_ln: 0.05,
            n_cycles: 2.0,
            n_out: 96,
            r_obs_m: 5.0e-2,
            rel_halfwidth: 0.12,
            noise_floor: 0.0,
            thermal_effects: false,
            medium: PopulationMedium {
                p0_pa: 101_325.0,
                rho: 998.0,
                c_liquid: 1481.0,
                mu: 1.0e-3,
                sigma: 0.0725,
                pv: 2330.0,
                gamma: 1.4,
            },
            shell: PopulationShell {
                coated: false,
                chi: 0.5,
                shell_viscosity: 0.5,
                shell_thickness: 3.0e-9,
                sigma_initial: 0.04,
                steps_per_cycle: 160,
            },
        }),
        None
    );
}

#[test]
fn population_emission_sweep_returns_band_vectors() {
    let sweep = population_emission_sweep(PopulationEmissionSweepInput {
        pressures_pa: &[70.0e3, 80.0e3],
        f0_hz: 1.0e6,
        n_bubbles: 2,
        seed: 13,
        r0_median_m: 2.0e-6,
        r0_sigma_ln: 0.05,
        n_cycles: 2.0,
        n_out: 96,
        r_obs_m: 5.0e-2,
        rel_halfwidth: 0.12,
        noise_floor: 0.0,
        thermal_effects: false,
        medium: PopulationMedium {
            p0_pa: 101_325.0,
            rho: 998.0,
            c_liquid: 1481.0,
            mu: 1.0e-3,
            sigma: 0.0725,
            pv: 2330.0,
            gamma: 1.4,
        },
        shell: PopulationShell {
            coated: true,
            chi: 0.5,
            shell_viscosity: 0.5,
            shell_thickness: 3.0e-9,
            sigma_initial: 0.04,
            steps_per_cycle: 160,
        },
    })
    .expect("finite population sweep input is valid");

    assert_eq!(sweep.harmonic.len(), 2);
    assert_eq!(sweep.subharmonic.len(), 2);
    assert_eq!(sweep.ultraharmonic.len(), 2);
    assert_eq!(sweep.stable.len(), 2);
    assert_eq!(sweep.inertial.len(), 2);
    assert_eq!(sweep.signal.len(), 2);
    assert_eq!(sweep.n_active.len(), 2);
    for i in 0..2 {
        assert!(sweep.n_active[i] > 0);
        assert!(
            (sweep.stable[i] - (sweep.subharmonic[i] + sweep.ultraharmonic[i])).abs()
                <= f64::EPSILON * sweep.stable[i].max(1.0)
        );
        assert!(
            (sweep.signal[i] - (sweep.stable[i] + sweep.inertial[i])).abs()
                <= f64::EPSILON * sweep.signal[i].max(1.0)
        );
        assert!([
            sweep.harmonic[i],
            sweep.subharmonic[i],
            sweep.ultraharmonic[i],
            sweep.stable[i],
            sweep.inertial[i],
            sweep.signal[i],
            sweep.max_compression[i],
            sweep.max_mach[i],
        ]
        .into_iter()
        .all(|value| value.is_finite() && value >= 0.0));
    }
}

#[test]
fn population_emission_sweep_rejects_invalid_pressure_axis() {
    assert_eq!(
        population_emission_sweep(PopulationEmissionSweepInput {
            pressures_pa: &[80.0e3, f64::NAN],
            f0_hz: 1.0e6,
            n_bubbles: 1,
            seed: 13,
            r0_median_m: 2.0e-6,
            r0_sigma_ln: 0.05,
            n_cycles: 2.0,
            n_out: 96,
            r_obs_m: 5.0e-2,
            rel_halfwidth: 0.12,
            noise_floor: 0.0,
            thermal_effects: false,
            medium: PopulationMedium {
                p0_pa: 101_325.0,
                rho: 998.0,
                c_liquid: 1481.0,
                mu: 1.0e-3,
                sigma: 0.0725,
                pv: 2330.0,
                gamma: 1.4,
            },
            shell: PopulationShell {
                coated: false,
                chi: 0.5,
                shell_viscosity: 0.5,
                shell_thickness: 3.0e-9,
                sigma_initial: 0.04,
                steps_per_cycle: 160,
            },
        }),
        None
    );
}

#[test]
fn volume_emission_spectrum_integrates_radius_population() {
    let spectrum = volume_emission_spectrum(VolumeEmissionSpectrumInput {
        drive_pa: 20.0e3,
        f0_hz: 1.0e6,
        r0_population_m: &[1.5e-6, 2.0e-6],
        medium: VolumeSpectrumMedium {
            p0_pa: 101_325.0,
            rho: 998.0,
            sigma: 0.0725,
            gamma: 1.4,
            mu: 1.0e-3,
            pv_pa: 2330.0,
            c_liquid: 1481.0,
            xi_s: 0.0,
        },
        n_cycles: 2.0,
        steps_per_cycle: 64,
        r_obs_m: 5.0e-2,
        n_fft: 64,
        transient_fraction: 0.25,
    })
    .expect("finite V_s spectrum input is valid");

    assert_eq!(spectrum.n_active, 2);
    assert_eq!(spectrum.freqs_hz.len(), spectrum.psd.len());
    assert!(spectrum.freqs_hz.len() > 1);
    assert!(spectrum.freqs_hz.windows(2).all(|w| w[0] < w[1]));
    assert!(spectrum
        .psd
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0));
    assert!(spectrum.psd.iter().any(|value| *value > 0.0));
}

#[test]
fn volume_emission_sweep_returns_band_vectors() {
    let sweep = volume_emission_sweep(VolumeEmissionSweepInput {
        pressures_pa: &[20.0e3, 30.0e3],
        f0_hz: 1.0e6,
        r0_population_m: &[1.5e-6, 2.0e-6],
        medium: VolumeSpectrumMedium {
            p0_pa: 101_325.0,
            rho: 998.0,
            sigma: 0.0725,
            gamma: 1.4,
            mu: 1.0e-3,
            pv_pa: 2330.0,
            c_liquid: 1481.0,
            xi_s: 0.0,
        },
        rel_halfwidth: 0.04,
        noise_floor: 0.0,
        n_cycles: 2.0,
        steps_per_cycle: 64,
        r_obs_m: 5.0e-2,
        n_fft: 64,
        transient_fraction: 0.25,
    })
    .expect("finite V_s sweep input is valid");

    assert_eq!(sweep.harmonic.len(), 2);
    assert_eq!(sweep.subharmonic.len(), 2);
    assert_eq!(sweep.ultraharmonic.len(), 2);
    assert_eq!(sweep.stable.len(), 2);
    assert_eq!(sweep.inertial.len(), 2);
    assert_eq!(sweep.n_active, vec![2, 2]);
    for i in 0..2 {
        assert!(
            (sweep.stable[i] - (sweep.subharmonic[i] + sweep.ultraharmonic[i])).abs()
                <= f64::EPSILON * sweep.stable[i].max(1.0)
        );
        assert!([
            sweep.harmonic[i],
            sweep.subharmonic[i],
            sweep.ultraharmonic[i],
            sweep.stable[i],
            sweep.inertial[i],
        ]
        .into_iter()
        .all(|value| value.is_finite() && value >= 0.0));
    }
}

#[test]
fn volume_emission_sweep_rejects_invalid_radius_population() {
    assert_eq!(
        volume_emission_sweep(VolumeEmissionSweepInput {
            pressures_pa: &[20.0e3],
            f0_hz: 1.0e6,
            r0_population_m: &[0.0],
            medium: VolumeSpectrumMedium {
                p0_pa: 101_325.0,
                rho: 998.0,
                sigma: 0.0725,
                gamma: 1.4,
                mu: 1.0e-3,
                pv_pa: 2330.0,
                c_liquid: 1481.0,
                xi_s: 0.0,
            },
            rel_halfwidth: 0.04,
            noise_floor: 0.0,
            n_cycles: 2.0,
            steps_per_cycle: 64,
            r_obs_m: 5.0e-2,
            n_fft: 64,
            transient_fraction: 0.25,
        }),
        None
    );
}

// ─── ensemble superposition ──────────────────────────────────────────────────

#[test]
fn ensemble_sums_delayed_gained_series() {
    // 2 bubbles × 3 samples; bubble 0 at delay 0 gain 1, bubble 1 at delay 2 gain 2.
    let emissions = vec![1.0, 2.0, 3.0, 1.0, 1.0, 1.0];
    let out = ensemble_emission_superposition(&emissions, 2, 3, &[0, 2], &[1.0, 2.0], 6);
    // b0 → [1,2,3,0,0,0]; b1 (×2, +2) → [0,0,2,2,2,0]; sum:
    assert_eq!(out, vec![1.0, 2.0, 5.0, 2.0, 2.0, 0.0]);
}

#[test]
fn ensemble_truncates_overrun_tail() {
    // delay 2 + len 3 = 5 > out_len 4 → last sample truncated, no panic.
    let emissions = vec![1.0, 1.0, 1.0];
    let out = ensemble_emission_superposition(&emissions, 1, 3, &[2], &[1.0], 4);
    assert_eq!(out, vec![0.0, 0.0, 1.0, 1.0]);
}

#[test]
fn ensemble_rejects_bad_shape() {
    assert!(ensemble_emission_superposition(&[1.0, 2.0], 2, 3, &[0, 0], &[1.0, 1.0], 5).is_empty());
    assert!(ensemble_emission_superposition(&[1.0, 2.0, 3.0], 1, 3, &[0], &[1.0], 0).is_empty());
}

// ─── windowed spectrum ───────────────────────────────────────────────────────

#[test]
fn hann_spectrum_peaks_at_tone_frequency() {
    // Pure tone at f_tone resolves to its bin; Hann concentrates energy there.
    let dt = 1e-7_f64; // 10 MHz sample rate
    let n = 1024usize;
    let f_tone = 1.0e6;
    let sig: Vec<f64> = (0..n)
        .map(|i| (2.0 * std::f64::consts::PI * f_tone * i as f64 * dt).sin())
        .collect();
    let (freqs, psd) = hann_windowed_power_spectrum(&sig, dt, n);
    let kmax = psd
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap();
    assert!(
        (freqs[kmax] - f_tone).abs() < freqs[1] - freqs[0] + 1.0,
        "peak at {} Hz, expected {f_tone} Hz",
        freqs[kmax]
    );
    // Off-peak leakage is far below the peak (Hann sidelobes).
    let peak = psd[kmax];
    let far = psd[(kmax + 50).min(psd.len() - 1)];
    assert!(far < 1e-3 * peak, "leakage {far} not << peak {peak}");
}

#[test]
fn hann_spectrum_rejects_bad_input() {
    assert!(hann_windowed_power_spectrum(&[1.0, 2.0], 0.0, 4)
        .0
        .is_empty());
    assert!(hann_windowed_power_spectrum(&[1.0, 2.0], 1.0, 1)
        .0
        .is_empty());
}

#[test]
fn pcd_band_signals_detect_subharmonic_ratio() {
    let dt = 1.0e-7_f64;
    let n = 2048usize;
    let f0 = 1.0e6;
    let signal: Vec<f64> = (0..n)
        .map(|idx| {
            let t = idx as f64 * dt;
            (std::f64::consts::TAU * f0 * t).sin()
                + 0.5 * (std::f64::consts::TAU * 0.5 * f0 * t).sin()
        })
        .collect();

    let bands = pcd_band_signals(&signal, dt, f0).unwrap();

    assert!(
        (0.20..0.30).contains(&bands.stable_signal),
        "subharmonic/fundamental ratio should track the 0.5-amplitude tone, got {}",
        bands.stable_signal
    );
    assert!(
        bands.inertial_signal < 1.0e-3,
        "two-line synthetic signal should not create broadband energy, got {}",
        bands.inertial_signal
    );
}

#[test]
fn keller_miksis_pcd_controller_trace_has_bounded_pressures() {
    let trace = keller_miksis_pcd_controller_trace(
        3.0e-6,
        1.0e6,
        4,
        PressureAmplitude::from_pascals(50.0e3),
        3,
        64,
        1,
        0.05,
        0.3,
        1.05,
        0.80,
        PressureAmplitude::from_pascals(10.0e3),
        PressureAmplitude::from_pascals(500.0e3),
        101_325.0,
        998.0,
        0.0725,
        1.002e-3,
        1.4,
        2338.0,
        1500.0,
    )
    .unwrap();

    assert_eq!(trace.pulse_index, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(trace.pressure_kpa.len(), 4);
    assert_eq!(trace.stable_signal.len(), 4);
    assert_eq!(trace.inertial_signal.len(), 4);
    assert!(trace
        .pressure_kpa
        .iter()
        .all(|&pressure| (10.0..=500.0).contains(&pressure)));
    assert!(trace.stable_signal.iter().all(|value| value.is_finite()));
    assert!(trace.inertial_signal.iter().all(|value| value.is_finite()));
}

// ─── end-to-end: KM-driven emission → bands → dose ───────────────────────────

#[test]
fn pipeline_drive_raises_emission_and_harmonic_content() {
    use crate::analytical::cavitation::{bubble_power_spectrum, keller_miksis_rk4};
    // Drive a 2 µm air bubble in water near resonance: low vs high pressure.
    // A single deterministic bubble radiates a *line* spectrum (harmonics, and
    // sub/ultraharmonics once period-doubled), so the physically robust claim
    // is that both total radiated emission and nonlinear harmonic content grow
    // with drive amplitude — not that broadband appears (broadband needs an
    // asynchronous bubble population, modelled at the receiver-integration
    // layer, not in one KM trajectory).
    let r0 = 2e-6;
    let f0 = 1.0e6;
    let dt = 2e-9;
    let n = 4096usize;
    let t: Vec<f64> = (0..n).map(|i| i as f64 * dt).collect();
    let run = |p_ac: f64| -> super::CavitationBandEnergies {
        let (r, rdot) = keller_miksis_rk4(
            r0,
            0.0,
            PressureAmplitude::from_pascals(p_ac),
            f0,
            &t,
            101_325.0,
            998.0,
            0.0725,
            1.0e-3,
            1.4,
            2330.0,
            1481.0,
        );
        let emit = bubble_acoustic_emission_pressure(&r, &rdot, dt, 998.0, 5e-2);
        let (freqs, psd) = bubble_power_spectrum(&emit, dt, n);
        decompose_emission_spectrum(&freqs, &psd, f0, 0.04, 0.0)
    };
    let total = |b: &super::CavitationBandEnergies| {
        b.fundamental + b.subharmonic + b.ultraharmonic + b.broadband
    };
    let low = run(20.0e3); // gentle, near-linear oscillation
    let high = run(80.0e3); // stronger, more nonlinear (KM-stable at dt=2ns)
    for b in [&low, &high] {
        assert!(b.fundamental.is_finite() && b.broadband.is_finite());
    }
    assert!(
        total(&high) > total(&low),
        "stronger drive must radiate more: low={}, high={}",
        total(&low),
        total(&high)
    );
    assert!(
        high.fundamental > low.fundamental,
        "harmonic emission must grow with drive: low={}, high={}",
        low.fundamental,
        high.fundamental
    );
}

#[test]
fn reject_invalid_liquid_sound_speed() {
    let drive = PressureAmplitude::from_pascals(20e3);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut free = base_drive(drive, 2e-6);
        let mut shell = base_shell(drive, 2e-6);
        free.c_liquid = bad;
        shell.c_liquid = bad;
        for trace in [
            simulate_bubble_emission(&free),
            simulate_coated_bubble_emission(&shell),
        ] {
            assert!(!trace.converged && trace.time.is_empty());
        }
    }
}

#[test]
fn polytropic_free_drive_matches_independent_reference() {
    // SI Keller–Miksis balance integrated with Radau and DOP853. The
    // production driver holds the forcing fixed over each output interval.
    for (gamma, expected) in [(1.07, 0.988_405_27), (1.4, 1.003_614_61)] {
        let mut cfg = base_drive(PressureAmplitude::from_pascals(20e3), 2e-6);
        cfg.gamma = gamma;
        cfg.n_cycles = 1.0;
        cfg.n_out = 4097;
        let trace = simulate_bubble_emission(&cfg);
        assert!(trace.converged);
        assert!((trace.radius[2048] / cfg.r0_m - expected).abs() < 5e-4);
    }
}

#[test]
fn coated_non_air_exponent_matches_radau() {
    let mut cfg = base_shell(PressureAmplitude::from_pascals(100e3), 2e-6);
    cfg.gamma = 1.07;
    cfg.n_cycles = 1.0;
    let trace = simulate_coated_bubble_emission(&cfg);
    assert!(trace.converged);
    let expected = [
        (500, 0.879_525_50),
        (1000, 0.999_357_25),
        (2000, 1.273_047_25),
    ];
    for (index, ratio) in expected {
        assert!((trace.radius[index] / cfg.r0_m - ratio).abs() < 1e-4);
    }
}

#[test]
fn shell_output_reserves_the_endpoint_on_uneven_grids() {
    let mut cfg = base_shell(PressureAmplitude::from_pascals(0.0), 2e-6);
    cfg.n_cycles = 1.0;
    cfg.steps_per_cycle = 101;
    for (requested, samples) in [(25, 27), (usize::MAX, 102)] {
        cfg.n_out = requested;
        let tr = simulate_coated_bubble_emission(&cfg);
        assert!(tr.converged);
        for out in [&tr.time, &tr.radius, &tr.wall_velocity, &tr.emission] {
            assert_eq!(out.len(), samples);
            assert_eq!(out.capacity(), samples);
        }
    }
}
