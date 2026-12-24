use super::*;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_core::constants::numerical::{MHZ_TO_HZ, MPA_TO_PA};
use kwavers_core::constants::thermodynamic::BODY_TEMPERATURE_C;
use kwavers_core::constants::tissue_acoustics::DENSITY_BLOOD;
use kwavers_core::constants::tissue_thermal::{SPECIFIC_HEAT_BLOOD, SPECIFIC_HEAT_TISSUE};

#[test]
fn bioheat_at_t0_is_body_temp() {
    let t = bioheat_focal_temperature_rise(
        &[0.0],
        10.0,
        1e-6,
        0.5,
        DENSITY_BLOOD,
        SPECIFIC_HEAT_TISSUE,
        5.0,
        DENSITY_BLOOD,
        SPECIFIC_HEAT_BLOOD,
        BODY_TEMPERATURE_C,
    );
    assert!((t[0] - BODY_TEMPERATURE_C).abs() < 1e-8);
}

#[test]
fn bioheat_monotone_increasing() {
    let tvec: Vec<f64> = (0..10).map(|i| i as f64 * 0.1).collect();
    let temp = bioheat_focal_temperature_rise(
        &tvec,
        10.0,
        1e-6,
        0.5,
        DENSITY_BLOOD,
        SPECIFIC_HEAT_TISSUE,
        5.0,
        DENSITY_BLOOD,
        SPECIFIC_HEAT_BLOOD,
        BODY_TEMPERATURE_C,
    );
    for i in 1..temp.len() {
        assert!(
            temp[i] >= temp[i - 1],
            "T[{}]={} < T[{}]={}",
            i,
            temp[i],
            i - 1,
            temp[i - 1]
        );
    }
}

#[test]
fn bioheat_approaches_steady_state() {
    let t_long = 3600.0_f64; // 1 hour — far beyond τ
    let t = bioheat_focal_temperature_rise(
        &[0.0, t_long],
        10.0,
        1e-6,
        0.5,
        DENSITY_BLOOD,
        SPECIFIC_HEAT_TISSUE,
        5.0,
        DENSITY_BLOOD,
        SPECIFIC_HEAT_BLOOD,
        BODY_TEMPERATURE_C,
    );
    // Should saturate at steady state T_body + Q / (w_b * c_b + k / L²) (~359 °C for 10 MW/m³).
    assert!(t[1] > BODY_TEMPERATURE_C && t[1] < 500.0);
    // Verify saturation: T(t_long) ≈ T(t_long/2)
    let t_half = bioheat_focal_temperature_rise(
        &[t_long / 2.0],
        10.0,
        1e-6,
        0.5,
        DENSITY_BLOOD,
        SPECIFIC_HEAT_TISSUE,
        5.0,
        DENSITY_BLOOD,
        SPECIFIC_HEAT_BLOOD,
        BODY_TEMPERATURE_C,
    );
    assert!((t[1] - t_half[0]).abs() / t[1].abs() < 0.01);
}

#[test]
fn pennes_profile_matches_dirichlet_boundaries() {
    let l = 0.04_f64;
    let temp = pennes_steady_state_temperature_profile(
        &[0.0, l],
        l,
        0.5,
        0.005,
        DENSITY_BLOOD,
        SPECIFIC_HEAT_BLOOD,
        BODY_TEMPERATURE_C,
        5.0e4,
    );

    assert!((temp[0] - BODY_TEMPERATURE_C).abs() < 1.0e-12);
    assert!((temp[1] - BODY_TEMPERATURE_C).abs() < 1.0e-12);
}

#[test]
fn pennes_profile_is_symmetric_and_heated_at_center() {
    let l = 0.04_f64;
    let x_left = 0.25 * l;
    let x_center = 0.5 * l;
    let x_right = 0.75 * l;
    let temp = pennes_steady_state_temperature_profile(
        &[x_left, x_center, x_right],
        l,
        0.5,
        0.005,
        DENSITY_BLOOD,
        SPECIFIC_HEAT_BLOOD,
        BODY_TEMPERATURE_C,
        5.0e4,
    );

    assert!((temp[0] - temp[2]).abs() < 1.0e-12);
    assert!(temp[1] > temp[0]);
    assert!(temp[1] > BODY_TEMPERATURE_C);
}

#[test]
fn pennes_profile_zero_perfusion_matches_conduction_limit() {
    let l = 0.04_f64;
    let k = 0.5_f64;
    let q = 5.0e4_f64;
    let x = 0.5 * l;
    let temp = pennes_steady_state_temperature_profile(
        &[x],
        l,
        k,
        0.0,
        DENSITY_BLOOD,
        SPECIFIC_HEAT_BLOOD,
        BODY_TEMPERATURE_C,
        q,
    );
    let expected = BODY_TEMPERATURE_C + q * x * (l - x) / (2.0 * k);

    assert!((temp[0] - expected).abs() < 1.0e-12);
}

#[test]
fn beer_lambert_intensity_at_zero_is_surface() {
    let i = acoustic_intensity_depth_profile(&[0.0], 7.0, 1.0);
    assert!((i[0] - 1.0).abs() < 1e-12);
}

#[test]
fn beer_lambert_intensity_monotone_decreasing() {
    let z: Vec<f64> = vec![0.0, 0.01, 0.02, 0.04];
    let i = acoustic_intensity_depth_profile(&z, 7.0, 1.0);
    for k in 1..i.len() {
        assert!(
            i[k] < i[k - 1],
            "I[{}]={} ≥ I[{}]={}",
            k,
            i[k],
            k - 1,
            i[k - 1]
        );
    }
}

#[test]
fn beer_lambert_power_deposition_peak_at_surface() {
    // Q(0) = 2·α·I₀ is the maximum; Q(z) < Q(0) for z > 0
    let z: Vec<f64> = vec![0.0, 0.01];
    let q = acoustic_power_deposition_depth_profile(&z, 7.0, 1.0);
    assert!((q[0] - 2.0 * 7.0 * 1.0).abs() < 1e-12, "Q(0)={}", q[0]);
    assert!(q[1] < q[0]);
}

#[test]
fn hifu_gain_positive() {
    let g = hifu_focal_pressure_gain(0.1, 1.5, MHZ_TO_HZ, SOUND_SPEED_WATER_SIM);
    assert!(g > 1.0, "g={}", g);
}

#[test]
fn gaussian_deposition_peak_at_focus() {
    let r = vec![0.0];
    let z: Vec<f64> = vec![-5e-3, 0.0, 5e-3];
    let q = gaussian_power_deposition_2d(
        &r,
        &z,
        MHZ_TO_HZ,
        0.0,
        MPA_TO_PA,
        SOUND_SPEED_WATER_SIM,
        DENSITY_BLOOD,
        1.0,
        1e-3,
    );
    // Q at focus (z=0) should exceed Q at z=±5mm
    assert!(q[1] > q[0] && q[1] > q[2]);
}

#[test]
fn heat_source_density_zero_pressure_is_zero() {
    let q = acoustic_heat_source_density(&[0.0], 7.0, 1060.0, 1540.0);
    assert!(q[0].abs() < 1e-30, "Q(0)={}", q[0]);
}

#[test]
fn heat_source_density_formula_matches_analytic() {
    // Q = α·p²/(ρ·c)
    // For p = 1 MPa, α = 7 Np/m, ρ = 1060 kg/m³, c = 1540 m/s:
    // Q = 7 × (1e6)² / (1060 × 1540) ≈ 4283.5 W/m³  (per Pascal²)
    let p = 1.0e6_f64;
    let alpha = 7.0_f64;
    let rho = 1060.0_f64;
    let c = 1540.0_f64;
    let expected = alpha * p * p / (rho * c);
    let q = acoustic_heat_source_density(&[p], alpha, rho, c);
    assert!(
        (q[0] - expected).abs() / expected < 1e-12,
        "Q={} expected={}",
        q[0],
        expected
    );
}

#[test]
fn heat_source_density_quadratic_in_pressure() {
    // Doubling pressure → quadrupling Q
    let alpha = 5.0_f64;
    let rho = 1040.0_f64;
    let c = 1543.0_f64;
    let q1 = acoustic_heat_source_density(&[1.0e5], alpha, rho, c)[0];
    let q2 = acoustic_heat_source_density(&[2.0e5], alpha, rho, c)[0];
    assert!(
        (q2 / q1 - 4.0).abs() < 1e-10,
        "quadratic scaling violated: q2/q1={}",
        q2 / q1
    );
}

#[test]
fn acoustic_intensity_from_amplitude_formula() {
    // I = p²/(2ρc)
    let p = 1.0e6_f64; // 1 MPa
    let rho = DENSITY_WATER_NOMINAL;
    let c = SOUND_SPEED_WATER_SIM;
    let expected = p * p / (2.0 * rho * c);
    let i = acoustic_intensity_from_amplitude(&[p], rho, c);
    assert!(
        (i[0] - expected).abs() / expected < 1e-12,
        "I={} expected={expected}",
        i[0]
    );
}

#[test]
fn acoustic_intensity_quadratic_in_pressure() {
    // Doubling pressure → 4× intensity
    let rho = 1060.0_f64;
    let c = 1540.0_f64;
    let i1 = acoustic_intensity_from_amplitude(&[5.0e5], rho, c)[0];
    let i2 = acoustic_intensity_from_amplitude(&[1.0e6], rho, c)[0];
    assert!(
        (i2 / i1 - 4.0).abs() < 1e-10,
        "quadratic violated: i2/i1={}",
        i2 / i1
    );
}

#[test]
fn acoustic_pressure_from_intensity_inverts_intensity_formula() {
    let rho = 1060.0_f64;
    let c = 1540.0_f64;
    let pressure = [0.0_f64, 1.0e6, 2.0e6];
    let intensity = acoustic_intensity_from_amplitude(&pressure, rho, c);
    let roundtrip = acoustic_pressure_amplitude_from_intensity(&intensity, rho, c)
        .expect("invariant: finite non-negative intensities and valid medium");

    for (actual, expected) in roundtrip.iter().zip(pressure) {
        assert!(
            (actual - expected).abs() <= 1.0e-9,
            "pressure roundtrip {actual} != {expected}"
        );
    }
}

#[test]
fn acoustic_pressure_from_intensity_rejects_invalid_inputs() {
    assert!(acoustic_pressure_amplitude_from_intensity(&[-1.0], 1060.0, 1540.0).is_err());
    assert!(acoustic_pressure_amplitude_from_intensity(&[f64::NAN], 1060.0, 1540.0).is_err());
    assert!(acoustic_pressure_amplitude_from_intensity(&[1.0], 0.0, 1540.0).is_err());
    assert!(acoustic_pressure_amplitude_from_intensity(&[1.0], 1060.0, f64::INFINITY).is_err());
}

#[test]
fn acoustic_intensity_heat_source_identity() {
    // Q = α·p²/(ρc) = 2α·I: acoustic_heat_source_density = 2α · acoustic_intensity_from_amplitude
    let p = 2.5e5_f64;
    let alpha = 6.0_f64;
    let rho = 1050.0_f64;
    let c = 1580.0_f64;
    let q = acoustic_heat_source_density(&[p], alpha, rho, c)[0];
    let i = acoustic_intensity_from_amplitude(&[p], rho, c)[0];
    assert!(
        (q - 2.0 * alpha * i).abs() / q < 1e-12,
        "Q={q} 2αI={}",
        2.0 * alpha * i
    );
}

#[test]
fn adiabatic_temperature_rise_matches_first_law() {
    // ΔT = Q·τ/(ρ·c_p), the no-perfusion Pennes limit.
    let q = [1.0e6_f64, 2.0e6_f64];
    let tau = [0.5_f64, 0.25_f64];
    let rho = 1060.0_f64;
    let cp = 3600.0_f64;
    let expected = [q[0] * tau[0] / (rho * cp), q[1] * tau[1] / (rho * cp)];
    let actual = adiabatic_temperature_rise_kelvin(&q, &tau, rho, cp);

    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (actual - expected).abs() / expected <= 1.0e-12,
            "actual={actual} expected={expected}"
        );
    }
}

// 3 T proton Larmor frequency [Hz] and a typical PRFS echo time [s].
const LARMOR_3T_HZ: f64 = 127.7e6;
const PRFS_TE_S: f64 = 15.0e-3;

#[test]
fn prfs_round_trip_recovers_temperature() {
    // Phase produced by a known ΔT must invert back to that ΔT (Eqs. 13.1–13.2).
    let dt = 10.0_f64;
    let phase = prfs_phase_shift(dt, LARMOR_3T_HZ, PRFS_COEFFICIENT_PER_C, PRFS_TE_S);
    let recovered = prfs_temperature_change(phase, LARMOR_3T_HZ, PRFS_COEFFICIENT_PER_C, PRFS_TE_S);
    assert!(
        (recovered - dt).abs() < 1e-9,
        "recovered {recovered} != {dt}"
    );
}

#[test]
fn prfs_heating_lowers_resonance_and_stays_unwrapped() {
    // Heating (ΔT > 0) with α_PRFS < 0 gives a negative phase shift (the PRF
    // drops), and 10 °C at 3 T / 15 ms TE is ≈ −1.23 rad — well inside (−π, π),
    // so the phase does not wrap.
    let phase = prfs_phase_shift(10.0, LARMOR_3T_HZ, PRFS_COEFFICIENT_PER_C, PRFS_TE_S);
    assert!(phase < 0.0, "phase {phase} should be negative on heating");
    assert!((phase + 1.228).abs() < 0.01, "phase {phase} != −1.228 rad");
    assert!(phase.abs() < std::f64::consts::PI, "phase wraps");
    // Linear in ΔT: doubling the temperature doubles the phase.
    let phase2 = prfs_phase_shift(20.0, LARMOR_3T_HZ, PRFS_COEFFICIENT_PER_C, PRFS_TE_S);
    assert!((phase2 - 2.0 * phase).abs() < 1e-12);
}

#[test]
fn prfs_temperature_change_handles_degenerate_inputs() {
    // Zero echo time (or zero coefficient) ⇒ no phase-to-temperature mapping.
    assert_eq!(
        prfs_temperature_change(1.0, LARMOR_3T_HZ, PRFS_COEFFICIENT_PER_C, 0.0),
        0.0
    );
    assert_eq!(
        prfs_temperature_change(1.0, LARMOR_3T_HZ, 0.0, PRFS_TE_S),
        0.0
    );
}
