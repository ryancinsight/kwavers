//! Unit tests of the NICE sonophore slice.

use super::super::bls::pressures::{
    A_RADIUS_M, DELTA0_M, DELTA_STAR_M, EPS_R, KA_N_M, M_REPULSION, N_ATTRACTION, P_DELTA_PA,
    TEMP_K,
};
use super::super::bls::{BilayerSonophoreDynamic, FlowParameters};
use super::super::cortical::CorticalNeuron;
use super::super::intramembrane_cavitation::CapacitanceSource;
use super::ye::ye_source;
use super::*;

#[test]
fn viscosity_slots_are_not_conflated() {
    let si = NiceParameters::table_si();
    let aug = NiceParameters::viscosity_augmented();
    // Table SI as printed: mu_L = 0.7e-3 (surrounding medium), mu_S = 0.035 (leaflets).
    assert_eq!(si.mu_l_pa_s, 0.7e-3);
    assert_eq!(si.mu_s_pa_s, 0.035);
    // Augmented: the 0.27 occupies the mu_L slot only; mu_S untouched.
    assert_eq!(aug.mu_l_pa_s, MU_L_FITTED_PA_S);
    assert_eq!(aug.mu_s_pa_s, 0.035);
    // Everything else is identical between the two sets.
    assert_eq!(aug.rho_l_kg_m3, si.rho_l_kg_m3);
    assert_eq!(aug.diffusion_m2_s, si.diffusion_m2_s);
    // The flow parameters carry the same slots into the ODE.
    let flow = aug.flow_parameters();
    assert_eq!(flow.mu_l_pa_s, 0.27);
    assert_eq!(flow.mu_s_pa_s, 0.035);
    assert_eq!(flow.rho_l_kg_m3, 1028.0);
    assert!(flow.is_valid());
}

#[test]
fn parameter_pack_matches_compiled_bls_constants() {
    // The equilibrium pressure terms of bls::pressures are compiled
    // constants; pin them to the Table SI parameter pack so the two
    // cannot drift apart silently.
    let si = NiceParameters::table_si();
    assert_eq!(A_RADIUS_M, si.radius_m);
    assert_eq!(DELTA_STAR_M, si.gap_no_charge_m);
    assert_eq!(DELTA0_M, si.leaflet_thickness_m);
    assert_eq!(P_DELTA_PA, si.attraction_repulsion_pa);
    assert_eq!(M_REPULSION, si.repulsion_exponent);
    assert_eq!(N_ATTRACTION, si.attraction_exponent);
    assert_eq!(KA_N_M, si.area_modulus_n_m);
    assert_eq!(TEMP_K, si.temperature_k);
    assert_eq!(EPS_R, si.epsilon_r);
}

#[test]
fn logistic_reproduces_plaksin_calibration_points() {
    // Plaksin 2014 Appendix: beta0/beta1 estimated from the King et al.
    // points (Rsr, N) = (28.7%, 34) and (52.9%, 45).
    let p = NiceParameters::table_si();
    assert!((success_rate_percent(34, &p) - 28.7).abs() < 0.6);
    assert!((success_rate_percent(45, &p) - 52.9).abs() < 0.6);
    // Monotone in N, bounded in (0, 100).
    assert!(success_rate_percent(0, &p) > 0.0);
    assert!(success_rate_percent(200, &p) < 100.0);
    assert!(success_rate_percent(50, &p) > success_rate_percent(40, &p));
}

#[test]
fn spikes_for_ye_levels() {
    let p = NiceParameters::table_si();
    assert_eq!(spikes_for_success_rate(25.0, &p), Some(33));
    assert_eq!(spikes_for_success_rate(30.0, &p), Some(35));
    assert_eq!(spikes_for_success_rate(35.0, &p), Some(38));
    assert_eq!(spikes_for_success_rate(0.0, &p), None);
    assert_eq!(spikes_for_success_rate(100.0, &p), None);
}

#[test]
fn intensity_conversion_matches_eq_a2() {
    // 585 kPa in the Table SI medium is ~11 W/cm^2 (the Ye 30% level
    // at 1.0 MHz), via I = P^2/(2*rho*c), rho*c = 1028*1515.
    let p = NiceParameters::table_si();
    let i = intensity_w_cm2(585.0e3, &p);
    assert!((i - 11.0).abs() < 0.15, "I = {i}");
    // Quadratic in pressure.
    let i2 = intensity_w_cm2(2.0 * 585.0e3, &p);
    assert!((i2 / i - 4.0).abs() < 1e-9);
}

#[test]
fn tension_channel_boltzmann_and_current() {
    let ch = TensionGatedChannel::piezo1_nominal();
    assert!(ch.is_valid());
    assert!((ch.open_probability(ch.half_tension_n_m) - 0.5).abs() < 1e-12);
    assert!(ch.open_probability(0.0) < 0.01);
    assert!(ch.open_probability(20.0e-3) > 0.99);
    assert!(
        ch.open_probability(3.0e-3) > ch.open_probability(2.0e-3),
        "monotone in tension"
    );
    // Ohmic: zero at reversal, outward (positive) above it.
    assert_eq!(ch.current_ua_cm2(5.0e-3, ch.reversal_mv), 0.0);
    assert!(ch.current_ua_cm2(5.0e-3, 50.0) > 0.0);
}

#[test]
fn augmented_dynamics_are_more_damped_than_reference() {
    // Same drive (0.5 MHz, 500 kPa): the viscosity-augmented set
    // (mu_L = 0.27, overdamped integrator — its regime) must deflect
    // less than the reference set (mu_L = 7e-4, full ODE), stay
    // finite, still deflect, and produce a non-degenerate (swinging)
    // capacitance cycle.
    let cm0 = 1.0;
    let v_rest = CorticalNeuron::V_REST_RS_MV;
    let reference = BilayerSonophoreDynamic::new(cm0, 0.5, 500.0e3, v_rest);
    let augmented = BilayerSonophoreDynamic::with_flow_parameters_overdamped(
        cm0,
        0.5,
        500.0e3,
        v_rest,
        FlowParameters::viscosity_augmented(),
    );
    let z_ref = reference.peak_deflection_m();
    let z_aug = augmented.peak_deflection_m();
    assert!(z_ref.is_finite() && z_aug.is_finite());
    assert!(z_aug > 0.2e-9, "augmented deflection vanished: {z_aug}");
    assert!(
        z_aug < z_ref,
        "augmented {z_aug} should be below reference {z_ref}"
    );
    // Non-degenerate cycle: C_m must swing across the carrier period
    // (the full-ODE stepper at mu_L = 0.27 silently records a
    // constant cycle — this assertion is the regression guard).
    let period_ms = 1.0 / (1.0e3 * 0.5);
    let (mut cmin, mut cmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..200 {
        let c = augmented.capacitance(period_ms * i as f64 / 200.0);
        cmin = cmin.min(c);
        cmax = cmax.max(c);
    }
    assert!(
        cmin < 0.3 && cmax > 1.2,
        "augmented C_m cycle degenerate: [{cmin}, {cmax}]"
    );
    // Tension accessor: sampled peak over one period matches the retained peak.
    assert!(augmented.peak_tension_n_m() > 0.0);
    let period_ms = 1.0 / (1.0e3 * 0.5);
    let mut max_sampled = 0.0_f64;
    for i in 0..200 {
        let t = period_ms * i as f64 / 200.0;
        max_sampled = max_sampled.max(augmented.leaflet_tension_n_m(t));
    }
    assert!(
        (max_sampled / augmented.peak_tension_n_m() - 1.0).abs() < 0.05,
        "sampled tension peak {max_sampled} vs retained {}",
        augmented.peak_tension_n_m()
    );
}

#[test]
fn sonic_matches_carrier_resolved_at_plaksin_fig2_condition() {
    // Plaksin Fig. 2 condition: 0.35 MHz, 100 kPa, 40 ms CW — the
    // paper's canonical response is a single post-stimulus AP. The
    // carrier-resolved slice produces it; the SONIC engine (the
    // production threshold engine) must agree.
    let params = NiceParameters::viscosity_augmented();
    let source = ye_source(&params, 0.35, 100.0e3);
    let period_ms = 1.0 / (1.0e3 * 0.35);
    let carrier_cfg = SliceConfig {
        membrane: params.membrane(),
        v_rest_mv: params.v_rest_mv,
        channel: None,
        i_bias_ua_cm2: 0.0,
        dt_ms: period_ms / 50.0,
        onset_ms: 5.0,
        offset_ms: 45.0,
        t_end_ms: 110.0,
    };
    let n_carrier = simulate_sonophore_slice(&carrier_cfg, &source).spike_count();
    assert_eq!(n_carrier, 1, "carrier-resolved Fig. 2 response");
    let sonic_cfg = SonicSliceConfig {
        channel: None,
        i_bias_ua_cm2: 0.0,
        dt_ms: 5.0e-3,
        cycle_samples: 64,
        onset_ms: 5.0,
        offset_ms: 45.0,
        t_end_ms: 110.0,
    };
    let n_sonic =
        simulate_sonophore_sonic(&sonic_cfg, &params.membrane(), params.v_rest_mv, &source)
            .spike_count();
    assert!(
        (1..=3).contains(&n_sonic),
        "SONIC Fig. 2 response {n_sonic}, carrier-resolved {n_carrier}"
    );
}
