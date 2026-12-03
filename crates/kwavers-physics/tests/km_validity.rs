//! Mechanical regime and diagnostics through the public adaptive KM API.
use aequitas::systems::si::quantities::PressureRate;
use kwavers_physics::acoustics::bubble_dynamics::{
    adaptive_integration::AdaptiveBubbleModel, keller_miksis::KmRegime, AdaptiveBubbleConfig,
    BubbleParameters, BubbleState, ImplicitBubbleIntegrator, InstantaneousPressure,
    KellerMiksisModel,
};

#[test]
fn committed_pressure_mach_acceleration_and_collapse_state_match_a_fresh_rhs() {
    for thermal in [false, true] {
        let params = BubbleParameters {
            use_thermal_effects: thermal,
            use_mass_transfer: thermal,
            ..Default::default()
        };
        let mut state = BubbleState::at_equilibrium(&params);
        let model = KellerMiksisModel::new(params);
        let p = InstantaneousPressure::from_pascals(10_000.0);
        let dp = PressureRate::from_base(0.0);
        let dt = 1e-10;
        let mut solver = ImplicitBubbleIntegrator::new(&model, AdaptiveBubbleConfig::default());
        solver
            .integrate_adaptive(&mut state, p, dp, dt, 0.0)
            .unwrap();
        let mut reference = state;
        let a = model
            .calculate_acceleration(&mut reference, p, dp, dt)
            .unwrap();
        assert_eq!(state.wall_acceleration, a);
        assert_eq!(state.pressure_liquid, reference.pressure_liquid);
        assert_eq!(state.pressure_internal, reference.pressure_internal);
        assert_eq!(
            state.mach_number,
            state.wall_velocity.abs() / model.params().c_liquid
        );
        assert!(state.mach_number > 0.0);
        assert_eq!(state.is_collapsing, state.wall_velocity < 0.0 && a < 0.0);
        assert_eq!(state.km_history.unwrap().regime, KmRegime::LowMach);
    }
}

#[test]
fn rejects_full_denominator_cancellation_and_nonfinite_forcing() {
    let params = BubbleParameters {
        c_liquid: 1481.0,
        rho_liquid: 1000.0,
        mu_liquid: 0.001,
        use_thermal_effects: false,
        ..Default::default()
    };
    let ell = 4.0 * params.mu_liquid / (params.rho_liquid * params.c_liquid);
    let mut state = BubbleState::new(&params);
    let model = KellerMiksisModel::new(params);
    let p = InstantaneousPressure::from_pascals(0.0);
    let dp = PressureRate::from_base(0.0);
    for (r, m) in [
        (ell / 0.05, 1.02),
        (25e-9, 1.0 + ell / 25e-9),
        (1e-6, 1.0 + ell / 1e-6),
    ] {
        state.radius = r;
        state.wall_velocity = m * model.params().c_liquid;
        assert!(model
            .calculate_acceleration(&mut state, p, dp, 0.0)
            .is_err());
        let mut solver = ImplicitBubbleIntegrator::new(&model, AdaptiveBubbleConfig::default());
        assert!(solver
            .integrate_adaptive(&mut state, p, dp, 1e-12, 0.0)
            .is_err());
        assert!(state.km_history.is_none());
    }
    state.radius = model.params().r0;
    state.wall_velocity = 0.0;
    assert!(model
        .calculate_acceleration(&mut state, p, PressureRate::from_base(f64::NAN), 0.0)
        .is_err());
}

#[test]
fn both_directions_of_sonic_and_full_denominator_crossings_preserve_accepted_history() {
    let model = KellerMiksisModel::new(BubbleParameters {
        rho_liquid: 1000.,
        c_liquid: 1481.,
        mu_liquid: 0.001,
        ..Default::default()
    });
    for (r, left, right) in [
        (1e-6, 0.98, 1.02),
        (25e-9, 1.09, 1.13),
        (1e-6, 1.001, 1.005),
    ] {
        for (from, to) in [(left, right), (right, left)] {
            let mut h = None;
            model.observe_sample(&mut h, r, from * 1481., 0.).unwrap();
            let before = h;
            assert!(model.observe_sample(&mut h, r, to * 1481., 1e-12).is_err());
            assert_eq!(before, h);
        }
    }
}

#[test]
fn extrapolation_persists_after_return_to_low_mach() {
    let model = KellerMiksisModel::new(Default::default());
    let mut history = None;
    for (t, m) in [(0., 0.), (0.5, 0.1), (1., -2.), (2., 0.02)] {
        model
            .observe_sample(&mut history, 1e-6, m * model.params().c_liquid, t)
            .unwrap();
    }
    let h = history.unwrap();
    assert_eq!(h.first_caution_s, Some(0.5));
    assert_eq!(h.first_extrapolation_s, Some(1.));
    assert_eq!(h.min_mach, (-2., 1.));
    assert_eq!(h.regime, KmRegime::Extrapolated);
    assert!(!h.used_floor);
}

/// Linear mechanical problem with an exact solution. Use the production KM
/// coefficient monitor without relying on an unphysical rebound to cross +c.
struct ConstantAcceleration(KellerMiksisModel);

impl AdaptiveBubbleModel for ConstantAcceleration {
    fn params(&self) -> &BubbleParameters {
        self.0.params()
    }
    fn calculate_acceleration(
        &self,
        _s: &mut BubbleState,
        _p: InstantaneousPressure,
        _dp: PressureRate,
        _t: f64,
    ) -> kwavers_core::error::KwaversResult<f64> {
        Ok(1e10)
    }
    fn update_temperature(
        &self,
        _s: &mut BubbleState,
        _dt: f64,
    ) -> kwavers_core::error::KwaversResult<()> {
        Ok(())
    }
    fn update_mass_transfer(
        &self,
        _s: &mut BubbleState,
        _dt: f64,
    ) -> kwavers_core::error::KwaversResult<()> {
        Ok(())
    }
    fn observe_sample(
        &self,
        h: &mut Option<kwavers_physics::acoustics::bubble_dynamics::keller_miksis::KmHistory>,
        r: f64,
        v: f64,
        t: f64,
    ) -> kwavers_core::error::KwaversResult<()> {
        self.0.observe_sample(h, r, v, t)
    }
}

#[test]
fn crossing_inside_one_output_interval_preserves_last_committed_substep() {
    let model = ConstantAcceleration(KellerMiksisModel::new(BubbleParameters {
        r0: 1e-3,
        c_liquid: 1000.,
        use_thermal_effects: false,
        use_mass_transfer: false,
        ..Default::default()
    }));
    let mut state = BubbleState::new(model.params());
    state.wall_velocity = 970.;
    let config = AdaptiveBubbleConfig {
        dt_max: 1e-9,
        monitor_stability: false,
        ..Default::default()
    };
    let mut solver = ImplicitBubbleIntegrator::new(&model, config);
    let error = solver
        .integrate_adaptive(
            &mut state,
            InstantaneousPressure::from_pascals(0.),
            PressureRate::from_base(0.),
            1e-8,
            0.,
        )
        .unwrap_err();
    assert!(error.to_string().contains("crossed"));
    let h = state.km_history.unwrap();
    assert!(state.wall_velocity <= 1000. && state.wall_velocity > 970.);
    assert_eq!(h.last.mach, state.wall_velocity / 1000.);
    assert!(h.max_mach.0 <= 1. && h.used_floor);
}

#[test]
fn passive_emission_propagates_the_accepted_regime() {
    use kwavers_physics::acoustics::bubble_dynamics::PressureAmplitude;
    use kwavers_physics::analytical::cavitation::{simulate_bubble_emission, BubbleDriveConfig};
    let mut cfg = BubbleDriveConfig {
        r0_m: 5e-6,
        p0_pa: 101325.,
        rho: 1000.,
        c_liquid: 1481.,
        mu: 0.001,
        sigma: 0.073,
        pv: 0.,
        gamma: 1.4,
        drive_freq_hz: 26500.,
        drive_amp_pa: PressureAmplitude::from_pascals(1e3),
        n_cycles: 1.,
        n_out: 40,
        r_obs_m: 0.01,
        thermal_effects: false,
    };
    let trace = simulate_bubble_emission(&cfg);
    assert!(trace.converged);
    let h = trace.km_history.unwrap();
    assert_eq!(h.regime, KmRegime::LowMach);
    let grid_peak = trace
        .wall_velocity
        .iter()
        .map(|v| v.abs() / cfg.c_liquid)
        .fold(0., f64::max);
    assert!(trace.max_mach >= grid_peak && trace.max_mach > 0.);

    cfg.n_out = 800;
    cfg.n_cycles = 2.;
    for (amplitude, expected) in [
        (120e3, KmRegime::RequiresValidation),
        (150e3, KmRegime::Extrapolated),
    ] {
        cfg.drive_amp_pa = PressureAmplitude::from_pascals(amplitude);
        let trace = simulate_bubble_emission(&cfg);
        assert!(trace.converged);
        assert_eq!(trace.km_history.unwrap().regime, expected);
    }
}
