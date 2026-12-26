use super::church::ChurchModel;
use super::hoff::HoffModel;
use super::marmottant::MarmottantModel;
use super::sarkar::SarkarModel;
use crate::acoustics::bubble_dynamics::encapsulated::shell::ShellProperties;
use crate::acoustics::bubble_dynamics::{
    acoustic_pressure::InstantaneousPressure,
    bubble_state::{BubbleParameters, BubbleState},
};

#[test]
fn test_church_model_creation() {
    let params = BubbleParameters::default();
    let shell = ShellProperties::lipid_shell();
    let model = ChurchModel::new(params, shell);

    assert!(model.shell_properties().thickness > 0.0);
}

#[test]
fn test_church_acceleration_finite() {
    let params = BubbleParameters::default();
    let shell = ShellProperties::lipid_shell();
    let model = ChurchModel::new(params.clone(), shell);

    let mut state = BubbleState::at_equilibrium(&params);
    let result = model.calculate_acceleration(&mut state, InstantaneousPressure::ZERO, 0.0);

    let accel = result.unwrap();
    // Analytical theorem: at static equilibrium (R = R0, v = 0, P_ac = 0),
    // net forces (compressive + expansive) perfectly balance. Acceleration MUST be exactly 0.
    assert!(accel.abs() < 1e-12, "Equilibrium acceleration must be zero");
}

#[test]
fn test_marmottant_surface_tension_regimes() {
    let params = BubbleParameters::default();
    let shell = ShellProperties::lipid_shell();
    let chi = 0.5; // N/m
    let model = MarmottantModel::new(params, shell, chi);

    let r_b = model.shell_properties().r_buckling;
    let r_r = model.shell_properties().r_rupture;

    // Test buckled state (σ = 0)
    let sigma_buckled = model.surface_tension(0.8 * r_b);
    assert_eq!(
        sigma_buckled, 0.0,
        "Buckled state should have zero surface tension"
    );

    // Test elastic regime (σ > 0)
    let r_elastic = (r_b + r_r) / 2.0;
    let sigma_elastic = model.surface_tension(r_elastic);
    assert!(
        sigma_elastic > 0.0,
        "Elastic regime should have positive surface tension"
    );

    // Test ruptured state (σ = σ_water)
    let sigma_ruptured = model.surface_tension(1.5 * r_r);
    assert!(
        sigma_ruptured > 0.05,
        "Ruptured state should have water surface tension"
    );
}

#[test]
fn test_marmottant_shell_state_detection() {
    let params = BubbleParameters::default();
    let shell = ShellProperties::lipid_shell();
    let chi = 0.5;
    let model = MarmottantModel::new(params, shell, chi);

    let r_b = model.shell_properties().r_buckling;
    let r_r = model.shell_properties().r_rupture;

    assert_eq!(model.shell_state(0.8 * r_b), "buckled");
    assert_eq!(model.shell_state((r_b + r_r) / 2.0), "elastic");
    assert_eq!(model.shell_state(1.5 * r_r), "ruptured");
}

#[test]
fn test_marmottant_acceleration_finite() {
    let params = BubbleParameters::default();
    let shell = ShellProperties::lipid_shell();
    let chi = 0.5;
    let model = MarmottantModel::new(params.clone(), shell, chi);

    let mut state = BubbleState::at_equilibrium(&params);
    let result = model.calculate_acceleration(&mut state, InstantaneousPressure::ZERO, 0.0);

    let accel = result.unwrap();
    // Static balance at R = R0, v = 0, p_ac = 0: p_eq − p0 − 2σ(R0)/R0 = 0
    // (Marmottant 2005, Eq. 3 at rest). Only pressure rounding remains.
    let bound = equilibrium_rounding_bound(&params);
    assert!(
        accel.abs() <= bound,
        "Equilibrium acceleration {accel} must be zero to rounding ({bound})"
    );
}

/// Wall acceleration that rounding a few ambient-pressure-sized terms leaves
/// at `R = R0`: `8ε·p0/(ρR0)`.
fn equilibrium_rounding_bound(params: &BubbleParameters) -> f64 {
    8.0 * f64::EPSILON * params.p0 / (params.rho_liquid * params.r0)
}

#[test]
fn test_church_vs_marmottant_equilibrium() {
    // Both models should give similar results at equilibrium for elastic regime
    let params = BubbleParameters::default();
    let shell = ShellProperties::lipid_shell();

    let church = ChurchModel::new(params.clone(), shell.clone());
    let marmottant = MarmottantModel::new(params.clone(), shell, 0.5);

    let mut state_church = BubbleState::at_equilibrium(&params);
    let mut state_marmottant = BubbleState::at_equilibrium(&params);

    let accel_church = church
        .calculate_acceleration(&mut state_church, InstantaneousPressure::ZERO, 0.0)
        .unwrap();
    let accel_marmottant = marmottant
        .calculate_acceleration(&mut state_marmottant, InstantaneousPressure::ZERO, 0.0)
        .unwrap();

    // Both should analytically report exactly zero acceleration due to balanced equilibrium stress.
    assert!(accel_church.abs() < 1e-12);
    assert!(accel_marmottant.abs() <= equilibrium_rounding_bound(&params));
}

#[test]
fn test_shell_elastic_restoring_force() {
    // Test that shell elasticity provides restoring force
    let params = BubbleParameters::default();
    let shell = ShellProperties::lipid_shell();
    let model = ChurchModel::new(params.clone(), shell);

    let mut state = BubbleState::new(&params);

    // Compress bubble (R < R₀)
    state.radius = 0.8 * params.r0;
    state.wall_velocity = -10.0; // Inward velocity

    let accel_compressed = model
        .calculate_acceleration(&mut state, InstantaneousPressure::ZERO, 0.0)
        .unwrap();

    // Shell elasticity strictly resists compression. We know a compressed state
    // with inward velocity (v < 0) has a massive inward dynamic term (-1.5 * v^2 / R)
    // and internal gas pressure pushes outward. Since R = 0.8 R0, P_gas rises significantly,
    // leading to an outward restoring force (positive acceleration).
    assert!(
        accel_compressed > 0.0,
        "Compressed bubble must experience outward restoring force"
    );
}

#[test]
fn test_marmottant_buckling_reduces_stiffness() {
    let params = BubbleParameters::default();
    let shell = ShellProperties::lipid_shell();
    let chi = 0.5;
    let model = MarmottantModel::new(params, shell, chi);

    let r_b = model.shell_properties().r_buckling;

    // Surface tension in buckled vs elastic state
    let sigma_buckled = model.surface_tension(0.9 * r_b);
    let sigma_elastic = model.surface_tension(1.1 * r_b);

    // Buckled state should have zero or much lower surface tension
    assert!(sigma_buckled < sigma_elastic);
}

// ---- Hoff (2000) ----

#[test]
fn test_hoff_equilibrium_acceleration_is_zero() {
    // R=R0, v=0, p_ac=0: elastic [1−R0/R0]=0, p_gas=p_eq, surface=2σ/R0 ⇒ accel=0.
    let params = BubbleParameters::default();
    let model = HoffModel::new(params.clone(), ShellProperties::lipid_shell());
    let mut state = BubbleState::at_equilibrium(&params);
    let accel = model
        .calculate_acceleration(&mut state, InstantaneousPressure::ZERO, 0.0)
        .unwrap();
    assert!(
        accel.abs() < 1e-9,
        "Hoff equilibrium acceleration must be ~0, got {accel}"
    );
}

#[test]
fn test_hoff_compressed_bubble_restores_outward() {
    let params = BubbleParameters::default();
    let model = HoffModel::new(params.clone(), ShellProperties::lipid_shell());
    let mut state = BubbleState::new(&params);
    state.radius = 0.8 * params.r0;
    state.wall_velocity = 0.0;
    let accel = model
        .calculate_acceleration(&mut state, InstantaneousPressure::ZERO, 0.0)
        .unwrap();
    assert!(
        accel > 0.0,
        "Compressed Hoff bubble must restore outward, got {accel}"
    );
}

#[test]
fn test_hoff_shell_viscosity_resists_expansion() {
    // At R=R0 with outward velocity, shell + liquid viscous damping ⇒ accel < 0.
    let params = BubbleParameters::default();
    let model = HoffModel::new(params.clone(), ShellProperties::lipid_shell());
    let mut state = BubbleState::at_equilibrium(&params);
    state.wall_velocity = 1.0;
    let accel = model
        .calculate_acceleration(&mut state, InstantaneousPressure::ZERO, 0.0)
        .unwrap();
    assert!(
        accel < 0.0,
        "Outward velocity must be damped (accel<0), got {accel}"
    );
}

#[test]
fn test_hoff_reduces_to_church_when_shear_modulus_zero() {
    // Differential check: Hoff and Church differ ONLY in the elastic strain
    // measure; their viscous term (12 μ_s d Ṙ/R²) and the shared RP driver are
    // identical. With G_s = 0 the elastic terms both vanish ⇒ bit-identical accel.
    let params = BubbleParameters::default();
    let mut shell = ShellProperties::lipid_shell();
    shell.shear_modulus = 0.0;
    let church = ChurchModel::new(params.clone(), shell.clone());
    let hoff = HoffModel::new(params.clone(), shell);

    let mut s_church = BubbleState::new(&params);
    s_church.radius = 1.3 * params.r0;
    s_church.wall_velocity = 2.5;
    let mut s_hoff = s_church;

    let a_church = church
        .calculate_acceleration(
            &mut s_church,
            InstantaneousPressure::from_pascals(5e4),
            1e-6,
        )
        .unwrap();
    let a_hoff = hoff
        .calculate_acceleration(&mut s_hoff, InstantaneousPressure::from_pascals(5e4), 1e-6)
        .unwrap();
    assert!(
        (a_church - a_hoff).abs() < 1e-9 * a_church.abs().max(1.0),
        "G_s=0 ⇒ Hoff must equal Church: church={a_church}, hoff={a_hoff}"
    );
}

// ---- Sarkar (2005) ----

#[test]
fn test_sarkar_surface_tension_form() {
    // σ(R) = σ0 + E_s(R²/R0² − 1): σ(R0)=σ0; σ(√2 R0)=σ0+E_s.
    let params = BubbleParameters::default();
    let (sigma0, e_s, kappa_s) = (0.04, 1.0, 1e-8);
    let model = SarkarModel::new(params.clone(), sigma0, e_s, kappa_s);
    let r0 = params.r0;
    assert!((model.surface_tension(r0) - sigma0).abs() < 1e-12);
    let r = std::f64::consts::SQRT_2 * r0;
    assert!(
        (model.surface_tension(r) - (sigma0 + e_s)).abs() < 1e-12,
        "σ(√2·R0) should be σ0+E_s"
    );
}

#[test]
fn test_sarkar_equilibrium_acceleration_is_zero() {
    // σ(R0)=σ0, p_eq=p0+2σ0/R0, shell viscous=0 ⇒ accel=0 exactly at equilibrium.
    let params = BubbleParameters::default();
    let model = SarkarModel::new(params.clone(), 0.04, 1.0, 1e-8);
    let mut state = BubbleState::at_equilibrium(&params);
    let accel = model
        .calculate_acceleration(&mut state, InstantaneousPressure::ZERO, 0.0)
        .unwrap();
    assert!(
        accel.abs() < 1e-9,
        "Sarkar equilibrium acceleration must be ~0, got {accel}"
    );
}

#[test]
fn test_sarkar_surface_viscosity_resists_expansion() {
    // At R=R0 with outward velocity, the 4κ_s Ṙ/R² surface viscous stress (plus
    // liquid viscosity and inertia) gives accel < 0.
    let params = BubbleParameters::default();
    let model = SarkarModel::new(params.clone(), 0.04, 1.0, 1e-8);
    let mut state = BubbleState::at_equilibrium(&params);
    state.wall_velocity = 1.0;
    let accel = model
        .calculate_acceleration(&mut state, InstantaneousPressure::ZERO, 0.0)
        .unwrap();
    assert!(
        accel < 0.0,
        "Surface viscosity must damp expansion (accel<0), got {accel}"
    );
}

#[test]
fn test_sarkar_higher_elasticity_increases_restoring_stiffness() {
    // Larger E_s ⇒ stronger restoring at fixed compression: the surface-tension
    // term 2σ(R)/R is smaller at R<R0 for larger E_s (σ drops more), but the
    // dominant effect on the *expanded* side (R>R0) is a larger inward σ, i.e.
    // a stiffer restoring. Compare net inward stress at R = 1.2 R0, v = 0.
    let params = BubbleParameters::default();
    let soft = SarkarModel::new(params.clone(), 0.04, 0.2, 1e-8);
    let stiff = SarkarModel::new(params.clone(), 0.04, 2.0, 1e-8);
    let mut s1 = BubbleState::new(&params);
    s1.radius = 1.2 * params.r0;
    let mut s2 = s1;
    let a_soft = soft
        .calculate_acceleration(&mut s1, InstantaneousPressure::ZERO, 0.0)
        .unwrap();
    let a_stiff = stiff
        .calculate_acceleration(&mut s2, InstantaneousPressure::ZERO, 0.0)
        .unwrap();
    // Stiffer shell pulls the expanded bubble back harder ⇒ more negative accel.
    assert!(
        a_stiff < a_soft,
        "Higher E_s must give stronger inward restoring at R>R0: stiff={a_stiff}, soft={a_soft}"
    );
}

/// Marmottant et al. (2005): the buckling radius places σ(R₀) at the initial
/// tension and the rupture radius ends the elastic branch at the tension of
/// water, for whatever elasticity the model is given.
#[test]
fn marmottant_shell_rests_at_its_initial_tension_for_every_elasticity() {
    let params = BubbleParameters::default();
    for chi in [0.25, 0.5, 2.5] {
        for sigma_initial in [0.0, 0.01, 0.036] {
            let shell = ShellProperties {
                sigma_initial,
                ..ShellProperties::lipid_shell()
            };
            let model = MarmottantModel::new(params.clone(), shell, chi);
            let at_rest = model.surface_tension(params.r0);
            assert!(
                (at_rest - sigma_initial).abs() < 1.0e-14,
                "chi {chi}: sigma(R0) {at_rest} against {sigma_initial}"
            );
            let water = kwavers_core::constants::cavitation::SURFACE_TENSION_WATER;
            let at_rupture = model.surface_tension(model.shell_properties().r_rupture);
            assert!(
                (at_rupture - water).abs() < 1.0e-14,
                "chi {chi}: sigma(R_r) {at_rupture} against {water}"
            );
        }
    }
}

#[test]
fn marmottant_applies_radiation_damping_factor_while_other_shells_stay_incompressible() {
    use super::shell_model::EncapsulatedShellModel;

    let params = BubbleParameters::default();
    let shell = ShellProperties::lipid_shell();
    let marmottant = MarmottantModel::new(params.clone(), shell.clone(), 0.5);
    let church = ChurchModel::new(params.clone(), shell.clone());
    let hoff = HoffModel::new(params.clone(), shell);
    let sarkar = SarkarModel::new(params.clone(), 0.04, 1.0, 1e-8);

    assert!(marmottant.includes_radiation_damping());
    assert!(!church.includes_radiation_damping());
    assert!(!hoff.includes_radiation_damping());
    assert!(!sarkar.includes_radiation_damping());

    // Verify exact Marmottant (2005) eq. 3 factor (1 − 3γṘ/c) on p_gas,
    // while state.pressure_internal stores the bare internal gas pressure.
    let mut state = BubbleState::at_equilibrium(&params);
    state.radius = 0.7 * params.r0;
    state.wall_velocity = -50.0;
    let accel = marmottant
        .calculate_acceleration(&mut state, InstantaneousPressure::ZERO, 0.0)
        .unwrap();

    let gamma = state.gas_species.gamma();
    let p_gas =
        marmottant.equilibrium_gas_pressure() * (params.r0 / state.radius).powf(3.0 * gamma);
    let p_gas_damped = p_gas * (1.0 - 3.0 * gamma * state.wall_velocity / params.c_liquid);
    let surf = 2.0 * marmottant.effective_surface_tension(state.radius) / state.radius;
    let visc = params.viscous_wall_stress(state.wall_velocity, state.radius);
    let shell_s = marmottant.shell_stress(state.radius, state.wall_velocity);
    let expected = (p_gas_damped - params.p0 - surf - visc - shell_s)
        / (params.rho_liquid * state.radius)
        - 1.5 * state.wall_velocity * state.wall_velocity / state.radius;

    assert!(
        (accel - expected).abs() < 1e-9 * expected.abs().max(1.0),
        "accel={accel}, expected={expected}"
    );
    assert!(
        (state.pressure_internal - p_gas).abs() < 1e-9 * p_gas.abs().max(1.0),
        "pressure_internal must remain bare p_gas={p_gas}, got {}",
        state.pressure_internal
    );
}

#[test]
fn marmottant_honors_params_gamma_override() {
    let params_air = BubbleParameters::default();
    let params_pfc = BubbleParameters {
        gamma: 1.07,
        ..BubbleParameters::default()
    };
    let shell = ShellProperties::lipid_shell();
    let m_air = MarmottantModel::new(params_air.clone(), shell.clone(), 0.5);
    let m_pfc = MarmottantModel::new(params_pfc.clone(), shell, 0.5);

    let mut s_air = BubbleState::at_equilibrium(&params_air);
    let mut s_pfc = BubbleState::at_equilibrium(&params_pfc);
    s_air.radius = 0.5 * params_air.r0;
    s_pfc.radius = 0.5 * params_pfc.r0;

    let a_air = m_air
        .calculate_acceleration(&mut s_air, InstantaneousPressure::ZERO, 0.0)
        .unwrap();
    let a_pfc = m_pfc
        .calculate_acceleration(&mut s_pfc, InstantaneousPressure::ZERO, 0.0)
        .unwrap();
    // Smaller γ gives lower internal gas pressure on compression ⇒ smaller outward accel.
    assert!(
        a_pfc < a_air,
        "params.gamma=1.07 must yield lower compressed accel than 1.4: pfc={a_pfc}, air={a_air}"
    );
}
