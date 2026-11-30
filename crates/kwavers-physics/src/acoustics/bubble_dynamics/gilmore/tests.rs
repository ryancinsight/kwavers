use super::wall_mach::WALL_MACH_COEFFICIENT_FLOOR;
use super::*;
use crate::acoustics::bubble_dynamics::acoustic_pressure::InstantaneousPressure;
use aequitas::systems::si::quantities::PressureRate;
use kwavers_core::constants::ATMOSPHERIC_PRESSURE;
use kwavers_core::constants::numerical::TWO_PI;

#[test]
fn test_gilmore_initialization() {
    let params = BubbleParameters::default();
    let solver = GilmoreSolver::new(params.clone());

    assert!(solver.tait_b > 0.0);
    assert!(solver.tait_n > 1.0);
    // Enthalpy at ambient pressure must be positive (Tait EOS guarantee for p0 > 0).
    let h_ambient = GilmoreSolver::calculate_enthalpy(
        params.p0,
        params.rho_liquid,
        solver.tait_b,
        solver.tait_n,
    );
    assert!(h_ambient > 0.0, "h_ambient = {h_ambient}");
}

#[test]
fn test_sound_speed_calculation() {
    let params = BubbleParameters::default();
    let solver = GilmoreSolver::new(params);

    // At atmospheric pressure, sound speed should be close to 1500 m/s
    let c = solver.calculate_sound_speed(ATMOSPHERIC_PRESSURE);
    assert!(c > 1400.0 && c < 1600.0);

    // At higher pressure, sound speed increases
    let c_high = solver.calculate_sound_speed(10.0 * ATMOSPHERIC_PRESSURE);
    assert!(c_high > c);
}

/// Theorem: a bubble initialized at the correct mechanical equilibrium
/// (Young-Laplace: p_gas = p0 + 2σ/R0, no acoustic driving) must remain
/// stable under one RK4 step.
///
/// With the corrected Gilmore gas pressure closure
///   p_gas = (p0 + 2σ/R0 − pv)·(R0/R)^{3γ} + pv
/// the bubble-wall pressure at R = R0 satisfies:
///   p_wall = p_gas − 2σ/R0 = p0
/// which matches the far-field p_inf = p0, giving H = 0 and R̈ ≈ 0.
/// The radius after one step must therefore remain within 0.1% of R0.
/// # Panics
/// - Panics if post-step radius deviates by more than 0.1% from R0.
#[test]
fn step_rk4_bubble_stable_at_equilibrium() {
    let params = BubbleParameters::default();
    let solver = GilmoreSolver::new(params.clone());
    let state = BubbleState::at_equilibrium(&params);
    let r0 = state.radius;

    let dt = 1e-8; // 10 ns step
    let out = solver.step_rk4(
        &state,
        InstantaneousPressure::ZERO,
        PressureRate::from_base(0.0),
        0.0,
        dt,
    );

    assert!(
        out.radius > 0.0,
        "radius must stay positive after RK4 step; got {:.3e} m",
        out.radius
    );
    // Radius must not drift more than 0.1% from equilibrium
    let deviation = (out.radius - r0).abs() / r0;
    assert!(
        deviation < 1e-3,
        "bubble must remain near equilibrium; R0 = {r0:.3e} m, R1 = {:.3e} m (deviation {:.2e})",
        out.radius,
        deviation
    );
}

/// Theorem: under a compressive driving pressure (p_acoustic > 0, so
/// p_inf = p0 + p_acoustic > p0), a bubble initially at rest must
/// contract (Ṙ < 0) after one step.
///
/// `p_acoustic` is the INSTANTANEOUS far-field acoustic pressure (see
/// the contract on `GilmoreSolver::calculate_acceleration`); the
/// evaluation time is arbitrary here because the pressure value itself
/// is what compresses. `dp_dt = 0` is the tone's derivative at the
/// quarter-period (cos(π/2) = 0).
/// # Panics
/// - Panics if assertion fails: `radius must remain positive; got {}`.
/// - Panics if assertion fails: `compressive driving must yield non-positive wall velocity; got {:.4e}`.
///
#[test]
fn step_rk4_compressive_forcing_contracts_bubble() {
    let params = BubbleParameters::default();
    let solver = GilmoreSolver::new(params.clone());
    let state = BubbleState::new(&params);

    let t_quarter = 0.25 / params.driving_frequency;
    let p_acoustic = 200_000.0_f64; // 200 kPa — well above ambient
    let dt = 1e-8;

    let out = solver.step_rk4(
        &state,
        InstantaneousPressure::from_pascals(p_acoustic),
        PressureRate::from_base(0.0),
        t_quarter,
        dt,
    );
    assert!(
        out.radius > 0.0,
        "radius must remain positive; got {}",
        out.radius
    );
    // p_inf = p₀ + p_acoustic > p₀.
    // The increased external pressure must compress the bubble: Ṙ < 0.
    assert!(
        out.wall_velocity <= 0.0,
        "compressive driving must yield non-positive wall velocity; got {:.4e}",
        out.wall_velocity
    );
}

/// Theorem: `estimate_enthalpy_derivative` must genuinely depend on state.
///
/// Two `BubbleState` instances that differ only in `wall_acceleration` (R̈)
/// must produce different `dH/dt` values because the viscous and polytropic
/// contributions to `dp_wall/dt` include the `−4μR̈/R` term.
///
/// Also verifies the analytical form at zero wall-velocity (U = 0):
///   dp_wall/dt = −4μR̈/R  (viscous term only; gas and surface terms vanish with U=0)
///   dH_wall/dt = −4μR̈ / (R · ρ_wall)
///   dH_inf/dt  = dp_dt / ρ_inf, with dp_dt the time derivative of the
///                INSTANTANEOUS far-field pressure (now an explicit
///                argument; the test passes the tone's derivative
///                p_a·ω·cos(ωt), which is p_a·ω at t = 0)
///   dH/dt      = dH_wall_dt − dH_inf_dt
/// # Panics
/// - Panics if `acceleration A`.
/// - Panics if `acceleration B`.
///
#[test]
fn enthalpy_derivative_uses_state_wall_acceleration() {
    let params = BubbleParameters::default();
    let solver = GilmoreSolver::new(params.clone());

    let mut state_a = BubbleState::new(&params);
    state_a.wall_velocity = 0.0; // U = 0 isolates the R̈ term
    state_a.wall_acceleration = 0.0;

    let mut state_b = state_a;
    state_b.wall_acceleration = 1.0e6; // non-zero R̈ affects dp_wall/dt

    let p_acoustic = 1.0e5; // 100 kPa driving (instantaneous value at t = 0)
    let omega = TWO_PI * params.driving_frequency;
    let t = 0.0;
    // The tone's derivative at t = 0: dp/dt = p_a·ω·cos(0) = p_a·ω.
    let dp_dt = PressureRate::from_base(p_acoustic * omega);

    // Need access to the private method through calculate_acceleration indirectly.
    // Use calculate_acceleration which calls estimate_enthalpy_derivative internally.
    // Two states with different R̈ but identical (R, U, gas) must give different R̈_out.
    let r_ddot_a = solver
        .calculate_acceleration(
            &mut state_a,
            InstantaneousPressure::from_pascals(p_acoustic),
            dp_dt,
            t,
        )
        .expect("acceleration A");
    let r_ddot_b = solver
        .calculate_acceleration(
            &mut state_b,
            InstantaneousPressure::from_pascals(p_acoustic),
            dp_dt,
            t,
        )
        .expect("acceleration B");

    // The Gilmore RHS includes (1 − U/C)·R/C · dH/dt; with U = 0:
    // R̈ = [(1+0)·H + (1−0)·R/C · dH/dt − 3/2·U²] / [R·(1−0)]
    //    = [H + R/C · dH/dt] / R
    // Two different R̈-dependent dH/dt must produce different output R̈_out.
    assert_ne!(
        r_ddot_a, r_ddot_b,
        "estimate_enthalpy_derivative must depend on state.wall_acceleration; \
         got identical accelerations {:.6e} with R̈=0 and R̈=1e6",
        r_ddot_a
    );

    // ── Analytical check at U=0, t=0 (cos(ω·0) = 1) ───────────────────
    // Corrected gas pressure closure: p_gas = (p0 + 2σ/R0 − pv)·(R0/R)^{3γ} + pv
    // dp_gas/dt    = 0  (U = 0)
    // dp_surface/dt = 0  (U = 0)
    // dp_viscous/dt = −4μ·R̈_a / R  = 0   (R̈_a = 0)
    // dp_inf/dt    = dp_dt = p_a · ω (the tone's derivative at t = 0)
    // dH_inf/dt    = p_a · ω / ρ_inf
    // → dH/dt_a    = 0 − p_a · ω / ρ_inf
    // p_inf is the far-field pressure at t = 0: p0 + p_acoustic (the
    // instantaneous value passed), not p0 alone.
    let p_inf = params.p0 + p_acoustic;
    let rho_inf = params.rho_liquid;
    let b = solver.tait_b;
    let n = solver.tait_n;
    let gamma = state_a.gas_species.gamma();
    let r = state_a.radius;
    let p_eq = params.p0 + 2.0 * params.sigma / params.r0 - params.pv;
    let p_gas = p_eq * (params.r0 / r).powf(3.0 * gamma) + params.pv;
    let p_wall_a = p_gas - 2.0 * params.sigma / r; // U=0 → viscous term zero
    let rho_wall_a = rho_inf * ((p_wall_a + b) / (p_inf + b)).powf(1.0 / n);
    let _ = rho_wall_a; // used to verify no panic on non-trivial density
    let expected_dh_dt_a = -(p_acoustic * omega) / rho_inf;

    // The acceleration from Gilmore at U=0 is: R̈ = [H + R/C·dH/dt] / R
    let h_wall_a = GilmoreSolver::calculate_enthalpy(p_wall_a, rho_inf, b, n);
    let h_inf_a = GilmoreSolver::calculate_enthalpy(p_inf, rho_inf, b, n);
    let h_a = h_wall_a - h_inf_a;
    let c_a = solver.calculate_sound_speed(p_wall_a);
    let expected_r_ddot_a = (h_a + r / c_a * expected_dh_dt_a) / r;

    let rel_err = (r_ddot_a - expected_r_ddot_a).abs() / expected_r_ddot_a.abs().max(1.0);
    assert!(
        rel_err < 1e-10,
        "Analytical Gilmore acceleration mismatch: expected {:.6e}, got {:.6e} \
         (relative error {:.2e})",
        expected_r_ddot_a,
        r_ddot_a,
        rel_err
    );
}

#[test]
fn test_gilmore_vs_keller_miksis_threshold() {
    let params = BubbleParameters::default();
    let solver = GilmoreSolver::new(params.clone());
    let mut state = BubbleState::new(&params);

    // Low amplitude - shouldn't need Gilmore
    state.wall_velocity = 10.0; // m/s
    assert!(!solver.should_use_gilmore(&state));

    // High amplitude - should use Gilmore
    state.wall_velocity = 200.0; // m/s (Mach > 0.1)
    assert!(solver.should_use_gilmore(&state));
}

// ── High-Mach regime (improvement pass 2026-11-28) ─────────────────────
//
// The old `|u/C| > 0.99` hard error is replaced by the sign-preserving
// floor on the divisor coefficient (see the Mach contract on
// `calculate_acceleration`). These tests pin: (1) in-regime outputs are
// unchanged (goldens recorded from the pre-change code), (2) beyond the
// old boundary the result equals the Gilmore equation as written —
// raw divisor outside the floor band, floored divisor inside it — and
// (3) the excursion is recorded in `state.mach_number`.

/// Numerator of the Gilmore RHS and the wall Mach ratio `u/C`, computed
/// by transcribing `calculate_acceleration`'s documented formula with
/// the module's own helpers. Returns `(rhs − nonlinear_term, u_c)`.
fn gilmore_parts(
    solver: &GilmoreSolver,
    state: &BubbleState,
    p_acoustic: f64,
    dp_dt: PressureRate,
) -> (f64, f64) {
    let params = &solver.params;
    let r = state.radius;
    let u = state.wall_velocity;
    let p_inf = params.p0 + p_acoustic;
    let gamma = state.gas_species.gamma();
    let p_eq = params.p0 + params.surface_tension_pressure(params.r0) - params.pv;
    let p_gas = p_eq * (params.r0 / r).powf(3.0 * gamma) + params.pv;
    let p_wall = p_gas - params.surface_tension_pressure(r) - params.viscous_wall_stress(u, r);
    let h =
        GilmoreSolver::calculate_enthalpy(p_wall, params.rho_liquid, solver.tait_b, solver.tait_n)
            - GilmoreSolver::calculate_enthalpy(
                p_inf,
                params.rho_liquid,
                solver.tait_b,
                solver.tait_n,
            );
    let c_wall = solver.calculate_sound_speed(p_wall);
    let dh_dt = solver.estimate_enthalpy_derivative(state, p_wall, dp_dt);
    let u_c = u / c_wall;
    let rhs = (1.0 + u_c).mul_add(h, (1.0 - u_c) * r / c_wall * dh_dt);
    let nonlinear_term = 1.5 * (1.0 - u_c / 3.0) * u * u;
    (rhs - nonlinear_term, u_c)
}

fn gilmore_state(params: &BubbleParameters, radius_frac: f64, u: f64) -> BubbleState {
    let mut state = BubbleState::new(params);
    state.radius = params.r0 * radius_frac;
    state.wall_velocity = u;
    state.wall_acceleration = 0.0;
    state
}

#[test]
fn gilmore_in_regime_goldens_unchanged() {
    // Golden bit patterns recorded from the pre-change implementation
    // (velocity scan, dp_dt = 0, wall_acceleration = 0). Asserted to
    // 1e-12 relative — the change is constructed to be bit-identical
    // in-regime; the tolerance only absorbs platform powf variation.
    let params = BubbleParameters::default();
    let solver = GilmoreSolver::new(params.clone());
    let cases: [(f64, f64, f64, u64); 5] = [
        (1.0, 0.0, -990.0, 0xc249_0e36_51bf_6c94),
        (1.0, 0.0, 495.0, 0xc236_e871_a9ce_f0c9),
        (1.0, 0.0, 990.0, 0xc264_355b_6075_4f4b),
        (0.5, 0.0, 0.0, 0x41ca_3a35_33ee_86a4),
        (1.0, 200_000.0, 990.0, 0xc264_36df_60f3_2c49),
    ];
    for (frac, p_ac, u, bits) in cases {
        let mut state = gilmore_state(&params, frac, u);
        let got = solver
            .calculate_acceleration(
                &mut state,
                InstantaneousPressure::from_pascals(p_ac),
                PressureRate::from_base(0.0),
                0.0,
            )
            .expect("in-regime evaluation must succeed");
        let want = f64::from_bits(bits);
        let rel = (got - want).abs() / want.abs().max(1.0);
        assert!(
            rel < 1e-12,
            "golden mismatch at frac={frac}, p={p_ac}, u={u}: got {got:.6e}, want {want:.6e}"
        );
    }
    // step_rk4 golden (production entry point), pre-change bits.
    let state = BubbleState::new(&params);
    let out = solver.step_rk4(
        &state,
        InstantaneousPressure::from_pascals(200_000.0),
        PressureRate::from_base(0.0),
        0.0,
        1e-8,
    );
    let want_r = f64::from_bits(0x3ed4_f68f_47c7_6db8);
    let want_v = f64::from_bits(0xbfd9_9d12_ac7f_3922);
    assert!((out.radius - want_r).abs() / want_r < 1e-12);
    assert!((out.wall_velocity - want_v).abs() / want_v.abs() < 1e-12);
}

#[test]
fn gilmore_beyond_old_boundary_matches_equation_as_written() {
    let params = BubbleParameters::default();
    let solver = GilmoreSolver::new(params.clone());
    // Velocities whose |1 − u/C| clears the 0.01 floor band on both
    // sides of the old 0.99 boundary: the production result must equal
    // the raw (unregularised) Gilmore RHS exactly (to transcription
    // precision), and the recorded Mach must match |u|/C_wall.
    for u in [1600.0, -1600.0, -3000.0, 3000.0] {
        let mut state = gilmore_state(&params, 1.0, u);
        let (numerator, u_c) = gilmore_parts(&solver, &state, 0.0, PressureRate::from_base(0.0));
        assert!(
            (1.0 - u_c).abs() > WALL_MACH_COEFFICIENT_FLOOR,
            "test velocity u={u} must sit outside the floor band (u/C = {u_c})"
        );
        let got = solver
            .calculate_acceleration(
                &mut state,
                InstantaneousPressure::ZERO,
                PressureRate::from_base(0.0),
                0.0,
            )
            .expect("beyond-boundary evaluation must no longer error");
        let want = numerator / (state.radius * (1.0 - u_c));
        let rel = (got - want).abs() / want.abs().max(1.0);
        assert!(
            rel < 1e-12,
            "raw-formula mismatch at u={u}: got {got:.6e}, want {want:.6e}"
        );
        assert!(got.is_finite());
        assert!(
            (state.mach_number - u_c.abs()).abs() < 1e-12,
            "mach_number must record |u|/C_wall: got {}, u/C = {u_c}",
            state.mach_number
        );
    }
}

#[test]
fn gilmore_inside_floor_band_uses_floored_divisor() {
    let params = BubbleParameters::default();
    let solver = GilmoreSolver::new(params.clone());
    // Drive u/C to ≈ 0.995 (1 − u/C = 0.005, inside the floor band) by
    // fixed-point iteration on the recorded Mach.
    let mut u = 1470.0;
    for _ in 0..4 {
        let probe = gilmore_state(&params, 1.0, u);
        let (_, u_c) = gilmore_parts(&solver, &probe, 0.0, PressureRate::from_base(0.0));
        u *= 0.995 / u_c;
    }
    let mut state = gilmore_state(&params, 1.0, u);
    let (numerator, u_c) = gilmore_parts(&solver, &state, 0.0, PressureRate::from_base(0.0));
    assert!(
        (1.0 - u_c).abs() < WALL_MACH_COEFFICIENT_FLOOR && u_c < 1.0,
        "iteration must land inside the floor band below u/C = 1 (u/C = {u_c})"
    );
    let got = solver
        .calculate_acceleration(
            &mut state,
            InstantaneousPressure::ZERO,
            PressureRate::from_base(0.0),
            0.0,
        )
        .expect("inside-band evaluation must succeed");
    let want = numerator / (state.radius * WALL_MACH_COEFFICIENT_FLOOR);
    let rel = (got - want).abs() / want.abs().max(1.0);
    assert!(
        rel < 1e-12,
        "floored-divisor mismatch: got {got:.6e}, want {want:.6e}"
    );
    assert!(got.is_finite());
}
