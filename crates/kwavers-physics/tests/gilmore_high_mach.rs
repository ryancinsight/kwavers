//! Gilmore high-Mach regime (improvement pass 2026-11-28).
//!
//! Pins the public-API behaviour of the Mach regularisation that
//! replaced the `|u/C| > 0.99` hard error in
//! `GilmoreSolver::calculate_acceleration`: in-regime outputs are
//! unchanged (goldens recorded from the pre-change code), evaluations
//! beyond the old boundary succeed and stay finite, the excursion is
//! recorded in `BubbleState::mach_number` (against the local wall
//! sound speed), and `step_rk4` no longer freezes stages at the
//! boundary. Formula-level pinning (raw vs floored divisor) lives in
//! the in-crate unit tests in `gilmore/tests.rs`.

use aequitas::systems::si::quantities::PressureRate;
use kwavers_physics::acoustics::bubble_dynamics::gilmore::GilmoreSolver;
use kwavers_physics::acoustics::bubble_dynamics::{
    BubbleParameters, BubbleState, InstantaneousPressure,
};

fn state_at(params: &BubbleParameters, u: f64) -> BubbleState {
    let mut state = BubbleState::new(params);
    state.wall_velocity = u;
    state.wall_acceleration = 0.0;
    state
}

#[test]
fn gilmore_in_regime_golden_unchanged() {
    let params = BubbleParameters::default();
    let solver = GilmoreSolver::new(params.clone());
    let mut state = state_at(&params, 990.0);
    let got = solver
        .calculate_acceleration(
            &mut state,
            InstantaneousPressure::ZERO,
            PressureRate::from_base(0.0),
            0.0,
        )
        .expect("in-regime evaluation");
    let want = f64::from_bits(0xc264_355b_6075_4f4b);
    assert!(
        (got - want).abs() / want.abs() < 1e-12,
        "in-regime golden changed: got {got:.6e}, want {want:.6e}"
    );
    assert!(state.mach_number > 0.6 && state.mach_number < 0.99);
}

#[test]
fn gilmore_beyond_old_boundary_is_ok_finite_and_flagged() {
    let params = BubbleParameters::default();
    let solver = GilmoreSolver::new(params.clone());
    // Expansion beyond the local sound speed (old code: Err).
    let mut state = state_at(&params, 1600.0);
    let a = solver
        .calculate_acceleration(
            &mut state,
            InstantaneousPressure::ZERO,
            PressureRate::from_base(0.0),
            0.0,
        )
        .expect("expansion beyond old boundary must not error");
    assert!(a.is_finite());
    assert!(
        state.mach_number > 0.99,
        "excursion must be recorded: mach = {}",
        state.mach_number
    );
    // Violent collapse (old code: Err on the blanket |u/C| guard,
    // although the equation as written is regular for u < 0).
    let mut state = state_at(&params, -3000.0);
    let a = solver
        .calculate_acceleration(
            &mut state,
            InstantaneousPressure::ZERO,
            PressureRate::from_base(0.0),
            0.0,
        )
        .expect("collapse beyond old boundary must not error");
    assert!(a.is_finite());
    assert!(state.mach_number > 1.0);
}

#[test]
fn gilmore_step_rk4_through_boundary_does_not_freeze() {
    let params = BubbleParameters::default();
    let solver = GilmoreSolver::new(params.clone());
    // A bubble already collapsing at 1600 m/s: every RK4 stage sits
    // beyond the old error boundary, so the old code clamped all
    // stages to zero acceleration. The step must now produce the
    // end-of-step acceleration of the equation, not 0.
    let state = state_at(&params, -1600.0);
    let out = solver.step_rk4(
        &state,
        InstantaneousPressure::ZERO,
        PressureRate::from_base(0.0),
        0.0,
        1e-9,
    );
    assert!(out.radius.is_finite() && out.radius > 0.0);
    assert!(
        out.wall_acceleration != 0.0,
        "stage accelerations must not be frozen at the old boundary"
    );
    assert!(out.mach_number > 0.99);
}
