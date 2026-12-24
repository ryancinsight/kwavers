//! Absorption per axial step under the backward `Attenuate` policy must not
//! depend on the march direction (#1412, #1841).

use crate::forward::nonlinear::kzk::{
    BackwardAbsorption, KZKConfig, KZKSolver, PropagationDirection,
};
use kwavers_core::constants::numerical::{MHZ_TO_HZ, TWO_PI};
use kwavers_medium::absorption::power_law::power_law_db_cm_to_np_m;
use leto::Array2;

/// Plane-wave fundamental amplitude after `steps` absorption-only z-steps.
fn fundamental_after(direction: PropagationDirection, steps: usize) -> (f64, KZKConfig) {
    let frequency = MHZ_TO_HZ;
    // 8 samples per period, 32 whole periods: the fundamental is bin 32.
    let nt = 256;
    let config = KZKConfig {
        nx: 4,
        ny: 4,
        nz: steps,
        nt,
        dx: 1.0e-3,
        dz: 0.5e-3,
        dt: 1.0 / (8.0 * frequency),
        alpha0: 0.5,
        alpha_power: 1.1,
        include_diffraction: false,
        include_nonlinearity: false,
        include_absorption: true,
        propagation_direction: direction,
        backward_absorption: BackwardAbsorption::Attenuate,
        frequency,
        ..Default::default()
    };
    let mut solver = KZKSolver::new(config.clone()).expect("solver");
    solver.set_source(Array2::from_elem([config.nx, config.ny], 1.0), frequency);
    solver.solve(steps).expect("solve");

    let signal = solver.get_time_signal(1, 1);
    let (mut c, mut s) = (0.0, 0.0);
    for (t, p) in signal.iter().enumerate() {
        let phase = TWO_PI * frequency * t as f64 * config.dt;
        c += p * phase.cos();
        s += p * phase.sin();
    }
    (2.0 * c.hypot(s) / nt as f64, config)
}

/// #1412 regression: 100 backward steps of 0.5 mm through
/// 0.5 dB/(cm·MHz^1.1) must attenuate the 1 MHz fundamental by
/// exp(−α(f₀)·L) = exp(−5.756 Np/m · 0.05 m) ≈ 0.7499, exactly like the
/// forward march (Szabo 1994, eq. 2), not by exp(−2αL) ≈ 0.5623.
#[test]
fn backward_march_attenuates_like_forward() {
    let steps = 100;
    let (forward, config) = fundamental_after(PropagationDirection::Forward, steps);
    let (backward, _) = fundamental_after(PropagationDirection::Backward, steps);

    let alpha = power_law_db_cm_to_np_m(config.alpha0, config.alpha_power, config.frequency);
    let expected = (-alpha * steps as f64 * config.dz).exp();
    assert!(
        (forward - expected).abs() < 1e-9,
        "forward {forward} vs {expected}"
    );
    assert!(
        (backward - expected).abs() < 1e-9,
        "backward {backward} vs {expected} (doubled would be {})",
        expected * expected
    );
}
