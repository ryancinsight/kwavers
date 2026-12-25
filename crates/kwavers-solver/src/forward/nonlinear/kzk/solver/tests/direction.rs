//! Absorption per axial step under the backward `Attenuate` policy must not
//! depend on the march direction (#1412, #1841).

use crate::forward::nonlinear::kzk::{
    BackwardAbsorption, KZKConfig, KZKSolver, PropagationDirection,
};
use kwavers_core::constants::numerical::{MHZ_TO_HZ, TWO_PI};
use kwavers_medium::absorption::power_law::power_law_db_cm_to_np_m;
use leto::Array2;

/// Absorption-only plane-wave grid: 8 samples per 1 MHz period, 32 whole
/// periods, so 1 MHz is bin 32 and the Nyquist bin is 4 MHz.
pub(super) fn plane_wave_config(
    direction: PropagationDirection,
    steps: usize,
    backward_absorption: BackwardAbsorption,
) -> KZKConfig {
    KZKConfig {
        nx: 4,
        ny: 4,
        nz: steps,
        nt: 256,
        dx: 1.0e-3,
        dz: 0.5e-3,
        dt: 1.0 / (8.0 * MHZ_TO_HZ),
        alpha0: 0.5,
        alpha_power: 1.1,
        include_diffraction: false,
        include_nonlinearity: false,
        include_absorption: true,
        propagation_direction: direction,
        backward_absorption,
        frequency: MHZ_TO_HZ,
        ..Default::default()
    }
}

/// Amplitude of the `frequency` component of a real retarded-time signal.
pub(super) fn amplitude_at(signal: &[f64], frequency: f64, dt: f64) -> f64 {
    let (mut c, mut s) = (0.0, 0.0);
    for (t, p) in signal.iter().enumerate() {
        let phase = TWO_PI * frequency * t as f64 * dt;
        c += p * phase.cos();
        s += p * phase.sin();
    }
    2.0 * c.hypot(s) / signal.len() as f64
}

/// Retarded-time signal at (1, 1) after `steps` z-steps from a unit 1 MHz
/// plane-wave source.
fn signal_after(
    direction: PropagationDirection,
    steps: usize,
    backward_absorption: BackwardAbsorption,
) -> (Vec<f64>, KZKConfig) {
    let config = plane_wave_config(direction, steps, backward_absorption);
    let mut solver = KZKSolver::new(config.clone()).expect("solver");
    solver.set_source(
        Array2::from_elem([config.nx, config.ny], 1.0),
        config.frequency,
    );
    solver.solve(steps).expect("solve");
    (solver.get_time_signal(1, 1), config)
}

/// #1412 regression under `BackwardAbsorption::Attenuate`: 100 backward
/// steps of 0.5 mm through 0.5 dB/(cm·MHz^1.1) must attenuate the 1 MHz
/// fundamental by exp(−α(f₀)·L) = exp(−5.756 Np/m · 0.05 m) ≈ 0.7499, exactly
/// like the forward march (Szabo 1994, eq. 2), not by exp(−2αL) ≈ 0.5623.
/// The policy reproduces the pre-#1841 backward march bit for bit: the
/// backward signal equals the forward one exactly.
#[test]
fn backward_march_attenuates_like_forward() {
    let steps = 100;
    let policy = BackwardAbsorption::Attenuate;
    let (forward, config) = signal_after(PropagationDirection::Forward, steps, policy);
    let (backward, _) = signal_after(PropagationDirection::Backward, steps, policy);

    let alpha = power_law_db_cm_to_np_m(config.alpha0, config.alpha_power, config.frequency);
    let expected = (-alpha * steps as f64 * config.dz).exp();
    let forward_amplitude = amplitude_at(&forward, config.frequency, config.dt);
    let backward_amplitude = amplitude_at(&backward, config.frequency, config.dt);
    assert!(
        (forward_amplitude - expected).abs() < 1e-9,
        "forward {forward_amplitude} vs {expected}"
    );
    assert!(
        (backward_amplitude - expected).abs() < 1e-9,
        "backward {backward_amplitude} vs {expected} (doubled would be {})",
        expected * expected
    );
    assert_eq!(forward, backward, "Attenuate must match the forward step");
}
