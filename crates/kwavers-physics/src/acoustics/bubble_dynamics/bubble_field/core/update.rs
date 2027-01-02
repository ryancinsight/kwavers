use kwavers_receiver::SensorTraces;
use leto::Array3;

use crate::acoustics::bubble_dynamics::{
    acoustic_pressure::InstantaneousPressure,
    adaptive_integration::integrate_bubble_dynamics_adaptive,
};
use aequitas::systems::si::quantities::PressureRate;

use super::model::{BubbleField, BubbleFieldSolver};

impl BubbleField {
    /// Advance all bubbles by one time step.
    ///
    /// Each bubble is integrated with local acoustic pressure plus secondary
    /// Bjerknes pressure from all other bubbles, evaluated explicitly at t^n.
    ///
    /// The pressures passed here are INSTANTANEOUS field values
    /// (`p_∞(t) − p0` and its time derivative), as the Keller–Miksis /
    /// Keller–Herring models require (see the drive contract on
    /// `AdaptiveBubbleModel::calculate_acceleration`). A wave-solver field
    /// is a broadband time series, not a single-frequency tone, so there is
    /// no amplitude to extract — the instantaneous form is the only one
    /// that can represent it, and the secondary Bjerknes pressures are
    /// instantaneous by construction.
    pub fn update(
        &mut self,
        pressure_field: &Array3<f64>,
        dp_dt_field: &Array3<f64>,
        dt: f64,
        t: f64,
    ) {
        let secondary_pressures = if self.bubbles.len() > 1 {
            self.secondary_pressures()
        } else {
            Vec::new()
        };

        // An unmodified map yields `iter` and `iter_mut` in the same order, so
        // entry `n` of the coupling pass belongs to the `n`-th bubble here.
        for (n, (&pos, state)) in self.bubbles.iter_mut().enumerate() {
            let (i, j, k) = pos;
            // Dense field arrays stay scalar numerical storage (ADR 070);
            // each sampled value is wrapped at the model boundary.
            let p_acoustic = InstantaneousPressure::from_pascals(pressure_field[[i, j, k]]);
            let dp_dt = PressureRate::from_base(dp_dt_field[[i, j, k]]);
            let p_secondary = secondary_pressures.get(n).map_or(0.0, |&(source, p)| {
                debug_assert_eq!(source, pos, "invariant: coupling order matches the map");
                p
            });
            let p_secondary = InstantaneousPressure::from_pascals(p_secondary);
            let p_effective = p_acoustic + p_secondary;

            let integrate = match &self.solver {
                BubbleFieldSolver::KellerMiksis(model) => {
                    integrate_bubble_dynamics_adaptive(model, state, p_effective, dp_dt, dt, t)
                }
                BubbleFieldSolver::KellerHerring(model) => {
                    integrate_bubble_dynamics_adaptive(model, state, p_effective, dp_dt, dt, t)
                }
                BubbleFieldSolver::RayleighPlesset(model) => {
                    integrate_bubble_dynamics_adaptive(model, state, p_effective, dp_dt, dt, t)
                }
            };

            if let Err(e) = integrate {
                // One bubble's adaptive-step failure must not abort the whole
                // field; log at a meaningful boundary and continue with the
                // remaining bubbles.
                log::warn!("bubble dynamics integration failed at ({i}, {j}, {k}): {e:?}");
            }
        }

        self.record_history(t);
    }

    /// Record one time-major step of the tracked bubbles' radius and
    /// temperature. The tracked set is fixed, in ascending grid order, at the
    /// first recorded step.
    fn record_history(&mut self, t: f64) {
        if self.time_history.is_empty() {
            self.history_positions = self.bubbles.keys().copied().collect();
            self.history_positions.sort_unstable();
            let n_tracked = self.history_positions.len();
            self.radius_history = SensorTraces::new(n_tracked);
            self.temperature_history = SensorTraces::new(n_tracked);
        }
        self.time_history.push(t);

        let bubbles = &self.bubbles;
        let tracked = || self.history_positions.iter().map(|pos| bubbles.get(pos));
        self.radius_history
            .push_step(tracked().map(|state| state.map_or(f64::NAN, |s| s.radius)));
        self.temperature_history
            .push_step(tracked().map(|state| state.map_or(f64::NAN, |s| s.temperature)));
    }
}
