//! Error-controlled integration of the encapsulated-bubble balance.
//!
//! At an inertial collapse the compressed gas is a stiff spring: the wall
//! responds at `ω = √((3γ + 1)·p_gas/(ρR²))`, far above the drive frequency,
//! so a fixed explicit step that resolves the drive leaves its stability
//! region. The shell damping rate `4κ_s/(ρR³)` also grows as the bubble
//! shrinks, but in a 2 µm lipid-coated bubble the gas passes the limit first.
//!
//! [`ShellIntegrator`] advances `(R, Ṙ)` with Horae's Dormand–Prince 5(4)
//! pair, lets the embedded error set the step, and reads output samples off
//! the steps by interpolation, so a fine output grid does not shorten them.

use super::model::EncapsulatedShellModel;
use crate::acoustics::bubble_dynamics::acoustic_pressure::InstantaneousPressure;
use crate::acoustics::bubble_dynamics::bubble_state::BubbleState;
use aequitas::systems::si::quantities::{Dimensionless, Time};
use horae::adaptive::{
    AdaptiveController, AdaptiveObservation, AdaptiveReport, AdaptiveTolerances, StepDecision,
    StepScaleLimits,
};
use horae::integration::tableau::DormandPrince;
use horae::integration::{step_embedded_into, EmbeddedOutputs, StepWorkspace};
use horae::system::ExplicitSystem;
use horae::time::{Instant, StepSize};
use kwavers_core::error::{KwaversError, KwaversResult, PhysicsError};
use std::cell::Cell;

/// Local error allowed per step, relative to `R` and to `|Ṙ| + √(p0/ρ)`.
const TOLERANCE: f64 = 1e-8;
/// Step factor after a trial that left the model domain (`R ≤ 0`, overflow).
const FAILED_TRIAL_SCALE: f64 = 0.1;
/// Trial steps allowed while time advances by less than the longest step. The
/// count restarts with every such advance, so it limits the work per unit of
/// simulated time however far apart the output samples are.
const MAX_STALLED_ATTEMPTS: usize = 1_000_000;

/// Integrates one shelled bubble from rest at `t = 0` under the drive
/// `p_ac(t)`, which is sampled at the stage times.
pub(crate) struct ShellIntegrator<'a, Model, Drive> {
    system: ShellSystem<'a, Model, Drive>,
    workspace: StepWorkspace<f64, 7>,
    controller: AdaptiveController<f64>,
    /// `√(p0/ρ)`, the wall speed ambient pressure drives.
    velocity_scale: f64,
    /// Longest step `s`, so that no step can pass over a drive cycle.
    max_step: f64,
    /// Proposed next step `s`.
    step: f64,
    /// Trials since time reached `progress_mark`.
    stalled_attempts: usize,
    /// Time `s` at which the trial count last restarted.
    progress_mark: f64,
    /// Ends of the last accepted step.
    previous: Knot,
    current: Knot,
}

impl<'a, Model, Drive> ShellIntegrator<'a, Model, Drive>
where
    Model: EncapsulatedShellModel,
    Drive: Fn(f64) -> InstantaneousPressure,
{
    /// Integrator for `model` under `drive`, a tone of period `period` seconds.
    ///
    /// # Errors
    /// Returns an error if the model rejects the rest state or the provider
    /// rejects its configuration.
    pub(crate) fn new(model: &'a Model, drive: Drive, period: f64) -> KwaversResult<Self> {
        let params = model.params();
        let rest = BubbleState::new(params);
        let system = ShellSystem { model, drive, rest };
        let start = system.knot(0.0, [rest.radius, rest.wall_velocity])?;
        Ok(Self {
            workspace: StepWorkspace::new(2).map_err(|_| convergence_failure(0, period))?,
            controller: AdaptiveController::from_tolerances(
                AdaptiveTolerances {
                    absolute: TOLERANCE,
                    relative: Dimensionless::from_base(0.0),
                },
                StepScaleLimits {
                    safety: Dimensionless::from_base(0.9),
                    min: Dimensionless::from_base(0.2),
                    max: Dimensionless::from_base(5.0),
                },
            )
            .map_err(|_| convergence_failure(0, period))?,
            velocity_scale: (params.p0 / params.rho_liquid).sqrt(),
            max_step: period / 20.0,
            step: period / 1000.0,
            stalled_attempts: 0,
            progress_mark: start.time,
            previous: start,
            current: start,
            system,
        })
    }

    /// `(R, Ṙ)` at time `t`, stepping forward as needed. Calls must not go
    /// back past the start of the last step.
    ///
    /// # Errors
    /// Returns a convergence failure if the tolerance needs a step too short to
    /// advance time, or so short that time has stalled.
    pub(crate) fn state_at(&mut self, t: f64) -> KwaversResult<(f64, f64)> {
        while self.current.time < t {
            let start = self.current.time;
            if start + self.step <= start || self.stalled_attempts >= MAX_STALLED_ATTEMPTS {
                return Err(convergence_failure(self.stalled_attempts, t - start));
            }
            self.try_step();
        }
        Ok(self.previous.interpolate(&self.current, t))
    }

    /// Try one step of the proposed length and update the proposal.
    fn try_step(&mut self) {
        self.stalled_attempts += 1;
        let Some((report, knot)) = self.trial() else {
            self.step *= FAILED_TRIAL_SCALE;
            return;
        };
        let suggested = report.suggested_step().into_time().into_base();
        self.step = suggested.min(self.max_step);
        if report.decision() == StepDecision::Accept {
            self.previous = self.current;
            self.current = knot;
            if knot.time - self.progress_mark >= self.max_step {
                self.progress_mark = knot.time;
                self.stalled_attempts = 0;
            }
        }
    }

    /// End of a trial step and its error assessment, or `None` if the trial
    /// left the model domain.
    fn trial(&mut self) -> Option<(AdaptiveReport, Knot)> {
        let Knot { time, state, .. } = self.current;
        let step = StepSize::new(Time::from_base(self.step)).ok()?;
        let mut next = [0.0; 2];
        let mut error = [0.0; 2];
        // Start from the accepted knot even after a rejected trial.
        let trial = TrialSystem {
            system: &self.system,
            last: Cell::new(self.current),
        };
        let taken = step_embedded_into(
            &trial,
            DormandPrince,
            Instant::new(Time::from_base(time)).ok()?,
            step,
            &state,
            EmbeddedOutputs::new(&mut next, &mut error),
            &mut self.workspace,
        )
        .ok()?;
        let [radius, velocity] = next;
        if radius <= 0.0 {
            return None;
        }
        let norm = (error[0] / radius).hypot(error[1] / (velocity.abs() + self.velocity_scale));
        let report = self
            .controller
            .assess::<4>(
                step,
                AdaptiveObservation {
                    absolute_error: norm,
                    reference_scale: 0.0,
                },
            )
            .ok()?;
        let end = taken.end().into_time().into_base();
        let knot = trial.knot(end, next).ok()?;
        Some((report, knot))
    }
}

fn convergence_failure(iterations: usize, residual: f64) -> KwaversError {
    PhysicsError::ConvergenceFailure {
        solver: "ShellIntegrator".to_owned(),
        iterations,
        residual,
    }
    .into()
}

/// Bubble-wall motion at a step end.
#[derive(Clone, Copy)]
struct Knot {
    time: f64,
    /// `[R, Ṙ]`.
    state: [f64; 2],
    /// `R̈`.
    acceleration: f64,
}

impl Knot {
    /// `(R, Ṙ)` at `t` on the quintic that matches `R`, `Ṙ` and `R̈` at both
    /// ends of the step from `self` to `end` (local error `O(h⁶)` in `R`).
    fn interpolate(&self, end: &Self, t: f64) -> (f64, f64) {
        let h = end.time - self.time;
        if t >= end.time {
            return (end.state[0], end.state[1]);
        }
        let [r0, v0] = self.state;
        let a0 = self.acceleration;
        // What the Taylor quadratic at `self` leaves over at `end`, each
        // scaled to a radius.
        let dr = end.state[0] - r0 - h * (v0 + 0.5 * h * a0);
        let dv = h * (end.state[1] - v0 - h * a0);
        let da = 0.5 * h * h * (end.acceleration - a0);
        let c3 = 10.0 * dr - 4.0 * dv + da;
        let c4 = -15.0 * dr + 7.0 * dv - 2.0 * da;
        let c5 = 6.0 * dr - 3.0 * dv + da;
        let tau = t - self.time;
        let s = tau / h;
        let s2 = s * s;
        (
            r0 + tau * (v0 + 0.5 * tau * a0) + s2 * s * (c3 + s * (c4 + s * c5)),
            v0 + tau * a0 + s2 * (3.0 * c3 + s * (4.0 * c4 + s * 5.0 * c5)) / h,
        )
    }
}

struct ShellSystem<'a, Model, Drive> {
    model: &'a Model,
    drive: Drive,
    /// State at rest; supplies the gas species to each evaluation.
    rest: BubbleState,
}

impl<Model, Drive> ShellSystem<'_, Model, Drive>
where
    Model: EncapsulatedShellModel,
    Drive: Fn(f64) -> InstantaneousPressure,
{
    #[inline(always)]
    fn acceleration(&self, t: f64, [radius, wall_velocity]: [f64; 2]) -> KwaversResult<f64> {
        let mut bubble = BubbleState {
            radius,
            wall_velocity,
            ..self.rest
        };
        self.model.acceleration(&mut bubble, (self.drive)(t), t)
    }

    fn knot(&self, time: f64, state: [f64; 2]) -> KwaversResult<Knot> {
        Ok(Knot {
            time,
            state,
            acceleration: self.acceleration(time, state)?,
        })
    }
}

/// Dormand–Prince evaluates the accepted endpoint again as the first stage
/// of the next step. Keep one evaluation per trial. Stages can share a time
/// but have different states, so time alone is never a sufficient key.
/// The model and drive must be deterministic throughout integration.
struct TrialSystem<'s, 'a, Model, Drive> {
    system: &'s ShellSystem<'a, Model, Drive>,
    last: Cell<Knot>,
}

impl<Model, Drive> TrialSystem<'_, '_, Model, Drive>
where
    Model: EncapsulatedShellModel,
    Drive: Fn(f64) -> InstantaneousPressure,
{
    #[inline(always)]
    fn knot(&self, time: f64, state: [f64; 2]) -> KwaversResult<Knot> {
        let last = self.last.get();
        if last.time.to_bits() == time.to_bits()
            && last.state[0].to_bits() == state[0].to_bits()
            && last.state[1].to_bits() == state[1].to_bits()
        {
            return Ok(last);
        }
        let knot = self.system.knot(time, state)?;
        self.last.set(knot);
        Ok(knot)
    }
}

impl<Model, Drive> ExplicitSystem<f64> for TrialSystem<'_, '_, Model, Drive>
where
    Model: EncapsulatedShellModel,
    Drive: Fn(f64) -> InstantaneousPressure,
{
    type Error = KwaversError;

    #[inline]
    fn evaluate(
        &self,
        time: Instant<f64>,
        state: &[f64],
        derivative: &mut [f64],
    ) -> Result<(), Self::Error> {
        let (radius, velocity) = (state[0], state[1]);
        derivative[0] = velocity;
        let knot = self.knot(time.into_time().into_base(), [radius, velocity])?;
        derivative[1] = knot.acceleration;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ChurchModel, ShellProperties};
    use super::*;
    use crate::acoustics::bubble_dynamics::bubble_state::BubbleParameters;

    #[test]
    fn trial_reuses_only_identical_evaluations() {
        let calls = Cell::new(0);
        let model = ChurchModel::new(BubbleParameters::default(), ShellProperties::lipid_shell());
        let drive = |_| {
            calls.set(calls.get() + 1);
            InstantaneousPressure::from_pascals(0.0)
        };
        let integrator = ShellIntegrator::new(&model, drive, 1e-6).unwrap();
        let start = integrator.current;
        let trial = TrialSystem {
            system: &integrator.system,
            last: Cell::new(start),
        };
        let [r, v] = start.state;
        let initial = calls.get();
        for (time, state, misses) in [
            (start.time, [r, v], 0),
            (1e-9, [r, v], 1),
            (1e-9, [r, -v], 2),
            (1e-9, [r, 1.0], 3),
            (1e-9, [r * 1.01, 1.0], 4),
            (1e-9, [r * 1.01, 1.0], 4),
        ] {
            trial.knot(time, state).unwrap();
            assert_eq!(calls.get(), initial + misses);
        }
    }

    #[test]
    fn interpolation_reproduces_a_quintic() {
        // Matching value, slope and curvature at both ends fixes a quintic.
        let radius = |t: f64| 2.0 + t * (-1.0 + t * (0.5 + t * (3.0 + t * (-2.0 + t * 0.75))));
        let velocity = |t: f64| -1.0 + t * (1.0 + t * (9.0 + t * (-8.0 + t * 3.75)));
        let knot = |time: f64| Knot {
            time,
            state: [radius(time), velocity(time)],
            acceleration: 1.0 + time * (18.0 + time * (-24.0 + time * 15.0)),
        };
        let (start, end) = (knot(0.25), knot(1.5));
        for t in [0.25, 0.4, 0.9, 1.3, 1.5] {
            let (r, v) = start.interpolate(&end, t);
            assert!((r - radius(t)).abs() < 1e-12, "R({t}) = {r}");
            assert!((v - velocity(t)).abs() < 1e-12, "V({t}) = {v}");
        }
    }

    #[test]
    fn samples_do_not_depend_on_the_output_grid() {
        // Output times are read off the steps, so asking for more of them
        // must not change the trajectory.
        let model = ChurchModel::new(BubbleParameters::default(), ShellProperties::lipid_shell());
        let drive = |t: f64| InstantaneousPressure::from_pascals(1.0e5 * (4.0e6 * t).sin());
        let period = std::f64::consts::TAU / 4.0e6;
        let end = 3.0 * period;
        let mut coarse = ShellIntegrator::new(&model, drive, period).unwrap();
        let mut fine = ShellIntegrator::new(&model, drive, period).unwrap();
        for k in 0..1000 {
            fine.state_at(end * f64::from(k) / 1000.0).unwrap();
        }
        assert_eq!(coarse.state_at(end).unwrap(), fine.state_at(end).unwrap());
    }

    #[test]
    fn only_trials_without_progress_count_towards_the_limit() {
        let model = ChurchModel::new(BubbleParameters::default(), ShellProperties::lipid_shell());
        let drive = |t: f64| InstantaneousPressure::from_pascals(1.0e5 * (4.0e6 * t).sin());
        let period = std::f64::consts::TAU / 4.0e6;
        let with_trials_left = |trials: usize| {
            let mut integrator = ShellIntegrator::new(&model, drive, period).unwrap();
            integrator.stalled_attempts = MAX_STALLED_ATTEMPTS - trials;
            integrator
        };

        // The step starts at 1/1000 period and grows at most fivefold a time,
        // so three trials cover at most 31/1000, short of the 1/20 that
        // restarts the count.
        let mut stalled = with_trials_left(3);
        assert!(stalled.state_at(period).is_err());
        assert!(stalled.current.time < period / 20.0);

        // 100 periods take at least 2000 steps, 20 times what is left here.
        let end = 100.0 * period;
        let mut fresh = ShellIntegrator::new(&model, drive, period).unwrap();
        assert_eq!(
            with_trials_left(100).state_at(end).unwrap(),
            fresh.state_at(end).unwrap()
        );
    }

    #[test]
    fn non_finite_drive_is_a_convergence_failure() {
        let model = ChurchModel::new(BubbleParameters::default(), ShellProperties::lipid_shell());
        let drive =
            |t: f64| InstantaneousPressure::from_pascals(if t < 1.0e-7 { 1.0e4 } else { f64::NAN });
        let mut integrator = ShellIntegrator::new(&model, drive, 1.0e-6).unwrap();
        assert!(integrator.state_at(0.9e-7).is_ok());
        assert!(integrator.state_at(2.0e-7).is_err());
    }
}
