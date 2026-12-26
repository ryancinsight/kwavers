//! Analytic trapezoidal/triangular reference profiler and output slew-rate limiter
//! for cavitation control loops.
//!
//! # Components
//! - [`TrapezoidalProfiler`]: Time-optimal 1-D trajectory generator respecting velocity
//!   and acceleration limits at every sample, handling rest-to-rest, triangular,
//!   moving-start, overshoot-and-return, and mid-flight replanning, and terminating
//!   at exactly `(goal, 0.0, 0.0)`.
//! - [`SlewRateLimiter`]: Symmetric output rate limiter designed to compose with PID
//!   anti-windup via [`SlewRateLimiter::effective_bounds`], ensuring the integrator
//!   never winds past the slewed command.

/// Instantaneous kinematic state produced by [`TrapezoidalProfiler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileState {
    pub position: f64,
    pub velocity: f64,
    pub acceleration: f64,
}

/// Symmetric output slew-rate limiter (in output units per second).
///
/// Composes cleanly with a PID controller's amplitude limits through
/// [`effective_bounds`](Self::effective_bounds): the PID clamps its output to
/// the intersection of `[amp_min, amp_max]` and `[prev - r*dt, prev + r*dt]`
/// and runs back-calculation anti-windup against that effective command.
#[derive(Debug, Clone)]
pub struct SlewRateLimiter {
    max_rate: f64,
    last_output: Option<f64>,
}

impl SlewRateLimiter {
    /// Create a limiter allowing at most `max_rate` units per second of change.
    ///
    /// # Panics
    /// Panics if `max_rate` is negative or non-finite.
    #[must_use]
    pub fn new(max_rate: f64) -> Self {
        assert!(
            max_rate.is_finite() && max_rate >= 0.0,
            "slew rate limit must be finite and non-negative; got {max_rate}"
        );
        Self {
            max_rate,
            last_output: None,
        }
    }

    /// Seed the limiter with an initial adopted output value.
    #[must_use]
    pub fn with_initial(mut self, initial: f64) -> Self {
        self.last_output = Some(initial);
        self
    }

    /// Configured maximum rate of change (units per second).
    #[must_use]
    pub fn max_rate(&self) -> f64 {
        self.max_rate
    }

    /// Most recently committed output, if any.
    #[must_use]
    pub fn last_output(&self) -> Option<f64> {
        self.last_output
    }

    /// Compute the effective output bounds intersecting amplitude limits
    /// `[amp_min, amp_max]` with the per-step slew window around `last_output`.
    ///
    /// On the first call (before any output has been committed), returns
    /// `(amp_min, amp_max)`. If `last_output` lies outside `[amp_min, amp_max]`
    /// (for example after runtime limit tightening), returns the closest
    /// feasible point `(clamped, clamped)`.
    #[must_use]
    pub fn effective_bounds(&self, amp_min: f64, amp_max: f64, dt: f64) -> (f64, f64) {
        let Some(prev) = self.last_output else {
            return (amp_min, amp_max);
        };
        let max_delta = self.max_rate * dt.max(0.0);
        let lo = amp_min.max(prev - max_delta);
        let hi = amp_max.min(prev + max_delta);
        if lo > hi {
            let clamped = prev.clamp(amp_min, amp_max);
            (clamped, clamped)
        } else {
            (lo, hi)
        }
    }

    /// Record the output actually adopted by the actuator/controller.
    pub fn commit(&mut self, adopted_output: f64) {
        self.last_output = Some(adopted_output);
    }

    /// Apply the slew-rate limit standalone over step `dt` and commit the result.
    pub fn apply(&mut self, command: f64, dt: f64) -> f64 {
        let (lo, hi) = self.effective_bounds(f64::NEG_INFINITY, f64::INFINITY, dt);
        let limited = command.clamp(lo, hi);
        self.last_output = Some(limited);
        limited
    }

    /// Clear the stored previous output.
    pub fn reset(&mut self) {
        self.last_output = None;
    }

    /// Reset the stored previous output to `value`.
    pub fn reset_to(&mut self, value: f64) {
        self.last_output = Some(value);
    }
}

/// Analytic 1-D trapezoidal/triangular reference profiler.
///
/// Plans a time-optimal trajectory from `(x0, v0)` to `(goal, 0)` subject to
/// `|velocity| <= v_max` and `|acceleration| <= a_max`.
#[derive(Debug, Clone)]
pub struct TrapezoidalProfiler {
    v_max: f64,
    a_max: f64,
    x0: f64,
    v0: f64,
    goal: f64,
    // Phase durations
    t_accel: f64,
    t_cruise: f64,
    t_decel: f64,
    // Phase accelerations (signed in world coordinates)
    a_accel: f64,
    a_decel: f64,
    // Precomputed boundary states
    x1: f64,
    v1: f64,
    x2: f64,
    v2: f64,
    // Internal playback clock for advance() / replan()
    elapsed: f64,
}

impl TrapezoidalProfiler {
    /// Construct a new profiler starting at rest `(start, 0.0)` and targeting `goal`.
    ///
    /// # Panics
    /// Panics if `v_max` or `a_max` is non-positive or non-finite.
    #[must_use]
    pub fn new(start: f64, goal: f64, v_max: f64, a_max: f64) -> Self {
        Self::with_initial_velocity(start, 0.0, goal, v_max, a_max)
    }

    /// Construct a new profiler from an arbitrary initial state `(x0, v0)` to `(goal, 0.0)`.
    ///
    /// # Panics
    /// Panics if `v_max` or `a_max` is non-positive or non-finite.
    #[must_use]
    pub fn with_initial_velocity(x0: f64, v0: f64, goal: f64, v_max: f64, a_max: f64) -> Self {
        assert!(
            v_max.is_finite() && v_max > 0.0,
            "v_max must be finite and positive; got {v_max}"
        );
        assert!(
            a_max.is_finite() && a_max > 0.0,
            "a_max must be finite and positive; got {a_max}"
        );
        let mut profiler = Self {
            v_max,
            a_max,
            x0,
            v0,
            goal,
            t_accel: 0.0,
            t_cruise: 0.0,
            t_decel: 0.0,
            a_accel: 0.0,
            a_decel: 0.0,
            x1: x0,
            v1: v0,
            x2: x0,
            v2: v0,
            elapsed: 0.0,
        };
        profiler.plan_from(x0, v0, goal);
        profiler
    }

    /// Replan mid-flight from the current sampled `(position, velocity)` to `new_goal`.
    pub fn replan(&mut self, new_goal: f64) {
        let current = self.sample(self.elapsed);
        self.plan_from(current.position, current.velocity, new_goal);
        self.elapsed = 0.0;
    }

    /// Compute the analytic 3-phase profile from `(x0, v0)` to `(goal, 0.0)`.
    fn plan_from(&mut self, x0: f64, v0: f64, goal: f64) {
        self.x0 = x0;
        self.v0 = v0;
        self.goal = goal;

        if (goal - x0).abs() == 0.0 && v0.abs() == 0.0 {
            self.t_accel = 0.0;
            self.t_cruise = 0.0;
            self.t_decel = 0.0;
            self.a_accel = 0.0;
            self.a_decel = 0.0;
            self.x1 = goal;
            self.v1 = 0.0;
            self.x2 = goal;
            self.v2 = 0.0;
            return;
        }

        // Stopping position if we immediately brake at magnitude a_max.
        let x_stop = x0 + v0 * v0.abs() / (2.0 * self.a_max);
        let delta_stop = goal - x_stop;

        // Exact braking-curve special case: decelerate directly to (goal, 0).
        if delta_stop == 0.0 {
            let dir = if v0 > 0.0 { 1.0 } else { -1.0 };
            self.t_accel = 0.0;
            self.t_cruise = 0.0;
            self.t_decel = v0.abs() / self.a_max;
            self.a_accel = 0.0;
            self.a_decel = -dir * self.a_max;
            self.x1 = x0;
            self.v1 = v0;
            self.x2 = x0;
            self.v2 = v0;
            return;
        }

        // Choose cruise direction d in {+1, -1} so normalized problem always
        // cruises in the +1 direction.
        let d = if delta_stop > 0.0 { 1.0 } else { -1.0 };
        let v0_n = d * v0;
        let dist_n = d * (goal - x0);

        let (t1, t2, t3, a1_n, v_peak);
        if v0_n > self.v_max {
            // Moving faster than v_max in the cruise direction: brake down to v_max,
            // cruise at v_max, then brake to 0. Because delta_stop_n > 0, the cruise
            // distance dist_n - v0_n^2 / (2 a_max) is guaranteed strictly positive.
            v_peak = self.v_max;
            a1_n = -self.a_max;
            t1 = (v0_n - self.v_max) / self.a_max;
            t3 = self.v_max / self.a_max;
            let cruise_dist = dist_n - (v0_n * v0_n) / (2.0 * self.a_max);
            t2 = (cruise_dist / self.v_max).max(0.0);
        } else {
            // Distance consumed accelerating from v0_n to v_max and braking to 0.
            let ramp_dist_full = (2.0 * self.v_max * self.v_max - v0_n * v0_n) / (2.0 * self.a_max);
            a1_n = self.a_max;
            if dist_n >= ramp_dist_full {
                // Full trapezoidal profile reaching v_max.
                v_peak = self.v_max;
                t1 = (self.v_max - v0_n) / self.a_max;
                t3 = self.v_max / self.a_max;
                t2 = (dist_n - ramp_dist_full) / self.v_max;
            } else {
                // Triangular profile (cannot reach v_max).
                let v_sq = (self.a_max * dist_n + 0.5 * v0_n * v0_n).max(0.0);
                v_peak = v_sq.sqrt();
                t1 = ((v_peak - v0_n) / self.a_max).max(0.0);
                t2 = 0.0;
                t3 = v_peak / self.a_max;
            }
        }

        self.t_accel = t1;
        self.t_cruise = t2;
        self.t_decel = t3;
        self.a_accel = d * a1_n;
        self.a_decel = -d * self.a_max;
        self.v1 = d * v_peak;
        self.x1 = x0 + v0 * t1 + 0.5 * self.a_accel * t1 * t1;
        self.v2 = self.v1;
        self.x2 = self.x1 + self.v1 * t2;
    }

    /// Sample the profile analytically at time `t` since the last plan/replan.
    ///
    /// For `t >= total_time()`, returns exact `ProfileState { position: goal, velocity: 0.0, acceleration: 0.0 }`.
    #[must_use]
    pub fn sample(&self, t: f64) -> ProfileState {
        let total = self.total_time();
        if total == 0.0 || t >= total {
            return ProfileState {
                position: self.goal,
                velocity: 0.0,
                acceleration: 0.0,
            };
        }
        if t <= 0.0 {
            let accel = if self.t_accel > 0.0 {
                self.a_accel
            } else if self.t_cruise > 0.0 {
                0.0
            } else {
                self.a_decel
            };
            return ProfileState {
                position: self.x0,
                velocity: self.v0,
                acceleration: accel,
            };
        }

        if t < self.t_accel {
            ProfileState {
                position: self.x0 + self.v0 * t + 0.5 * self.a_accel * t * t,
                velocity: self.v0 + self.a_accel * t,
                acceleration: self.a_accel,
            }
        } else if t < self.t_accel + self.t_cruise {
            let dt = t - self.t_accel;
            ProfileState {
                position: self.x1 + self.v1 * dt,
                velocity: self.v1,
                acceleration: 0.0,
            }
        } else {
            let dt = t - (self.t_accel + self.t_cruise);
            ProfileState {
                position: self.x2 + self.v2 * dt + 0.5 * self.a_decel * dt * dt,
                velocity: self.v2 + self.a_decel * dt,
                acceleration: self.a_decel,
            }
        }
    }

    /// Advance the internal clock by `dt` and return the sampled state.
    pub fn advance(&mut self, dt: f64) -> ProfileState {
        self.elapsed += dt.max(0.0);
        self.sample(self.elapsed)
    }

    /// Phase durations `(t_accel, t_cruise, t_decel)`.
    #[must_use]
    pub fn phase_times(&self) -> (f64, f64, f64) {
        (self.t_accel, self.t_cruise, self.t_decel)
    }

    /// Total duration of the current profile.
    #[must_use]
    pub fn total_time(&self) -> f64 {
        self.t_accel + self.t_cruise + self.t_decel
    }

    /// Target goal position.
    #[must_use]
    pub fn goal(&self) -> f64 {
        self.goal
    }

    /// Elapsed playback time since the last plan/replan.
    #[must_use]
    pub fn elapsed(&self) -> f64 {
        self.elapsed
    }

    /// Whether playback has reached or passed the terminal state.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.elapsed >= self.total_time()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_limits_respected(
        profiler: &TrapezoidalProfiler,
        v_max: f64,
        a_max: f64,
        steps: usize,
    ) {
        let total = profiler.total_time();
        for k in 0..=steps {
            let t = total * (k as f64) / (steps as f64);
            let s = profiler.sample(t);
            assert!(
                s.velocity.abs() <= v_max + 1e-12,
                "velocity limit violated at t={t}: |{}| > {v_max}",
                s.velocity
            );
            assert!(
                s.acceleration.abs() <= a_max + 1e-12,
                "acceleration limit violated at t={t}: |{}| > {a_max}",
                s.acceleration
            );
        }
    }

    #[test]
    fn rest_to_rest_trapezoidal_analytic_times_and_terminal_exactness() {
        // d = 10, v_max = 2, a_max = 1 -> t1 = 2, ramp dist = 4, cruise dist = 6 -> t2 = 3, t3 = 2.
        let p = TrapezoidalProfiler::new(0.0, 10.0, 2.0, 1.0);
        let (t1, t2, t3) = p.phase_times();
        assert!((t1 - 2.0).abs() < 1e-12, "t1={t1}");
        assert!((t2 - 3.0).abs() < 1e-12, "t2={t2}");
        assert!((t3 - 2.0).abs() < 1e-12, "t3={t3}");
        assert!((p.total_time() - 7.0).abs() < 1e-12);

        assert_limits_respected(&p, 2.0, 1.0, 140);

        let end = p.sample(p.total_time());
        assert_eq!(
            end,
            ProfileState {
                position: 10.0,
                velocity: 0.0,
                acceleration: 0.0
            }
        );
        let beyond = p.sample(p.total_time() + 5.0);
        assert_eq!(beyond, end);
    }

    #[test]
    fn triangular_profile_analytic_times() {
        // d = 1, v_max = 10, a_max = 2 -> v_peak = sqrt(2), t1 = t3 = sqrt(2)/2, t2 = 0.
        let p = TrapezoidalProfiler::new(0.0, 1.0, 10.0, 2.0);
        let (t1, t2, t3) = p.phase_times();
        let expected_t = 2.0_f64.sqrt() / 2.0;
        assert!((t1 - expected_t).abs() < 1e-12, "t1={t1}");
        assert!(t2.abs() < 1e-12, "t2={t2}");
        assert!((t3 - expected_t).abs() < 1e-12, "t3={t3}");

        let mid = p.sample(expected_t);
        assert!(
            (mid.position - 0.5).abs() < 1e-12,
            "mid.pos={}",
            mid.position
        );
        assert!(
            (mid.velocity - 2.0_f64.sqrt()).abs() < 1e-12,
            "mid.vel={}",
            mid.velocity
        );
        assert_limits_respected(&p, 10.0, 2.0, 100);
        assert_eq!(
            p.sample(p.total_time()),
            ProfileState {
                position: 1.0,
                velocity: 0.0,
                acceleration: 0.0
            }
        );
    }

    #[test]
    fn overshoot_and_return_analytic_times() {
        // x0 = 0, v0 = 10, goal = 1, v_max = 5, a_max = 2.
        // Brakes from v=10 to 0 in t=5s at x=25, then returns from x=25 to x=1 (dist=24):
        // ramp up to -5 in 2.5s (dist 6.25), cruise 11.5/5 = 2.3s, brake in 2.5s (dist 6.25).
        // Total t1 = 5.0 + 2.5 = 7.5, t2 = 2.3, t3 = 2.5.
        let p = TrapezoidalProfiler::with_initial_velocity(0.0, 10.0, 1.0, 5.0, 2.0);
        let (t1, t2, t3) = p.phase_times();
        assert!((t1 - 7.5).abs() < 1e-12, "t1={t1}");
        assert!((t2 - 2.3).abs() < 1e-12, "t2={t2}");
        assert!((t3 - 2.5).abs() < 1e-12, "t3={t3}");

        // Apex at t = 5.0s must be x = 25, v = 0.
        let apex = p.sample(5.0);
        assert!(
            (apex.position - 25.0).abs() < 1e-12,
            "apex.pos={}",
            apex.position
        );
        assert!(apex.velocity.abs() < 1e-12, "apex.vel={}", apex.velocity);

        let end = p.sample(p.total_time());
        assert_eq!(
            end,
            ProfileState {
                position: 1.0,
                velocity: 0.0,
                acceleration: 0.0
            }
        );
    }

    #[test]
    fn mid_flight_replan_preserves_state_and_reaches_new_goal() {
        let mut p = TrapezoidalProfiler::new(0.0, 10.0, 2.0, 1.0);
        let before = p.advance(2.5); // cruising at v=2.0, x=3.0
        assert!((before.position - 3.0).abs() < 1e-12);
        assert!((before.velocity - 2.0).abs() < 1e-12);

        // Replan backward to goal = 1.0: triggers overshoot-and-return from (3.0, 2.0).
        // Brakes to 0 at x = 5.0 (t=2s), then returns 4.0m with v_peak=2.0 (t=2+0+2=4s).
        p.replan(1.0);
        let start_new = p.sample(0.0);
        assert!((start_new.position - before.position).abs() < 1e-12);
        assert!((start_new.velocity - before.velocity).abs() < 1e-12);

        let (t1, t2, t3) = p.phase_times();
        assert!((t1 - 4.0).abs() < 1e-12, "t1={t1}");
        assert!(t2.abs() < 1e-12, "t2={t2}");
        assert!((t3 - 2.0).abs() < 1e-12, "t3={t3}");
        assert_limits_respected(&p, 2.0, 1.0, 120);

        let end = p.sample(p.total_time());
        assert_eq!(
            end,
            ProfileState {
                position: 1.0,
                velocity: 0.0,
                acceleration: 0.0
            }
        );
    }

    #[test]
    fn slew_rate_limiter_bounds_step_change() {
        let mut limiter = SlewRateLimiter::new(2.0).with_initial(0.0);
        let y1 = limiter.apply(10.0, 0.5); // max_delta = 1.0
        assert!((y1 - 1.0).abs() < 1e-12);
        let y2 = limiter.apply(-5.0, 0.5);
        assert!((y2 - 0.0).abs() < 1e-12);
    }

    #[test]
    fn slew_rate_limiter_effective_bounds_when_last_output_outside_limits() {
        let limiter = SlewRateLimiter::new(2.0).with_initial(5.0);
        let (lo, hi) = limiter.effective_bounds(0.0, 1.0, 0.05);
        assert_eq!((lo, hi), (1.0, 1.0));

        let low_limiter = SlewRateLimiter::new(2.0).with_initial(-5.0);
        let (lo2, hi2) = low_limiter.effective_bounds(0.0, 1.0, 0.05);
        assert_eq!((lo2, hi2), (0.0, 0.0));
    }

    #[test]
    fn initial_velocity_exceeding_v_max_brakes_then_cruises_and_stops() {
        // x0 = 0, v0 = 6, goal = 30, v_max = 2, a_max = 1.
        // Brake 6->2: t1 = 4, d1 = (36-4)/2 = 16.
        // Brake 2->0: t3 = 2, d3 = 4/2 = 2.
        // Cruise: d2 = 30 - 18 = 12 -> t2 = 6.
        let p = TrapezoidalProfiler::with_initial_velocity(0.0, 6.0, 30.0, 2.0, 1.0);
        let (t1, t2, t3) = p.phase_times();
        assert!((t1 - 4.0).abs() < 1e-12, "t1={t1}");
        assert!((t2 - 6.0).abs() < 1e-12, "t2={t2}");
        assert!((t3 - 2.0).abs() < 1e-12, "t3={t3}");

        // Sample during cruise must sit at v_max = 2.0.
        let cruise = p.sample(7.0);
        assert!((cruise.velocity - 2.0).abs() < 1e-12);
        assert!(cruise.acceleration.abs() < 1e-12);
        assert_eq!(
            p.sample(p.total_time()),
            ProfileState {
                position: 30.0,
                velocity: 0.0,
                acceleration: 0.0
            }
        );
    }

    #[test]
    fn zero_distance_at_rest_and_exact_braking_curve() {
        let idle = TrapezoidalProfiler::new(3.5, 3.5, 2.0, 1.0);
        assert_eq!(idle.total_time(), 0.0);
        assert!(idle.is_finished());
        assert_eq!(
            idle.sample(0.0),
            ProfileState {
                position: 3.5,
                velocity: 0.0,
                acceleration: 0.0
            }
        );

        // Exact braking curve: x0 = 0, v0 = 4, a_max = 2 -> x_stop = 4.0 == goal.
        let brake = TrapezoidalProfiler::with_initial_velocity(0.0, 4.0, 4.0, 10.0, 2.0);
        let (t1, t2, t3) = brake.phase_times();
        assert_eq!((t1, t2), (0.0, 0.0));
        assert!((t3 - 2.0).abs() < 1e-12, "t3={t3}");
        assert_eq!(
            brake.sample(brake.total_time()),
            ProfileState {
                position: 4.0,
                velocity: 0.0,
                acceleration: 0.0
            }
        );
    }

    #[test]
    fn negative_direction_rest_to_rest_move() {
        let p = TrapezoidalProfiler::new(10.0, 0.0, 2.0, 1.0);
        let (t1, t2, t3) = p.phase_times();
        assert!((t1 - 2.0).abs() < 1e-12);
        assert!((t2 - 3.0).abs() < 1e-12);
        assert!((t3 - 2.0).abs() < 1e-12);
        assert_limits_respected(&p, 2.0, 1.0, 140);
        assert!((p.sample(3.5).velocity + 2.0).abs() < 1e-12);
        assert_eq!(
            p.sample(p.total_time()),
            ProfileState {
                position: 0.0,
                velocity: 0.0,
                acceleration: 0.0
            }
        );
    }
}
