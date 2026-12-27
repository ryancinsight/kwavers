use super::core::{
    PIDConfig, PIDGains, DEFAULT_DERIVATIVE_FILTER, DEFAULT_OUTPUT_MAX, DEFAULT_OUTPUT_MIN,
};
use super::profiler::SlewRateLimiter;

/// PID controller using Tustin's (bilinear) method for discrete-time implementation.
///
/// * **Integral**: true trapezoidal rule
///   `I[k] = I[k-1] + 0.5 * ki * dt * (e[k] + e[k-1])`.
/// * **Derivative** (on measurement, avoiding derivative kick): bilinear-transformed
///   first-order filtered derivative with time constant `tau_f = derivative_filter_tau`:
///   `D[k] = ((2*tau_f - dt)/(2*tau_f + dt)) * D[k-1] + (2*kd/(2*tau_f + dt)) * (y[k] - y[k-1])`.
///   When `derivative_filter_tau <= 0.0`, falls back to the backward difference
///   `kd * (y[k] - y[k-1]) / dt` to avoid the marginally stable pole at `z = -1`.
/// * **Output limits & anti-windup**: output is clamped to the intersection of
///   `output_limits` and any configured [`SlewRateLimiter`] window; back-calculation
///   anti-windup adjusts the integral against that effective (slewed) command so the
///   integrator never winds past the adopted output.
#[derive(Debug)]
pub struct TustinPIDController {
    gains: PIDGains,
    sample_time: f64,
    derivative_filter_tau: f64,
    // State variables for discrete implementation
    proportional_state: f64,
    integral_state: f64,
    derivative_state: f64,
    previous_error: f64,
    previous_input: f64,
    output_limits: (f64, f64),
    slew_limiter: Option<SlewRateLimiter>,
}

impl TustinPIDController {
    /// Construct a controller with default output limits `(DEFAULT_OUTPUT_MIN, DEFAULT_OUTPUT_MAX)`.
    #[must_use]
    pub fn new(gains: PIDGains, sample_time: f64) -> Self {
        Self {
            gains,
            sample_time,
            derivative_filter_tau: DEFAULT_DERIVATIVE_FILTER,
            proportional_state: 0.0,
            integral_state: 0.0,
            derivative_state: 0.0,
            previous_error: 0.0,
            previous_input: 0.0,
            output_limits: (DEFAULT_OUTPUT_MIN, DEFAULT_OUTPUT_MAX),
            slew_limiter: None,
        }
    }

    /// Construct a controller from a [`PIDConfig`], adopting its gains, sample time,
    /// output limits, and derivative filter time constant.
    ///
    /// Note: `config.integral_limit` and `config.setpoint_weighting` are not used because
    /// `TustinPIDController` uses exact back-calculation anti-windup against the effective
    /// output limits and standard 1-DOF error (`setpoint - measurement`).
    ///
    /// # Panics
    /// Panics if `config.output_min > config.output_max` or either bound is `NaN`.
    #[must_use]
    pub fn from_config(config: &PIDConfig) -> Self {
        assert!(
            config.output_min <= config.output_max,
            "output_min ({}) must be <= output_max ({})",
            config.output_min,
            config.output_max
        );
        Self {
            gains: config.gains,
            sample_time: config.sample_time,
            derivative_filter_tau: config.derivative_filter,
            proportional_state: 0.0,
            integral_state: 0.0,
            derivative_state: 0.0,
            previous_error: 0.0,
            previous_input: 0.0,
            output_limits: (config.output_min, config.output_max),
            slew_limiter: None,
        }
    }

    /// Configure amplitude output limits `(min, max)`.
    ///
    /// # Panics
    /// Panics if `min > max` or either bound is `NaN`.
    #[must_use]
    pub fn with_output_limits(mut self, min: f64, max: f64) -> Self {
        self.set_output_limits(min, max);
        self
    }

    /// Update amplitude output limits `(min, max)` at runtime.
    ///
    /// # Panics
    /// Panics if `min > max` or either bound is `NaN`.
    pub fn set_output_limits(&mut self, min: f64, max: f64) {
        assert!(
            min <= max,
            "output_min ({min}) must be <= output_max ({max})"
        );
        self.output_limits = (min, max);
    }

    /// Current amplitude output limits `(min, max)`.
    #[must_use]
    pub fn output_limits(&self) -> (f64, f64) {
        self.output_limits
    }

    /// Set the bilinear derivative filter time constant `tau_f` (seconds).
    /// Values `<= 0.0` disable filtering and fall back to backward difference.
    #[must_use]
    pub fn with_derivative_filter_tau(mut self, tau_f: f64) -> Self {
        self.derivative_filter_tau = tau_f;
        self
    }

    /// Attach a symmetric output slew-rate limiter (units per second).
    /// Anti-windup operates against the effective slewed output bounds.
    #[must_use]
    pub fn with_slew_rate(mut self, max_rate: f64) -> Self {
        self.slew_limiter = Some(SlewRateLimiter::new(max_rate));
        self
    }

    /// Attach a pre-configured [`SlewRateLimiter`], or clear it with `None`.
    #[must_use]
    pub fn with_slew_limiter(mut self, limiter: Option<SlewRateLimiter>) -> Self {
        self.slew_limiter = limiter;
        self
    }

    /// Current integral state (useful for diagnostics and anti-windup verification).
    #[must_use]
    pub fn integral_state(&self) -> f64 {
        self.integral_state
    }

    /// Update using discrete-time Tustin (bilinear) equations.
    ///
    /// Non-finite inputs return `f64::NAN` without mutating internal controller or
    /// slew-limiter state, preventing permanent `NaN` poisoning.
    pub fn update(&mut self, setpoint: f64, measurement: f64) -> f64 {
        let error = setpoint - measurement;
        if !error.is_finite() || !measurement.is_finite() {
            return f64::NAN;
        }

        // Discrete proportional
        self.proportional_state = self.gains.kp * error;

        // Discrete integral (true trapezoidal / Tustin rule)
        self.integral_state +=
            0.5 * self.gains.ki * self.sample_time * (error + self.previous_error);

        // Discrete derivative on measurement (bilinear filtered form when tau_f > 0)
        let dy = measurement - self.previous_input;
        let tau = self.derivative_filter_tau;
        self.derivative_state = if tau > 0.0 {
            let denom = 2.0 * tau + self.sample_time;
            let alpha = (2.0 * tau - self.sample_time) / denom;
            let beta = 2.0 * self.gains.kd / denom;
            alpha * self.derivative_state + beta * dy
        } else {
            self.gains.kd * dy / self.sample_time
        };

        // Total unclamped output
        let output = self.proportional_state + self.integral_state - self.derivative_state;

        // Intersect amplitude limits with optional slew-rate window so back-calculation
        // anti-windup prevents the integrator from winding past the slewed command.
        let (amp_min, amp_max) = self.output_limits;
        let (eff_min, eff_max) = match self.slew_limiter.as_ref() {
            Some(limiter) => limiter.effective_bounds(amp_min, amp_max, self.sample_time),
            None => (amp_min, amp_max),
        };
        let limited_output = output.clamp(eff_min, eff_max);

        if self.gains.ki != 0.0
            && output.is_finite()
            && limited_output.is_finite()
            && output != limited_output
        {
            // Exact back-calculation anti-windup against the adopted output.
            // Guarded by `ki != 0.0` so P-only / PD-only controllers never acquire
            // a phantom integral bias when saturated or slew-limited.
            self.integral_state = limited_output - self.proportional_state + self.derivative_state;
        }

        if let Some(limiter) = self.slew_limiter.as_mut() {
            limiter.commit(limited_output);
        }

        self.previous_error = error;
        self.previous_input = measurement;

        limited_output
    }

    pub fn reset(&mut self) {
        self.proportional_state = 0.0;
        self.integral_state = 0.0;
        self.derivative_state = 0.0;
        self.previous_error = 0.0;
        self.previous_input = 0.0;
        if let Some(limiter) = self.slew_limiter.as_mut() {
            limiter.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::core::{PIDConfig, PIDGains};
    use super::*;

    /// P-only Tustin controller (ki=kd=0): update(setpoint=1, meas=0) returns kp*error=1.0.
    #[test]
    fn tustin_p_only_output_equals_kp_times_error() {
        let gains = PIDGains {
            kp: 1.0,
            ki: 0.0,
            kd: 0.0,
        };
        let mut ctrl = TustinPIDController::new(gains, 0.001);
        let out = ctrl.update(1.0, 0.0);
        assert!(
            (out - 1.0).abs() < 1e-14,
            "P-only output must equal kp*error=1.0; got {out}"
        );
    }

    /// With ki > 0, trapezoidal integral on a step from rest (previous_error = 0)
    /// accumulates 0.5 * ki * dt * (e[k] + e[k-1]).
    #[test]
    fn tustin_i_only_accumulates_trapezoidal_first_step() {
        let gains = PIDGains {
            kp: 0.0,
            ki: 0.5,
            kd: 0.0,
        };
        let dt = 0.001;
        let mut ctrl = TustinPIDController::new(gains, dt);
        let out = ctrl.update(1.0, 0.0); // e[0]=0, e[1]=1.0
        let expected = 0.5 * 0.5 * dt * (1.0 + 0.0); // 0.00025
        assert!(
            (out - expected).abs() < 1e-14,
            "I-only trapezoidal output after one step must be {expected}; got {out}"
        );
    }

    /// Issue #2270 acceptance: ramp error e_k = 0.01*k, Ki = 1, dt = 0.1, 10 steps
    /// produces exact trapezoidal integral 0.050000 (not rectangle sum 0.055000).
    #[test]
    fn tustin_ramp_error_matches_trapezoidal_rule() {
        let gains = PIDGains {
            kp: 0.0,
            ki: 1.0,
            kd: 0.0,
        };
        let dt = 0.1;
        let mut ctrl = TustinPIDController::new(gains, dt);
        let mut out = 0.0;
        for k in 1..=10 {
            out = ctrl.update(0.01 * f64::from(k), 0.0);
        }
        assert!(
            (out - 0.05).abs() < 1e-14,
            "ramp trapezoidal integral must be 0.050000; got {out:.15}"
        );
    }

    /// Issue #2270 acceptance: quadratic error probe e_k = (k*dt)^2 matches the
    /// exact discrete trapezoidal sum to floating-point rounding.
    #[test]
    fn tustin_quadratic_error_matches_trapezoidal_rule() {
        let gains = PIDGains {
            kp: 0.0,
            ki: 1.0,
            kd: 0.0,
        };
        let dt = 0.05;
        let mut ctrl = TustinPIDController::new(gains, dt).with_output_limits(-100.0, 100.0);
        let mut prev_e = 0.0;
        let mut expected = 0.0;
        for k in 1..=20 {
            let t = f64::from(k) * dt;
            let e = t * t;
            expected += 0.5 * gains.ki * dt * (e + prev_e);
            prev_e = e;
            let out = ctrl.update(e, 0.0);
            assert!(
                (out - expected).abs() < 1e-14,
                "step {k}: quadratic trapezoidal mismatch: got {out}, expected {expected}"
            );
        }
    }

    /// Issue #2270: bilinear-transformed filtered derivative converges to kd * slope
    /// on a ramp measurement and matches the closed-form recurrence.
    #[test]
    fn tustin_filtered_derivative_matches_bilinear_recurrence() {
        let gains = PIDGains {
            kp: 0.0,
            ki: 0.0,
            kd: 2.0,
        };
        let dt = 0.01;
        let tau = 0.05;
        let slope = 3.0;
        let mut ctrl = TustinPIDController::new(gains, dt)
            .with_derivative_filter_tau(tau)
            .with_output_limits(-100.0, 100.0);

        let alpha = (2.0 * tau - dt) / (2.0 * tau + dt);
        let beta = 2.0 * gains.kd / (2.0 * tau + dt);
        let mut d_expected = 0.0;
        let mut y_prev = 0.0;
        for k in 1..=50 {
            let y = slope * f64::from(k) * dt;
            d_expected = alpha * d_expected + beta * (y - y_prev);
            y_prev = y;
            let out = ctrl.update(0.0, y); // output = -D
            assert!(
                (out + d_expected).abs() < 1e-13,
                "step {k}: got {out}, expected {}",
                -d_expected
            );
        }
        // After 50*0.01 = 0.5s = 10*tau, steady state must be near -kd * slope = -6.0.
        let final_d = -ctrl.update(0.0, slope * 51.0 * dt);
        assert!(
            (final_d - gains.kd * slope).abs() < 1e-3,
            "filtered derivative must approach kd*slope=6.0; got {final_d}"
        );
    }

    /// Issue #2271 acceptance: configurable output limits (-5, 5) reproduce unclamped
    /// P-only response, while default construction preserves (0, 1) clamping.
    #[test]
    fn tustin_configurable_output_limits() {
        let gains = PIDGains {
            kp: 2.0,
            ki: 0.0,
            kd: 0.0,
        };
        let mut default_ctrl = TustinPIDController::new(gains, 0.01);
        assert_eq!(default_ctrl.output_limits(), (0.0, 1.0));
        assert!(
            (default_ctrl.update(1.0, 0.0) - 1.0).abs() < 1e-14,
            "default (0,1) limits must clamp kp*error=2.0 to 1.0"
        );

        let mut wide_ctrl = TustinPIDController::new(gains, 0.01).with_output_limits(-5.0, 5.0);
        assert_eq!(wide_ctrl.output_limits(), (-5.0, 5.0));
        assert!(
            (wide_ctrl.update(1.0, 0.0) - 2.0).abs() < 1e-14,
            "(-5,5) limits must pass kp*error=2.0 unclamped"
        );
        assert!(
            (wide_ctrl.update(-1.5, 0.0) + 3.0).abs() < 1e-14,
            "bipolar (-5,5) limits must pass negative output -3.0 unclamped"
        );

        let cfg = PIDConfig {
            gains,
            sample_time: 0.01,
            output_min: -5.0,
            output_max: 5.0,
            ..PIDConfig::default()
        };
        let mut from_cfg = TustinPIDController::from_config(&cfg);
        assert_eq!(from_cfg.output_limits(), (-5.0, 5.0));
        assert!((from_cfg.update(1.0, 0.0) - 2.0).abs() < 1e-14);
    }

    /// Issue #2277 acceptance: with slew-rate limiter composed via effective bounds,
    /// anti-windup prevents the integrator from winding past the slewed command, so
    /// recovery after sustained saturation is independent of saturation hold duration.
    #[test]
    fn tustin_slew_plus_saturation_recovery_independent_of_hold_duration() {
        let gains = PIDGains {
            kp: 1.0,
            ki: 5.0,
            kd: 0.0,
        };
        let dt = 0.05;
        let max_rate = 2.0; // max step = 0.1 per sample

        let run_recovery = |hold_steps: usize| -> Vec<f64> {
            let mut ctrl = TustinPIDController::new(gains, dt)
                .with_output_limits(-1.0, 1.0)
                .with_slew_rate(max_rate);
            // Saturate high for `hold_steps` steps.
            for _ in 0..hold_steps {
                let u = ctrl.update(10.0, 0.0);
                assert!(u <= 1.0 + 1e-14);
            }
            // Reverse setpoint and record recovery trajectory.
            (0..25).map(|_| ctrl.update(0.0, 0.0)).collect()
        };

        let short_hold = run_recovery(30);
        let long_hold = run_recovery(300);

        for (i, (a, b)) in short_hold.iter().zip(long_hold.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-12,
                "recovery step {i} differs with hold duration: short={a}, long={b}"
            );
        }
        // Output must drop from 1.0 at exactly the slew rate (0.1 per step) on the first recovery steps.
        assert!(
            (short_hold[0] - 0.9).abs() < 1e-12,
            "first recovery step={}",
            short_hold[0]
        );
    }

    /// reset zeros all state variables including previous_error and slew limiter history.
    #[test]
    fn tustin_reset_clears_all_states() {
        let gains = PIDGains {
            kp: 1.0,
            ki: 1.0,
            kd: 0.0,
        };
        let dt = 0.001;
        let mut ctrl = TustinPIDController::new(gains, dt);
        ctrl.update(1.0, 0.0);
        ctrl.reset();
        let post_reset = ctrl.update(0.5, 0.0);

        let mut fresh = TustinPIDController::new(gains, dt);
        let fresh_out = fresh.update(0.5, 0.0);

        assert!(
            (post_reset - fresh_out).abs() < 1e-14,
            "post-reset response must equal fresh-controller response; \
             post_reset={post_reset}, fresh={fresh_out}"
        );
        // Fresh trapezoidal response: kp*0.5 + 0.5*ki*dt*(0.5 + 0.0) = 0.50025.
        let expected = gains.kp * 0.5 + 0.5 * gains.ki * dt * 0.5;
        assert!(
            (post_reset - expected).abs() < 1e-14,
            "post-reset response must equal {expected}; got {post_reset}"
        );
    }

    /// Regression: P-only controller (ki=0) must NOT acquire a phantom integral bias
    /// when saturated by output limits or slew-rate limits.
    #[test]
    fn tustin_p_only_saturation_and_slew_do_not_corrupt_integral() {
        let gains = PIDGains {
            kp: 2.0,
            ki: 0.0,
            kd: 0.0,
        };
        let mut ctrl = TustinPIDController::new(gains, 0.01); // default limits (0, 1)
        assert!((ctrl.update(1.0, 0.0) - 1.0).abs() < 1e-14);
        assert_eq!(ctrl.integral_state(), 0.0);
        // Dropping setpoint so kp*error = 1.0 must return 1.0, not 0.0.
        assert!(
            (ctrl.update(0.5, 0.0) - 1.0).abs() < 1e-14,
            "P-only output after saturation must still equal kp*error=1.0"
        );
        assert_eq!(ctrl.integral_state(), 0.0);

        // P-only with slew limiter: must ramp up at max_rate * dt per step, not stall.
        let mut slewed = TustinPIDController::new(
            PIDGains {
                kp: 1.0,
                ki: 0.0,
                kd: 0.0,
            },
            0.05,
        )
        .with_output_limits(-1.0, 1.0)
        .with_slew_limiter(Some(SlewRateLimiter::new(2.0).with_initial(0.0)));
        for step in 1..=5 {
            let out = slewed.update(1.0, 0.0);
            let expected = 0.1 * f64::from(step);
            assert!(
                (out - expected).abs() < 1e-12,
                "step {step}: P-only slewed output must be {expected}; got {out}"
            );
            assert_eq!(slewed.integral_state(), 0.0);
        }
    }

    /// Regression: non-finite inputs return NaN without poisoning controller state.
    #[test]
    fn tustin_nan_input_does_not_poison_state() {
        let gains = PIDGains {
            kp: 1.0,
            ki: 1.0,
            kd: 0.1,
        };
        let dt = 0.01;
        let mut ctrl = TustinPIDController::new(gains, dt).with_output_limits(-10.0, 10.0);
        let mut ref_ctrl = TustinPIDController::new(gains, dt).with_output_limits(-10.0, 10.0);

        let a = ctrl.update(1.0, 0.0);
        let b = ref_ctrl.update(1.0, 0.0);
        assert!((a - b).abs() < 1e-15);

        assert!(ctrl.update(f64::NAN, 0.0).is_nan());
        assert!(ctrl.update(1.0, f64::INFINITY).is_nan());

        let after = ctrl.update(1.0, 0.2);
        let ref_after = ref_ctrl.update(1.0, 0.2);
        assert!(
            (after - ref_after).abs() < 1e-15,
            "state must remain unpoisoned after non-finite input: got {after}, expected {ref_after}"
        );
    }
}
