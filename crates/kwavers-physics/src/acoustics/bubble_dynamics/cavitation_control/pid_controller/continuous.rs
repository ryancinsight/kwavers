use super::core::{ControllerOutput, ErrorIntegral, PIDConfig, PIDGains};

/// PID Controller with partial-integration anti-windup, ISA 2-DOF setpoint weighting,
/// backward-Euler derivative filtering, and bumpless gain updates.
///
/// The integral state is stored in output units (`∫ ki·e·dt`) so that runtime calls to
/// [`PIDController::update_gains`] do not retroactively rescale accumulated integral action.
///
/// The derivative acts on the weighted error `e_d = γ·setpoint - measurement` where
/// `γ = config.derivative_setpoint_weighting` (default `0.0`, derivative on measurement,
/// avoiding setpoint kick), filtered via the backward-Euler form:
///
/// `d[k] = (τ·d[k-1] + Δe_d) / (τ + dt)`
///
/// where `τ = config.derivative_filter.max(0.0)` and `dt = config.sample_time`.
#[derive(Debug)]
pub struct PIDController {
    config: PIDConfig,
    /// Integral term stored in output units (`∫ ki·e·dt`), clamped to `±integral_limit`.
    integral: ErrorIntegral,
    previous_d_error: f64,
    derivative_state: f64,
    setpoint: f64,
    initialized: bool,
}

impl PIDController {
    #[must_use]
    pub fn new(config: PIDConfig) -> Self {
        Self {
            integral: ErrorIntegral::new(config.integral_limit),
            config,
            previous_d_error: 0.0,
            derivative_state: 0.0,
            setpoint: 0.0,
            initialized: false,
        }
    }

    /// Set the target setpoint
    pub fn set_setpoint(&mut self, setpoint: f64) {
        self.setpoint = setpoint;
    }

    /// Reset the controller state
    pub fn reset(&mut self) {
        self.integral.reset();
        self.previous_d_error = 0.0;
        self.derivative_state = 0.0;
        self.initialized = false;
    }

    /// Update gains dynamically without bumping the accumulated integral term.
    ///
    /// Because the integral state is stored in output units (`∫ ki·e·dt`), changing `ki`
    /// only affects subsequent integration increments.
    pub fn update_gains(&mut self, gains: PIDGains) {
        self.config.gains = gains;
    }

    /// Compute control output using ISA 2-DOF PID with partial-integration anti-windup
    /// and backward-Euler derivative filtering.
    pub fn update(&mut self, measurement: f64) -> ControllerOutput {
        let error = self.setpoint - measurement;
        let d_error = self
            .config
            .derivative_setpoint_weighting
            .mul_add(self.setpoint, -measurement);

        // Initialize on first call so the first derivative step is zero.
        if !self.initialized {
            self.previous_d_error = d_error;
            self.derivative_state = 0.0;
            self.initialized = true;
        }

        // Proportional term with setpoint weighting (β)
        let p_term = self.config.gains.kp
            * self
                .config
                .setpoint_weighting
                .mul_add(self.setpoint, -measurement);

        // Provisional integral term in output units (∫ ki·e·dt)
        let prev_integral = self.integral.value;
        let dt = self.config.sample_time;
        let delta_i = self.config.gains.ki * error * dt;
        let mut candidate_i = (prev_integral + delta_i)
            .clamp(-self.integral.limit, self.integral.limit);

        // Derivative term (ISA 2-DOF with backward-Euler low-pass filter):
        //   d[k] = (τ·d[k-1] + Δe_d) / (τ + dt)
        let tau = self.config.derivative_filter.max(0.0);
        let delta_d = d_error - self.previous_d_error;
        let filtered_derivative = tau.mul_add(self.derivative_state, delta_d) / (tau + dt);
        self.derivative_state = filtered_derivative;
        let d_term = self.config.gains.kd * filtered_derivative;

        // Calculate provisional control signal and saturation state
        let raw_output = p_term + candidate_i + d_term;
        let saturated =
            raw_output < self.config.output_min || raw_output > self.config.output_max;
        let control_signal = raw_output.clamp(self.config.output_min, self.config.output_max);

        // Partial-integration anti-windup: limit the integral increment to the remaining
        // output headroom when saturated in the increment's direction; allow unwinding.
        if saturated {
            if raw_output > self.config.output_max && delta_i > 0.0 {
                let headroom_max = self.config.output_max - p_term - d_term;
                candidate_i = candidate_i.min(headroom_max).max(prev_integral);
            } else if raw_output < self.config.output_min && delta_i < 0.0 {
                let headroom_min = self.config.output_min - p_term - d_term;
                candidate_i = candidate_i.max(headroom_min).min(prev_integral);
            }
            candidate_i = candidate_i.clamp(-self.integral.limit, self.integral.limit);
        }
        self.integral.value = candidate_i;
        let i_term = candidate_i;

        // Update state for next iteration
        self.previous_d_error = d_error;

        ControllerOutput {
            control_signal,
            proportional_term: p_term,
            integral_term: i_term,
            derivative_term: d_term,
            error,
            saturated,
        }
    }

    /// Get current configuration
    #[must_use]
    pub fn config(&self) -> &PIDConfig {
        &self.config
    }

    /// Get current accumulated integral term in output units (`∫ ki·e·dt`).
    #[must_use]
    pub fn integral_value(&self) -> f64 {
        self.integral.value
    }
}

#[cfg(test)]
mod tests {
    use super::super::core::{PIDConfig, PIDGains};
    use super::*;

    /// P-only controller (ki=kd=0, setpoint_weighting=1): first update with setpoint=1,
    /// measurement=0 yields proportional_term = kp*(1·sp - meas) = kp*error = 1.0.
    #[test]
    fn pid_p_only_first_update_proportional_equals_error() {
        let cfg = PIDConfig {
            gains: PIDGains {
                kp: 1.0,
                ki: 0.0,
                kd: 0.0,
            },
            setpoint_weighting: 1.0,
            ..PIDConfig::default()
        };
        let mut ctrl = PIDController::new(cfg);
        ctrl.set_setpoint(1.0);
        let out = ctrl.update(0.0);
        assert!(
            (out.proportional_term - 1.0).abs() < 1e-14,
            "proportional_term must be 1.0; got {}",
            out.proportional_term
        );
        assert!((out.error - 1.0).abs() < 1e-14);
        assert!(!out.saturated);
    }

    /// P-only with gain > output_max saturates output to output_max.
    #[test]
    fn pid_saturates_output_above_max() {
        let cfg = PIDConfig {
            gains: PIDGains {
                kp: 5.0,
                ki: 0.0,
                kd: 0.0,
            },
            output_max: 1.0,
            setpoint_weighting: 1.0,
            ..PIDConfig::default()
        };
        let mut ctrl = PIDController::new(cfg);
        ctrl.set_setpoint(1.0);
        let out = ctrl.update(0.0); // p_term = 5.0 > 1.0
        assert!(
            (out.control_signal - 1.0).abs() < 1e-14,
            "saturated control_signal must be clamped to 1.0; got {}",
            out.control_signal
        );
        assert!(out.saturated);
    }

    /// reset clears integral and marks controller as un-initialized.
    #[test]
    fn pid_reset_clears_integral() {
        let mut ctrl = PIDController::new(PIDConfig::default());
        ctrl.set_setpoint(1.0);
        ctrl.update(0.0); // accumulate integral
        ctrl.reset();
        assert!(
            ctrl.integral_value().abs() < 1e-30,
            "integral must be zero after reset"
        );
    }

    /// Regression test for #2269: sustained saturation must not wind up the integral.
    #[test]
    fn anti_windup_sustained_saturation_never_exceeds_unprotected() {
        // High rail: Kp = Ki = 1, sp = 10, limits = [0, 1], dt = 0.001
        let cfg_high = PIDConfig {
            gains: PIDGains {
                kp: 1.0,
                ki: 1.0,
                kd: 0.0,
            },
            sample_time: 0.001,
            output_min: 0.0,
            output_max: 1.0,
            integral_limit: 1e6,
            ..PIDConfig::default()
        };
        let mut ctrl = PIDController::new(cfg_high);
        ctrl.set_setpoint(10.0);
        for step in 1..=1000 {
            let out = ctrl.update(0.0);
            let unprotected = 1.0 * 10.0 * 0.001 * step as f64;
            assert!(out.saturated);
            assert!(
                ctrl.integral_value().abs() <= unprotected + 1e-12,
                "step {step}: integral {} exceeded unprotected {unprotected}",
                ctrl.integral_value()
            );
            assert!(
                ctrl.integral_value().abs() < 1e-15,
                "step {step}: partial integration must hold integral at 0.0 when P > max; got {}",
                ctrl.integral_value()
            );
        }

        // Low rail (symmetric): sp = -10, limits = [-1, 0]
        let cfg_low = PIDConfig {
            gains: PIDGains {
                kp: 1.0,
                ki: 1.0,
                kd: 0.0,
            },
            sample_time: 0.001,
            output_min: -1.0,
            output_max: 0.0,
            integral_limit: 1e6,
            ..PIDConfig::default()
        };
        let mut ctrl_low = PIDController::new(cfg_low);
        ctrl_low.set_setpoint(-10.0);
        for _ in 0..1000 {
            ctrl_low.update(0.0);
        }
        assert!(
            ctrl_low.integral_value().abs() < 1e-15,
            "low-rail saturation must hold integral at 0.0; got {}",
            ctrl_low.integral_value()
        );

        // Mild saturation: sp = 1.05, limits = [0, 1]
        let cfg_mild = PIDConfig {
            gains: PIDGains {
                kp: 1.0,
                ki: 1.0,
                kd: 0.0,
            },
            sample_time: 0.001,
            output_min: 0.0,
            output_max: 1.0,
            integral_limit: 1e6,
            ..PIDConfig::default()
        };
        let mut ctrl_mild = PIDController::new(cfg_mild);
        ctrl_mild.set_setpoint(1.05);
        for _ in 0..1000 {
            ctrl_mild.update(0.0);
        }
        assert!(
            ctrl_mild.integral_value().abs() < 1e-15,
            "mild saturation must hold integral at 0.0; got {}",
            ctrl_mild.integral_value()
        );

        // P inside limits: integral stops at exactly bound - P = 1.0 - 0.8 = 0.2
        let cfg_headroom = PIDConfig {
            gains: PIDGains {
                kp: 1.0,
                ki: 1.0,
                kd: 0.0,
            },
            sample_time: 0.01,
            output_min: 0.0,
            output_max: 1.0,
            integral_limit: 1e6,
            ..PIDConfig::default()
        };
        let mut ctrl_hr = PIDController::new(cfg_headroom);
        ctrl_hr.set_setpoint(0.8);
        for _ in 0..100 {
            ctrl_hr.update(0.0);
        }
        assert!(
            (ctrl_hr.integral_value() - 0.2).abs() < 1e-14,
            "integral must cap at output_max - P = 0.2; got {}",
            ctrl_hr.integral_value()
        );
    }

    /// Regression test for #2269: closed-loop saturation recovery matches reference partial integration.
    #[test]
    fn anti_windup_closed_loop_saturation_recovery() {
        let kp = 3.0;
        let ki = 2.0;
        let dt = 0.01;
        let u_min = 0.0;
        let u_max = 1.2;
        let sp = 1.0;

        let cfg = PIDConfig {
            gains: PIDGains { kp, ki, kd: 0.0 },
            sample_time: dt,
            output_min: u_min,
            output_max: u_max,
            integral_limit: 100.0,
            ..PIDConfig::default()
        };
        let mut ctrl = PIDController::new(cfg);
        ctrl.set_setpoint(sp);

        let mut x = 0.0;
        let mut x_ref = 0.0;
        let mut i_ref = 0.0;
        let mut max_overshoot = 0.0_f64;

        for _ in 0..1500 {
            let out = ctrl.update(x);

            // Reference partial-integration PI controller
            let err_ref = sp - x_ref;
            let p_ref = kp * err_ref;
            let di = ki * err_ref * dt;
            let mut i_cand = (i_ref + di).clamp(-100.0, 100.0);
            let raw_ref = p_ref + i_cand;
            if raw_ref > u_max && di > 0.0 {
                i_cand = i_cand.min(u_max - p_ref).max(i_ref);
            } else if raw_ref < u_min && di < 0.0 {
                i_cand = i_cand.max(u_min - p_ref).min(i_ref);
            }
            i_ref = i_cand;
            let u_ref = (p_ref + i_ref).clamp(u_min, u_max);

            assert!(
                (out.control_signal - u_ref).abs() < 1e-13,
                "control output {} diverged from reference {}",
                out.control_signal,
                u_ref
            );

            x += dt * (out.control_signal - x);
            x_ref += dt * (u_ref - x_ref);
            max_overshoot = max_overshoot.max(x - sp);
        }

        assert!(
            max_overshoot < 0.05,
            "overshoot {max_overshoot} too large after saturation recovery"
        );
        assert!(
            (x - sp).abs() < 0.01,
            "failed to settle near setpoint {sp}: x = {x}"
        );
    }

    /// Regression test for #2272: gamma = 0 produces zero derivative kick on a setpoint step.
    #[test]
    fn derivative_setpoint_weight_zero_eliminates_kick() {
        let cfg = PIDConfig {
            gains: PIDGains {
                kp: 0.0,
                ki: 0.0,
                kd: 1.0,
            },
            sample_time: 0.01,
            output_min: -1000.0,
            output_max: 1000.0,
            derivative_filter: 0.1,
            derivative_setpoint_weighting: 0.0,
            ..PIDConfig::default()
        };
        let mut ctrl = PIDController::new(cfg);
        ctrl.set_setpoint(0.0);
        let _ = ctrl.update(0.0);

        ctrl.set_setpoint(1.0);
        for step in 0..10 {
            let out = ctrl.update(0.0);
            assert!(
                out.derivative_term.abs() < 1e-15,
                "step {step}: gamma=0 must have zero derivative kick; got {}",
                out.derivative_term
            );
        }
    }

    /// Regression test for #2272: backward-Euler derivative filter uses `derivative_filter` as τ
    /// and matches `d[k] = (τ·d[k-1] + Δe_d) / (τ + dt)` at two different sample rates.
    #[test]
    fn derivative_backward_euler_filter_matches_two_sample_rates() {
        let tau = 0.05;
        let kd = 1.0;

        for &dt in &[0.01, 0.002] {
            let cfg = PIDConfig {
                gains: PIDGains {
                    kp: 0.0,
                    ki: 0.0,
                    kd,
                },
                sample_time: dt,
                output_min: -1000.0,
                output_max: 1000.0,
                derivative_filter: tau,
                derivative_setpoint_weighting: 0.0,
                ..PIDConfig::default()
            };
            let mut ctrl = PIDController::new(cfg);
            ctrl.set_setpoint(0.0);

            // Initialize at measurement = 0.0
            let init_out = ctrl.update(0.0);
            assert!(init_out.derivative_term.abs() < 1e-15);

            // Step measurement from 0.0 to 1.0 -> Δe_d = -1.0 on step 1, 0.0 thereafter
            let mut expected_d = 0.0;
            let mut prev_ed = 0.0;
            for step in 1..=20 {
                let meas = 1.0;
                let ed = -meas;
                let delta = ed - prev_ed;
                prev_ed = ed;
                expected_d = (tau * expected_d + delta) / (tau + dt);

                let out = ctrl.update(meas);
                assert!(
                    (out.derivative_term - kd * expected_d).abs() < 1e-13,
                    "dt={dt}, step={step}: got {}, expected {}",
                    out.derivative_term,
                    kd * expected_d
                );
            }
        }

        // Unfiltered limit (tau = 0.0): exact backward difference Δe_d / dt
        let dt = 0.01;
        let cfg_unfiltered = PIDConfig {
            gains: PIDGains {
                kp: 0.0,
                ki: 0.0,
                kd: 1.0,
            },
            sample_time: dt,
            output_min: -1000.0,
            output_max: 1000.0,
            derivative_filter: 0.0,
            derivative_setpoint_weighting: 0.0,
            ..PIDConfig::default()
        };
        let mut ctrl = PIDController::new(cfg_unfiltered);
        ctrl.update(0.0);
        let out = ctrl.update(1.0);
        assert!(
            (out.derivative_term - (-1.0 / dt)).abs() < 1e-12,
            "tau=0 must equal unfiltered backward difference -100; got {}",
            out.derivative_term
        );
    }

    /// Regression test for #2276: update_gains must be bumpless when ki changes.
    #[test]
    fn update_gains_is_bumpless() {
        let dt = 0.01;
        let cfg = PIDConfig {
            gains: PIDGains {
                kp: 0.0,
                ki: 0.1,
                kd: 0.0,
            },
            sample_time: dt,
            output_min: -1000.0,
            output_max: 1000.0,
            integral_limit: 1000.0,
            ..PIDConfig::default()
        };
        let mut ctrl = PIDController::new(cfg);
        ctrl.set_setpoint(1.0);

        let mut pre_output = 0.0;
        for _ in 0..500 {
            pre_output = ctrl.update(0.0).control_signal;
        }
        assert!(
            (pre_output - 0.5).abs() < 1e-12,
            "expected pre-retune output 0.5, got {pre_output}"
        );

        // Increase ki 20x: 0.1 -> 2.0
        let new_ki = 2.0;
        ctrl.update_gains(PIDGains {
            kp: 0.0,
            ki: new_ki,
            kd: 0.0,
        });
        let post_output = ctrl.update(0.0).control_signal;
        let expected_increment = new_ki * 1.0 * dt; // 0.02
        assert!(
            ((post_output - pre_output) - expected_increment).abs() < 1e-12,
            "retune bump: pre={pre_output}, post={post_output}, expected increment={expected_increment}"
        );

        // Lower ki dramatically: 2.0 -> 0.01
        let low_ki = 0.01;
        ctrl.update_gains(PIDGains {
            kp: 0.0,
            ki: low_ki,
            kd: 0.0,
        });
        let post_low = ctrl.update(0.0).control_signal;
        assert!(
            ((post_low - post_output) - low_ki * 1.0 * dt).abs() < 1e-12,
            "downward retune bump: pre={post_output}, post={post_low}"
        );

        // Transition through ki = 0.0 preserves accumulated integral term
        ctrl.update_gains(PIDGains {
            kp: 0.0,
            ki: 0.0,
            kd: 0.0,
        });
        let zero_ki_out = ctrl.update(0.0).control_signal;
        assert!((zero_ki_out - post_low).abs() < 1e-12);

        ctrl.update_gains(PIDGains {
            kp: 0.0,
            ki: 1.0,
            kd: 0.0,
        });
        let resumed_out = ctrl.update(0.0).control_signal;
        assert!(((resumed_out - zero_ki_out) - 1.0 * 1.0 * dt).abs() < 1e-12);
    }
}
