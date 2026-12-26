//! Feedback controller for cavitation control
//!
//! This module provides a unified interface to the modular control components
//! in the control/ subdirectory.

use super::control::{
    AdaptiveController, CavitationSafetyLimits, CavitationSafetyMonitor, StateEstimator,
};
// Import types that will be re-exported
pub use super::control::{ControlOutput, ControlStrategy, FeedbackConfig};
pub use super::detection::CavitationMetrics;
use super::detection::{CavitationDetector, SpectralDetector};
use super::pid_controller::{PIDConfig, PIDController, PIDGains};
use leto::ArrayView1;

/// Main feedback controller
pub struct FeedbackController {
    config: FeedbackConfig,
    detector: Box<dyn CavitationDetector>,
    pid_controller: PIDController,
    state_estimator: StateEstimator,
    safety_monitor: CavitationSafetyMonitor,
    adaptive_controller: AdaptiveController,
}

impl std::fmt::Debug for FeedbackController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeedbackController")
            .field("config", &self.config)
            .field("detector", &"<dyn CavitationDetector>")
            .field("pid_controller", &self.pid_controller)
            .field("state_estimator", &self.state_estimator)
            .field("safety_monitor", &self.safety_monitor)
            .field("adaptive_controller", &self.adaptive_controller)
            .finish()
    }
}

impl FeedbackController {
    /// Create new feedback controller
    #[must_use]
    pub fn new(config: FeedbackConfig, fundamental_freq: f64, sample_rate: f64) -> Self {
        // Initialize PID controller
        let pid_config = PIDConfig {
            gains: PIDGains {
                kp: 1.0,
                ki: 0.1,
                kd: 0.01,
            },
            sample_time: 1.0 / sample_rate,
            output_min: config.min_amplitude,
            output_max: config.max_amplitude,
            ..Default::default()
        };

        let mut pid_controller = PIDController::new(pid_config);
        pid_controller.set_setpoint(config.target_intensity);

        Self {
            config,
            detector: Box::new(SpectralDetector::new(fundamental_freq, sample_rate)),
            pid_controller,
            state_estimator: StateEstimator::new(),
            safety_monitor: CavitationSafetyMonitor::new(CavitationSafetyLimits::default()),
            adaptive_controller: AdaptiveController::new(0.01),
        }
    }

    /// Process control loop
    pub fn process(&mut self, signal: &ArrayView1<f64>) -> ControlOutput {
        // Detect cavitation
        let raw_metrics = self.detector.detect(signal);

        // Estimate state with temporal smoothing
        let metrics = self.state_estimator.estimate(&raw_metrics);

        // Check safety
        let safe = self.safety_monitor.check_safety(&metrics);

        // Calculate control error
        let error = self.config.target_intensity - metrics.intensity;

        // Get PID control output
        let pid_output = self.pid_controller.update(metrics.intensity);

        // Apply control strategy
        let mut output = match self.config.strategy {
            ControlStrategy::AmplitudeOnly => ControlOutput {
                amplitude: pid_output.control_signal,
                frequency: 0.0,
                pulse_width: 1.0,
                phase: 0.0,
                modulation_index: 0.0,
                safety_limited: false,
                error,
                cavitation_intensity: metrics.intensity,
                control_active: safe,
            },
            ControlStrategy::PulseWidthModulation => {
                // Derive duty cycle from the normalized PID output so the loop is
                // negative-feedback and the integral term sustains the setpoint when error == 0.
                let duty_cycle = self.duty_from_pid(pid_output.control_signal);
                ControlOutput {
                    amplitude: self.config.max_amplitude,
                    frequency: 0.0,
                    pulse_width: duty_cycle,
                    phase: 0.0,
                    modulation_index: duty_cycle,
                    safety_limited: false,
                    error,
                    cavitation_intensity: metrics.intensity,
                    control_active: safe,
                }
            }
            ControlStrategy::FrequencyModulation => {
                let freq_shift = pid_output.control_signal * 0.1; // ±10% frequency
                ControlOutput {
                    amplitude: self.config.max_amplitude,
                    frequency: freq_shift,
                    pulse_width: 1.0,
                    phase: 0.0,
                    modulation_index: freq_shift,
                    safety_limited: false,
                    error,
                    cavitation_intensity: metrics.intensity,
                    control_active: safe,
                }
            }
            ControlStrategy::Combined => {
                // Combine PID amplitude with matching normalized-PID PWM duty cycle.
                let duty_cycle = self.duty_from_pid(pid_output.control_signal);
                ControlOutput {
                    amplitude: pid_output.control_signal,
                    frequency: 0.0,
                    pulse_width: duty_cycle,
                    phase: 0.0,
                    modulation_index: duty_cycle,
                    safety_limited: false,
                    error,
                    cavitation_intensity: metrics.intensity,
                    control_active: safe,
                }
            }
        };

        // Apply safety limits
        output = self.safety_monitor.apply_safety_limits(output);

        // Adapt parameters if enabled
        let target = self.config.target_intensity;
        self.adaptive_controller
            .adapt_parameters(&mut self.config, &metrics, target);

        output
    }

    /// Reset controller state
    pub fn reset(&mut self) {
        self.detector.reset();
        self.pid_controller.reset();
        self.state_estimator.reset();
        self.safety_monitor.reset();
        self.adaptive_controller.reset();
    }

    /// Update configuration
    pub fn update_config(&mut self, config: FeedbackConfig) {
        self.config = config;
        self.pid_controller
            .set_setpoint(self.config.target_intensity);
    }

    /// Get current configuration
    #[must_use]
    pub fn config(&self) -> &FeedbackConfig {
        &self.config
    }

    /// Normalize a PID control signal onto `[0, 1]` over `[min_amplitude, max_amplitude]`.
    fn duty_from_pid(&self, control_signal: f64) -> f64 {
        let span = self.config.max_amplitude - self.config.min_amplitude;
        if span > 0.0 && span.is_finite() {
            ((control_signal - self.config.min_amplitude) / span).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::numerical::MHZ_TO_HZ;
    use leto::Array1;

    #[test]
    fn test_feedback_controller_creation() {
        let config = FeedbackConfig::default();
        let controller = FeedbackController::new(config, MHZ_TO_HZ, 10.0 * MHZ_TO_HZ);
        assert_eq!(controller.config().target_intensity, 0.5);
    }

    #[test]
    fn test_control_output() {
        let config = FeedbackConfig::default();
        let mut controller = FeedbackController::new(config, MHZ_TO_HZ, 10.0 * MHZ_TO_HZ);
        let signal = Array1::zeros(1024);
        let output = controller.process(&signal.view());
        assert!(output.amplitude >= 0.0);
        assert!(output.amplitude <= 1.0);
    }

    #[test]
    fn test_pwm_and_combined_use_sustaining_pid_duty() {
        for strategy in [
            ControlStrategy::PulseWidthModulation,
            ControlStrategy::Combined,
        ] {
            let config = FeedbackConfig {
                strategy,
                target_intensity: 0.5,
                min_amplitude: 0.0,
                max_amplitude: 1.0,
                ..FeedbackConfig::default()
            };
            let mut controller = FeedbackController::new(config, MHZ_TO_HZ, 10.0 * MHZ_TO_HZ);

            // Quiescent start (I = 0 < target = 0.5): drive must turn on (duty > 0).
            let zero_signal = Array1::zeros(1024);
            let out_zero = controller.process(&zero_signal.view());
            assert!(
                out_zero.pulse_width > 0.4,
                "{strategy:?}: expected positive duty at I=0, got {}",
                out_zero.pulse_width
            );

            // Repeated zero-intensity calls accumulate integral action so duty rises.
            let out_accum = controller.process(&zero_signal.view());
            assert!(
                out_accum.pulse_width >= out_zero.pulse_width,
                "{strategy:?}: expected duty to increase or hold under sustained positive error"
            );

            // Direct helper check: PID output is mapped linearly onto [0, 1] and clamped.
            assert!((controller.duty_from_pid(0.0) - 0.0).abs() < 1e-12);
            assert!((controller.duty_from_pid(0.35) - 0.35).abs() < 1e-12);
            assert!((controller.duty_from_pid(1.5) - 1.0).abs() < 1e-12);
            assert!((controller.duty_from_pid(-0.5) - 0.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_pwm_duty_matches_amplitude_only_pid_and_handles_degenerate_span() {
        let mut amp_ctrl = FeedbackController::new(
            FeedbackConfig {
                strategy: ControlStrategy::AmplitudeOnly,
                target_intensity: 0.5,
                min_amplitude: 0.2,
                max_amplitude: 1.2,
                ..FeedbackConfig::default()
            },
            MHZ_TO_HZ,
            10.0 * MHZ_TO_HZ,
        );
        let mut pwm_ctrl = FeedbackController::new(
            FeedbackConfig {
                strategy: ControlStrategy::PulseWidthModulation,
                target_intensity: 0.5,
                min_amplitude: 0.2,
                max_amplitude: 1.2,
                ..FeedbackConfig::default()
            },
            MHZ_TO_HZ,
            10.0 * MHZ_TO_HZ,
        );

        let signal = Array1::zeros(1024);
        let amp_out = amp_ctrl.process(&signal.view());
        let pwm_out = pwm_ctrl.process(&signal.view());
        let expected_duty = ((amp_out.amplitude - 0.2) / 1.0).clamp(0.0, 1.0);
        assert!(
            (pwm_out.pulse_width - expected_duty).abs() < 1e-12,
            "PWM duty {} != normalized AmplitudeOnly output {}",
            pwm_out.pulse_width,
            expected_duty
        );

        let mut degenerate = FeedbackController::new(
            FeedbackConfig {
                strategy: ControlStrategy::PulseWidthModulation,
                min_amplitude: 0.5,
                max_amplitude: 0.5,
                ..FeedbackConfig::default()
            },
            MHZ_TO_HZ,
            10.0 * MHZ_TO_HZ,
        );
        assert_eq!(degenerate.process(&signal.view()).pulse_width, 0.0);
    }
}
