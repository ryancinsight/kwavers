//! One constructor, propagation and plugin CFL contract.

use kwavers_core::error::{ConfigError, KwaversError, KwaversResult};

use crate::forward::fdtd::config::{FdtdConfig, TemporalScheme};

// Magnitude of the signed central substep: 2^(1/3) / (2 - 2^(1/3)).
const YOSHIDA4_CFL_DIVISOR: f64 = 1.702_414_383_919_315_3;

#[derive(Debug)]
pub(super) struct TimeStepContract {
    spatial_courant_length: f64,
    max_speed: f64,
    scheme: TemporalScheme,
    staggered: bool,
    initial_dt: f64,
}

impl TimeStepContract {
    pub(super) fn new(config: &FdtdConfig, spatial_courant_length: f64, max_speed: f64) -> Self {
        Self {
            spatial_courant_length,
            max_speed,
            scheme: config.temporal_scheme,
            staggered: config.staggered_grid,
            initial_dt: config.dt,
        }
    }

    pub(super) fn sampled_max_speed(&self) -> f64 {
        self.max_speed
    }

    pub(super) fn limit(&self, speed: f64) -> f64 {
        let spatial_limit = self.spatial_courant_length / speed;
        if self.scheme == TemporalScheme::Yoshida4 {
            spatial_limit / YOSHIDA4_CFL_DIVISOR
        } else {
            spatial_limit
        }
    }

    pub(super) fn validate(&self, config: &FdtdConfig, dt: f64) -> KwaversResult<()> {
        let invalid = |parameter: &str, value: String, constraint: String| {
            KwaversError::Config(ConfigError::InvalidValue {
                parameter: parameter.to_owned(),
                value,
                constraint,
            })
        };
        if !dt.is_finite() || dt <= 0.0 {
            return Err(invalid(
                "dt",
                dt.to_string(),
                "time step must be positive and finite".into(),
            ));
        }
        if config.temporal_scheme != self.scheme || config.staggered_grid != self.staggered {
            return Err(invalid(
                "temporal_scheme/staggered_grid",
                format!("{:?}/{}", config.temporal_scheme, config.staggered_grid),
                "construct a new solver to change the initialized field time levels".into(),
            ));
        }
        if self.scheme == TemporalScheme::Yoshida4 && dt.to_bits() != self.initial_dt.to_bits() {
            return Err(invalid(
                "dt",
                dt.to_string(),
                "Yoshida4 uses the solver's original timestep; construct a new solver to change it"
                    .into(),
            ));
        }
        if self.max_speed.is_finite() && self.max_speed > 0.0 {
            let limit = self.limit(self.max_speed);
            if dt > limit {
                return Err(invalid(
                    "dt",
                    dt.to_string(),
                    format!(
                        "time step exceeds the CFL stability limit dt_max = {limit:.6e} s ({:?})",
                        self.scheme
                    ),
                ));
            }
        }
        Ok(())
    }
}
