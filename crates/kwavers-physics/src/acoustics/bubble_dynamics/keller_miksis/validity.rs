//! Regime screening for the first-order Keller–Miksis equation.
//! The Mach thresholds are reporting conventions. A low Mach number alone
//! does not validate the gas law, spherical geometry or emission model.

use super::super::BubbleParameters;
use kwavers_core::error::{KwaversResult, PhysicsError};

const FACTOR_FLOOR: f64 = 0.05;
const DENOMINATOR_TOL: f64 = 1e-8;

/// Worst observed regime on the accepted mechanical trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum KmRegime {
    /// Every sampled speed is below 0.1 times the ambient liquid sound speed.
    LowMach,
    /// At least one sample needs observable-specific validation.
    RequiresValidation,
    /// At least one sample reached sonic speed or used regularization.
    Extrapolated,
}

/// Signed ambient wall Mach and complete acceleration coefficients at one state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KmCoefficient {
    /// Signed U/c₀, positive for expansion.
    pub mach: f64,
    /// Complete unregularized coefficient divided by radius.
    pub raw_over_radius: f64,
    /// Complete regularized coefficient divided by radius.
    pub used_over_radius: f64,
    /// Whether the floor changed the mechanical equation.
    pub regularized: bool,
}

impl KmCoefficient {
    pub(super) fn evaluate(
        params: &BubbleParameters,
        radius: f64,
        speed: f64,
    ) -> KwaversResult<(Self, f64)> {
        let c = params.c_liquid;
        let rho = params.rho_liquid;
        let mu = params.mu_liquid;
        if !(radius.is_finite()
            && radius > 0.0
            && speed.is_finite()
            && c.is_finite()
            && c > 0.0
            && rho.is_finite()
            && rho > 0.0
            && mu.is_finite()
            && mu >= 0.0)
        {
            return Err(PhysicsError::InvalidState {
                field: "Keller–Miksis wall or liquid".into(), value: format!("R={radius}, U={speed}, c={c}, ρ={rho}, μ={mu}"),
                reason: "finite positive radius, density and sound speed and nonnegative viscosity required".into()
            }.into());
        }
        let mach = speed / c;
        let x = 1.0 - mach;
        let regularized = x.abs() < FACTOR_FLOOR;
        let used = if regularized {
            FACTOR_FLOOR.copysign(x)
        } else {
            x
        };
        let visc = 4.0 * mu / (rho * c);
        let raw = radius * x + visc;
        let denominator = radius * used + visc;
        let scale = radius + visc;
        if !denominator.is_finite()
            || !raw.is_finite()
            || denominator.abs() < 1e-12
            || denominator.abs().min(raw.abs()) <= DENOMINATOR_TOL * scale
        {
            return Err(PhysicsError::NumericalInstabilityGeneral {
                message: format!("ill-conditioned Keller–Miksis coefficient at R={radius}, U/c={mach}: raw={raw}, used={denominator} m"),
            }.into());
        }
        Ok((
            Self {
                mach,
                raw_over_radius: raw / radius,
                used_over_radius: denominator / radius,
                regularized,
            },
            denominator,
        ))
    }

    fn regime(self) -> KmRegime {
        if self.regularized || self.mach.abs() >= 1.0 {
            KmRegime::Extrapolated
        } else if self.mach.abs() >= 0.1 {
            KmRegime::RequiresValidation
        } else {
            KmRegime::LowMach
        }
    }
}

/// Cumulative diagnostics of accepted adaptive samples. Times are seconds;
/// first observations bound a crossing time to the preceding sample interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KmHistory {
    /// Worst observed applicability category.
    pub regime: KmRegime,
    /// First sampled time of |M| ≥ 0.1.
    pub first_caution_s: Option<f64>,
    /// First sampled time of extrapolation.
    pub first_extrapolation_s: Option<f64>,
    /// Smallest signed Mach number and its time in seconds.
    pub min_mach: (f64, f64),
    /// Largest signed Mach number and its time in seconds.
    pub max_mach: (f64, f64),
    /// Whether any accepted sample used the coefficient floor.
    pub used_floor: bool,
    /// Last accepted coefficient, including its raw and regularized values.
    pub last: KmCoefficient,
}

impl KmHistory {
    pub(super) fn observe(
        history: &mut Option<Self>,
        sample: KmCoefficient,
        time: f64,
    ) -> KwaversResult<()> {
        if !time.is_finite() {
            return Err(PhysicsError::InvalidParameter {
                parameter: "KM observation time".into(),
                value: time,
                reason: "time must be finite".into(),
            }
            .into());
        }
        let regime = sample.regime();
        let h = history.get_or_insert(Self {
            regime,
            first_caution_s: None,
            first_extrapolation_s: None,
            min_mach: (sample.mach, time),
            max_mach: (sample.mach, time),
            used_floor: false,
            last: sample,
        });
        if (h.last.mach > 1.0) != (sample.mach > 1.0)
            || h.last.raw_over_radius.is_sign_positive()
                != sample.raw_over_radius.is_sign_positive()
            || h.last.used_over_radius.is_sign_positive()
                != sample.used_over_radius.is_sign_positive()
        {
            return Err(PhysicsError::NumericalInstabilityGeneral {
                message: format!("Keller–Miksis coefficient crossed a pole or its outward-sonic discontinuity by t={time} s; previous={:?}, current={sample:?}",h.last),
            }.into());
        }
        h.last = sample;
        h.regime = h.regime.max(regime);
        h.used_floor |= sample.regularized;
        if regime >= KmRegime::RequiresValidation {
            h.first_caution_s.get_or_insert(time);
        }
        if regime == KmRegime::Extrapolated {
            h.first_extrapolation_s.get_or_insert(time);
        }
        if sample.mach < h.min_mach.0 {
            h.min_mach = (sample.mach, time);
        }
        if sample.mach > h.max_mach.0 {
            h.max_mach = (sample.mach, time);
        }
        Ok(())
    }
}
