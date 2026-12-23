//! Reference sound speed of the κ-corrected k-space operator (#1865).
//!
//! Every acoustic solver that builds `κ = sinc(c_ref·Δt·|k|/2)` (Treeby &
//! Cox 2010, J. Biomed. Opt. 15(2) 021314, Eq. 11) or gates its step on the
//! k-space bound takes `c_ref` from one [`ReferenceSoundSpeed`] policy:
//! spectral FDTD and first- and second-order PSTD select it in their
//! configuration; the axisymmetric PSTD context follows PSTD; the GPU PSTD
//! paths use the default, [`kspace_reference_speed`].

use eunomia::F64;
use kwavers_core::error::{ConfigError, KwaversError, KwaversResult};
use serde::{Deserialize, Serialize};

/// How the reference sound speed `c_ref` of the κ-corrected k-space operator
/// is taken from the sampled sound speed `c0`: k-Wave's `medium.sound_speed_ref`,
/// which accepts `'min'`, `'mean'`, `'max'` or a number and defaults to the
/// maximum (`kspaceFirstOrder_inputChecking.m`).
///
/// A mode of speed `c` advances with `ω·Δt = 2·(c/c_ref)·sin(c_ref·Δt·|k|/2)`,
/// exact for `c = c_ref` and dispersive elsewhere, and the leapfrog is stable
/// for every `Δt` only where `c ≤ c_ref` (k-Wave `checkStability.m`).
///
/// - [`Self::Max`] (default): unconditionally stable in a lossless medium;
///   the fastest tissue propagates without dispersion, slower tissue with
///   some.
/// - [`Self::Mean`] and [`Self::Min`]: less dispersion in slow tissue, at the
///   price of the finite step bound `2/(c_ref·k_max)·asin(c_ref/c_max)` that
///   the solvers' stability gates then enforce.
/// - [`Self::Value`]: a caller-chosen speed in m/s, gated the same way when it
///   lies below `c_max`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum ReferenceSoundSpeed {
    /// `c_ref = min(c0)`.
    Min,
    /// `c_ref = mean(c0)`, the arithmetic mean over every sampled cell.
    Mean,
    /// `c_ref = max(c0)`, k-Wave's default.
    #[default]
    Max,
    /// A fixed `c_ref` in m/s; it must be finite and positive.
    Value(f64),
}

impl ReferenceSoundSpeed {
    /// `c_ref` of this policy for the sampled sound speed `sound_speed`.
    ///
    /// Every sample is checked whatever the policy, so a fixed
    /// [`Self::Value`] does not let a NaN cell reach the solver. The mean is
    /// taken about the first sample, `c₁ + Σ(cᵢ − c₁)/n`, so a uniform field
    /// gives its speed exactly, and is kept inside `[min, max]`.
    ///
    /// # Errors
    ///
    /// [`KwaversError::Config`] with [`ConfigError::InvalidValue`] naming
    /// `sound_speed` for an empty field or a non-finite or non-positive
    /// sample, or naming `reference_sound_speed` for a [`Self::Value`] that
    /// is not finite and positive.
    pub fn resolve<I>(self, sound_speed: I) -> KwaversResult<f64>
    where
        I: IntoIterator,
        I::Item: Into<f64>,
    {
        let stats = FinitePositiveStats::fold("sound_speed", sound_speed)?;
        match self {
            Self::Min => Ok(stats.min),
            Self::Mean => Ok(stats.mean()),
            Self::Max => Ok(stats.max),
            Self::Value(speed) if speed.is_finite() && speed > 0.0 => Ok(speed),
            Self::Value(speed) => Err(refusal(
                "reference_sound_speed",
                speed.to_string(),
                "reference sound speed must be finite and positive".to_owned(),
            )),
        }
    }
}

/// Minimum, maximum and shifted sum of a field whose every sample is finite
/// and positive.
#[derive(Debug, Clone, Copy)]
struct FinitePositiveStats {
    min: f64,
    max: f64,
    first: f64,
    /// `Σ(cᵢ − c₁)`.
    deviation_sum: f64,
    count: usize,
}

impl FinitePositiveStats {
    fn fold<I>(parameter: &str, samples: I) -> KwaversResult<Self>
    where
        I: IntoIterator,
        I::Item: Into<f64>,
    {
        let mut stats: Option<Self> = None;
        for sample in samples {
            let sample: f64 = sample.into();
            if !sample.is_finite() || sample <= 0.0 {
                return Err(refusal(
                    parameter,
                    sample.to_string(),
                    format!("every {parameter} sample must be finite and positive"),
                ));
            }
            stats = Some(match stats {
                None => Self {
                    min: sample,
                    max: sample,
                    first: sample,
                    deviation_sum: 0.0,
                    count: 1,
                },
                Some(s) => Self {
                    min: s.min.min(sample),
                    max: s.max.max(sample),
                    first: s.first,
                    deviation_sum: s.deviation_sum + (sample - s.first),
                    count: s.count + 1,
                },
            });
        }
        stats.ok_or_else(|| {
            refusal(
                parameter,
                "[]".to_owned(),
                format!("{parameter} field must not be empty"),
            )
        })
    }

    fn mean(self) -> f64 {
        let mean = self.first + self.deviation_sum / F64::from_count(self.count).0;
        mean.clamp(self.min, self.max)
    }
}

fn refusal(parameter: &str, value: String, constraint: String) -> KwaversError {
    KwaversError::Config(ConfigError::InvalidValue {
        parameter: parameter.to_owned(),
        value,
        constraint,
    })
}

/// Reference sound speed `c_ref` of the κ-corrected k-space operator under
/// the default policy [`ReferenceSoundSpeed::Max`]: the maximum of the
/// sampled sound speed `c0`.
///
/// This is k-Wave's default (`kspaceFirstOrder*`: `c_ref = max(c0(:))`).
/// With `c_ref = c_max` the κ-corrected leapfrog has no step bound in a
/// lossless medium (`kspaceFirstOrder` `checkStability.m`:
/// `dt_stability_limit = Inf`), and the maximum is exact in floating point,
/// so a uniform medium gets `c_ref = c` on every grid size. A smaller `c_ref`
/// (the mean, say) trades a finite step bound
/// `2/(c_ref·k_max)·asin(c_ref/c_max)` for less dispersion in slow cells.
///
/// The same value is the `c_max` the stability gates and the C-PML profile
/// use, so one fold serves both.
///
/// # Errors
///
/// [`KwaversError::Config`] with [`ConfigError::InvalidValue`] when the field
/// is empty, or when any sample is non-finite or not positive. `f64::max`
/// drops a NaN, so a plain fold would hand a NaN cell through as if it were
/// the next-slowest speed.
pub fn kspace_reference_speed<I>(sound_speed: I) -> KwaversResult<f64>
where
    I: IntoIterator,
    I::Item: Into<f64>,
{
    ReferenceSoundSpeed::Max.resolve(sound_speed)
}

/// Maximum of a sampled material field whose every sample must be finite and
/// positive, such as the sound speed `c0` or the ambient density `ρ₀`.
///
/// This is the one check a solver runs on its sampled medium at construction
/// (#1865): a medium passes a non-finite or non-positive sample through
/// rather than flooring it, so the refusal names the field instead of the run
/// silently using a substitute value.
///
/// # Errors
///
/// [`KwaversError::Config`] with [`ConfigError::InvalidValue`] naming
/// `parameter` when `samples` is empty, or when any sample is non-finite or
/// not positive. `f64::max` drops a NaN, so a plain fold would hand a NaN
/// cell through as if it were the next-smallest value.
pub fn finite_positive_maximum<I>(parameter: &str, samples: I) -> KwaversResult<f64>
where
    I: IntoIterator,
    I::Item: Into<f64>,
{
    FinitePositiveStats::fold(parameter, samples).map(|stats| stats.max)
}

#[cfg(test)]
mod tests;
