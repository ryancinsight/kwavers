//! Reference sound speed of the κ-corrected k-space operator (#1865).
//!
//! Every acoustic solver that builds `κ = sinc(c_ref·Δt·|k|/2)` (Treeby &
//! Cox 2010, J. Biomed. Opt. 15(2) 021314, Eq. 11) or gates its step on the
//! k-space bound takes `c_ref` from [`kspace_reference_speed`]: spectral FDTD,
//! first- and second-order PSTD, the axisymmetric PSTD context, and the GPU
//! PSTD paths. The policy does not depend on the simulation type.

use kwavers_core::error::{ConfigError, KwaversError, KwaversResult};

/// Reference sound speed `c_ref` of the κ-corrected k-space operator: the
/// maximum of the sampled sound speed `c0`.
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
    let refuse = |value: String, constraint: &str| {
        KwaversError::Config(ConfigError::InvalidValue {
            parameter: "sound_speed".to_owned(),
            value,
            constraint: constraint.to_owned(),
        })
    };
    let mut c_max: Option<f64> = None;
    for c in sound_speed {
        let c: f64 = c.into();
        if !c.is_finite() || c <= 0.0 {
            return Err(refuse(
                c.to_string(),
                "every sound speed sample must be finite and positive",
            ));
        }
        c_max = Some(c_max.map_or(c, |m| m.max(c)));
    }
    c_max.ok_or_else(|| refuse("[]".to_owned(), "sound speed field must not be empty"))
}

#[cfg(test)]
mod tests;
