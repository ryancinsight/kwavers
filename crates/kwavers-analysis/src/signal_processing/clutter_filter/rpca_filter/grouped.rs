//! Grouped-angle RPCA (GA-RPCA) and FMAS nonlinear compounding.
//!
//! Xue et al. (2026) group a multi-angle plane-wave ensemble by steering
//! angle and apply RPCA filtering to each angle group independently —
//! "the data are partitioned into N angle groups with independent RPCA
//! filtering per group", so the scheme "multiplies RPCA calls by N" —
//! before the filtered angle frames are compounded with the nonlinear
//! frame multiply and sum (FMAS) operator. Concatenating the angle
//! groups gives the grouped Casorati matrix of the paper's Eq. [6],
//! `X_G = [X_1 … X_ω]`; the decomposition itself is per group.
//!
//! FMAS (Kang et al. 2020, as printed in Xue et al. Eq. [3]) compounds
//! `N` beamformed frames through all angle pairs:
//!
//! ```text
//! Γ_{k,n} = sign(IQ_k · IQ_n*) · sqrt(IQ_k · IQ_n*),   Y = Σ_{k<n} Γ_{k,n}.
//! ```
//!
//! As printed, the formula is the real-valued form. For complex I/Q data
//! this module uses the standard complex generalisation
//! `z ↦ z / |z|^{1/2}`, which reduces to `sign(z)·sqrt|z|` for real `z`
//! and preserves the pair-product phase; this substitution is recorded
//! here because the paper does not state a complex form.
//!
//! References:
//! - Xue et al. (2026), DOI: 10.21037/qims-2026-0920
//! - Kang, J., et al. (2020). "Frame multiply and sum" nonlinear
//!   compounding for ultrafast ultrasound (as cited by Xue et al.).

use super::{RpcaConfig, RpcaDecomposition, RpcaFilter};
use eunomia::Complex64;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array1, Array2};

/// Grouped-angle RPCA filter: one independent RPCA decomposition per
/// steering-angle group.
#[derive(Debug, Clone)]
pub struct GroupedAngleRpcaFilter {
    rpca: RpcaFilter,
}

impl GroupedAngleRpcaFilter {
    /// Create a grouped filter from an RPCA configuration.
    ///
    /// # Errors
    /// - Propagates the `KwaversError` from configuration validation.
    pub fn new(config: RpcaConfig) -> KwaversResult<Self> {
        Ok(Self {
            rpca: RpcaFilter::new(config)?,
        })
    }

    /// Decompose every angle group, returning one decomposition per
    /// angle, in input order.
    ///
    /// Each entry of `angles` is that angle's Casorati matrix
    /// (pixels × slow-time frames). All groups must share the same pixel
    /// count and frame count, matching a single acquisition ensemble.
    ///
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` when no angle group is
    ///   given or the groups' shapes disagree.
    /// - Propagates the errors of [`RpcaFilter::decompose`].
    pub fn decompose_angles(
        &self,
        angles: &[Array2<Complex64>],
    ) -> KwaversResult<Vec<RpcaDecomposition>> {
        validate_angle_groups(angles)?;
        angles.iter().map(|x| self.rpca.decompose(x)).collect()
    }

    /// Filter every angle group, returning the sparse (blood) Casorati
    /// matrix per angle, in input order.
    ///
    /// # Errors
    /// - Propagates the errors of [`GroupedAngleRpcaFilter::decompose_angles`].
    pub fn filter_angles(
        &self,
        angles: &[Array2<Complex64>],
    ) -> KwaversResult<Vec<Array2<Complex64>>> {
        validate_angle_groups(angles)?;
        angles.iter().map(|x| self.rpca.filter(x)).collect()
    }
}

fn validate_angle_groups(angles: &[Array2<Complex64>]) -> KwaversResult<()> {
    let Some(first) = angles.first() else {
        return Err(KwaversError::InvalidInput(
            "GA-RPCA requires at least one angle group".to_owned(),
        ));
    };
    let shape = first.shape();
    if angles.iter().any(|x| x.shape() != shape) {
        return Err(KwaversError::InvalidInput(
            "GA-RPCA angle groups must share one Casorati shape".to_owned(),
        ));
    }
    Ok(())
}

/// FMAS nonlinear compounding of one slow-time instant across angles.
///
/// `frames` holds one complex image (flattened pixels) per steering
/// angle; the output is the pair-sum image `Y` of Xue et al. Eq. [3],
/// with the complex signed square root `z ↦ z / |z|^{1/2}` per pair.
///
/// # Errors
/// - Returns `KwaversError::InvalidInput` when fewer than two frames
///   are given or the frame lengths disagree.
pub fn fmas_compound(frames: &[Array1<Complex64>]) -> KwaversResult<Array1<Complex64>> {
    if frames.len() < 2 {
        return Err(KwaversError::InvalidInput(
            "FMAS compounding requires at least two angle frames".to_owned(),
        ));
    }
    let pixels = frames[0].len();
    if frames.iter().any(|f| f.len() != pixels) {
        return Err(KwaversError::InvalidInput(
            "FMAS frames must share one pixel count".to_owned(),
        ));
    }
    let mut out = Array1::from_elem(pixels, Complex64::new(0.0, 0.0));
    for k in 0..frames.len() {
        for n in k + 1..frames.len() {
            for p in 0..pixels {
                let z = frames[k][p] * frames[n][p].conj();
                let magnitude = z.norm();
                if magnitude > 0.0 {
                    out[p] += z / magnitude.sqrt();
                }
            }
        }
    }
    Ok(out)
}

/// Power Doppler image of GA-RPCA output: FMAS compounding of the
/// per-angle sparse components at every slow-time instant, accumulated
/// as `PD(pixel) = Σ_t |Y_t(pixel)|²`.
///
/// With a single angle group there are no pairs to compound and the
/// result is the plain per-pixel power `Σ_t |B(pixel, t)|²`.
///
/// # Errors
/// - Returns `KwaversError::InvalidInput` when no angle group is given
///   or the groups' shapes disagree.
pub fn grouped_power_doppler(
    sparse_by_angle: &[Array2<Complex64>],
) -> KwaversResult<Array1<f64>> {
    validate_angle_groups(sparse_by_angle)?;
    let [pixels, frames] = sparse_by_angle[0].shape();
    let mut power = Array1::zeros(pixels);
    if sparse_by_angle.len() == 1 {
        let sparse = &sparse_by_angle[0];
        for p in 0..pixels {
            let mut sum = 0.0;
            for t in 0..frames {
                sum += sparse[[p, t]].norm_sqr();
            }
            power[p] = sum;
        }
        return Ok(power);
    }
    let mut angle_frames: Vec<Array1<Complex64>> = Vec::with_capacity(sparse_by_angle.len());
    for t in 0..frames {
        angle_frames.clear();
        for sparse in sparse_by_angle {
            let mut frame = Array1::from_elem(pixels, Complex64::new(0.0, 0.0));
            for p in 0..pixels {
                frame[p] = sparse[[p, t]];
            }
            angle_frames.push(frame);
        }
        let compounded = fmas_compound(&angle_frames)?;
        for p in 0..pixels {
            power[p] += compounded[p].norm_sqr();
        }
    }
    Ok(power)
}
