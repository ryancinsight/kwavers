//! Azimuthal power of a complex focal plane sampled on concentric circles.
//!
//! This measures a two-dimensional Fourier spectrum, not a spherical projection.
//! A positive charge has phase `exp(+i m phi)`. The caller supplies the core
//! position and interpolates the complex field before taking magnitudes.
//! Sufficient angular sampling is essential as aliased charges are indistinguishable.

use kwavers_math::fft::{fft_1d_complex_slice_inplace, Complex64};
use std::f64::consts::{PI, TAU};

/// A measurement borrows the spectrum until the workspace is reused.
#[derive(Debug)]
pub struct VortexReport<'a> {
    /// Fractions of integrated squared pressure in FFT order. Bin k denotes
    /// charge k modulo N. The even Nyquist bin contributes to total power.
    pub modal_fractions: &'a [f64],
    /// Fraction of total power in the requested signed charge.
    pub purity: f64,
    /// Zero-based ring with greatest azimuthal mean pressure magnitude.
    pub peak_ring: usize,
    /// 20 log10(core magnitude / peak ring mean). A perfect null is −∞.
    pub null_depth_db: f64,
    /// Closed phase winding on the peak ring, in turns. Undefined at a
    /// sampled zero or an ambiguous half-turn between adjacent samples.
    pub winding: Option<f64>,
}

/// Reasons an azimuthal spectrum cannot be measured.
#[derive(Debug, PartialEq, Eq)]
pub enum VortexError {
    /// Require at least three angles and one complete ring.
    Shape,
    /// The charge is outside the uniquely signed range |m| < N/2.
    Charge,
    /// Non-finite core or sample.
    NonFinite,
    /// Every ring sample vanishes.
    ZeroPower,
}

/// Reusable storage for one complex FFT and the accumulated power spectrum.
pub struct VortexWorkspace {
    samples: Vec<Complex64>,
    power: Vec<f64>,
}

impl VortexWorkspace {
    /// # Errors
    /// Returns [`VortexError::Shape`] for fewer than three angular samples.
    pub fn new(angles: usize) -> Result<Self, VortexError> {
        if angles < 3 {
            return Err(VortexError::Shape);
        }
        Ok(Self {
            samples: vec![Complex64::default(); angles],
            power: vec![0.0; angles],
        })
    }

    /// Analyze equally spaced radial midpoints r_j = (j + 1/2) Δr.
    /// Each contiguous ring has N counterclockwise samples starting at
    /// phi=0, without a repeated endpoint. The core is a separate sample.
    ///
    /// For each charge, sum (2j+1) |FFT_j[m]|² over radii, then normalize
    /// by the sum over **all** bins. The weight is proportional to annular
    /// area. Opposite phases at different radii cannot cancel power.
    ///
    /// # Errors
    /// Rejects incomplete rings, aliased targets, non-finite samples and
    /// zero total power. See [`VortexError`].
    pub fn analyze(
        &mut self,
        rings: &[Complex64],
        core: Complex64,
        charge: isize,
    ) -> Result<VortexReport<'_>, VortexError> {
        let n = self.samples.len();
        if rings.is_empty() || !rings.len().is_multiple_of(n) {
            return Err(VortexError::Shape);
        }
        if charge.unsigned_abs() > (n - 1) / 2 {
            return Err(VortexError::Charge);
        }
        if !core.is_finite() {
            return Err(VortexError::NonFinite);
        }
        // Scale before the FFT so overall pressure units cannot overflow
        // or underflow the power computation. Divide components directly.
        let mut scale = 0.0_f64;
        for z in rings {
            if !z.is_finite() {
                return Err(VortexError::NonFinite);
            }
            scale = scale.max(z.re.abs()).max(z.im.abs());
        }
        if scale == 0.0 {
            return Err(VortexError::ZeroPower);
        }
        self.power.fill(0.0);
        let mut peak = 0.0;
        let mut peak_ring = 0;
        for (j, ring) in rings.chunks_exact(n).enumerate() {
            let mut magnitude = 0.0;
            for (dst, z) in self.samples.iter_mut().zip(ring) {
                *dst = Complex64::new(z.re / scale, z.im / scale);
                magnitude += dst.norm_sqr().sqrt();
            }
            if magnitude > peak {
                peak_ring = j;
                peak = magnitude;
            }
            fft_1d_complex_slice_inplace(&mut self.samples);
            let area = 2.0 * j as f64 + 1.0;
            for (p, z) in self.power.iter_mut().zip(&self.samples) {
                *p += area * z.norm_sqr();
            }
        }
        let total: f64 = self.power.iter().sum();
        for p in &mut self.power {
            *p /= total;
        }
        let start = peak_ring * n;
        let bin = charge.rem_euclid(n as isize) as usize;
        // hypot(MAX, MAX) overflows even when the ratio is exactly one.
        let core_scale = core.re.abs().max(core.im.abs());
        let null_depth_db = if core_scale == 0.0 {
            f64::NEG_INFINITY
        } else {
            let relative = (core.re / core_scale).hypot(core.im / core_scale);
            20.0 * ((core_scale.log10() - scale.log10()) + (relative / (peak / n as f64)).log10())
        };
        Ok(VortexReport {
            modal_fractions: &self.power,
            purity: self.power[bin],
            peak_ring,
            null_depth_db,
            winding: winding(&rings[start..start + n]),
        })
    }
}

fn winding(ring: &[Complex64]) -> Option<f64> {
    let last = ring.last()?;
    let mut prev = last.im.atan2(last.re);
    let mut sum = 0.0;
    for z in ring {
        if z.re == 0.0 && z.im == 0.0 {
            return None;
        }
        let phase = z.im.atan2(z.re);
        let delta = phase - prev;
        if (delta.abs() - PI).abs() <= 8.0 * f64::EPSILON {
            return None;
        }
        sum += if delta > PI {
            delta - TAU
        } else if delta < -PI {
            delta + TAU
        } else {
            delta
        };
        prev = phase;
    }
    Some(sum / TAU)
}

#[cfg(test)]
mod tests;
