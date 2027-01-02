//! Apodization types for transducer arrays.
//!
//! Defines the `ApodizationType` enum used throughout the kwavers stack
//! for specifying transmit and receive apodization windows.

use leto_special::application::signal::{self, Kaiser};

/// Apodization type for transducer elements.
///
/// Specifies the weighting applied to elements in a transducer array
/// during transmit and receive operations.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ApodizationType {
    /// Uniform weighting (boxcar)
    #[default]
    Uniform,
    /// Hann/Hanning window
    Hanning,
    /// Hamming window
    Hamming,
    /// Blackman window
    Blackman,
    /// Tukey window with specified cosine fraction `r`
    Tukey { r: f64 },
    /// Gaussian. Linear sigma is a fraction of the full span. For
    /// [Self::radial_weight] it is a fraction of the radius instead.
    Gaussian { sigma: f64 },
    /// Symmetric Kaiser. The sign of beta is ignored. Zero is uniform and nonfinite beta gives NaN.
    Kaiser { beta: f64 },
}

/// Peak-normalized Gaussian. Distance from the center and sigma must
/// use the same units (e.g. meters for a piston). Divide before squaring
/// so very small or large widths do not spuriously underflow or overflow.
/// Negative widths retain their magnitude. At either signed zero the
/// limiting point response is one only at the exact center. NaNs propagate.
#[inline]
#[must_use]
pub fn gaussian_weight(distance: f64, sigma: f64) -> f64 {
    if sigma == 0.0 && !distance.is_nan() {
        return f64::from(distance == 0.0);
    }
    (-0.5 * (distance / sigma).powi(2)).exp()
}

impl ApodizationType {
    /// Evaluate at a fractional position from left (0) to right (1).
    /// The caller owns support checks and the singleton convention.
    #[inline]
    #[must_use]
    pub fn linear_weight(self, position: f64) -> f64 {
        self.linear_evaluator()(position)
    }

    /// Evaluate on a supported radius from center (0) to rim (1).
    /// The caller decides whether to clip or reject points beyond the rim.
    /// Gaussian sigma here is measured in radii. Evaluating that window at
    /// (1 + radius) / 2 without adjusting sigma would double its width.
    #[inline]
    #[must_use]
    pub fn radial_weight(self, radius: f64) -> f64 {
        match self {
            Self::Gaussian { sigma } => gaussian_weight(radius, sigma),
            _ => self.linear_weight(0.5 * (1.0 + radius)),
        }
    }

    /// Weight at a valid index. Empty and singleton apertures retain unit gain.
    #[inline]
    #[must_use]
    pub fn weights(&self, element_index: usize, num_elements: usize) -> f64 {
        self.evaluator(num_elements)(element_index)
    }

    /// Build one weight per element in a single allocation. Kaiser evaluates
    /// each mirrored pair once at the nearer endpoint. This guarantees exact
    /// symmetry. The right half can differ from direct evaluation by rounding.
    #[must_use]
    pub fn weight_vector(self, n: usize) -> Vec<f64> {
        let weight = self.evaluator(n);
        if !matches!(self, Self::Kaiser { .. }) {
            return (0..n).map(weight).collect();
        }
        let mut values = Vec::with_capacity(n);
        values.extend((0..n.div_ceil(2)).map(weight));
        for i in (0..n / 2).rev() {
            values.push(values[i]);
        }
        values
    }

    /// Prepare one aperture without allocating. Reuse the Kaiser denominator
    /// across indices. The caller supplies indices in 0..num_elements.
    #[inline]
    pub fn evaluator(self, num_elements: usize) -> impl Fn(usize) -> f64 {
        let weight = self.linear_evaluator();
        move |i| {
            if num_elements <= 1 {
                return 1.0;
            }
            weight(i as f64 / (num_elements - 1) as f64)
        }
    }

    #[inline]
    fn linear_evaluator(self) -> impl Fn(f64) -> f64 {
        let kaiser = Kaiser::new(match self {
            Self::Kaiser { beta } => beta,
            _ => 0.0,
        });
        move |x| match self {
            Self::Uniform => 1.0,
            Self::Hanning => signal::hann(x),
            Self::Hamming => signal::hamming(x),
            Self::Blackman => signal::blackman(x),
            Self::Tukey { r } => signal::tukey(x, r),
            Self::Gaussian { sigma } => gaussian_weight(x - 0.5, sigma),
            Self::Kaiser { .. } => kaiser.weight(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{signal, ApodizationType as A};

    #[test]
    fn delegated_coefficients_match_at_every_index() {
        for n in [2, 3, 8, 17, 64, 127, 1024] {
            for i in 0..n {
                let x = i as f64 / (n - 1) as f64;
                for (kind, expected) in [
                    (A::Hanning, signal::hann(x)),
                    (A::Hamming, signal::hamming(x)),
                    (A::Blackman, signal::blackman(x)),
                    (A::Tukey { r: 0.3 }, signal::tukey(x, 0.3)),
                    (A::Kaiser { beta: 8.6 }, signal::kaiser(x, 8.6)),
                    (A::Kaiser { beta: 0.0 }, 1.0),
                ] {
                    assert_eq!(kind.weights(i, n).to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn kaiser_vector_uses_the_nearer_endpoint() {
        for n in [0, 1, 2, 3, 16, 63, 64, 257] {
            for beta in [0.0, 5.0, 8.6, 14.0, 1000.0] {
                let kind = A::Kaiser { beta };
                let v = kind.weight_vector(n);
                assert_eq!(v.len(), n);
                for (i, w) in v.iter().enumerate() {
                    assert_eq!(w.to_bits(), v[n - 1 - i].to_bits());
                    assert_eq!(w.to_bits(), kind.weights(i.min(n - 1 - i), n).to_bits());
                    assert!((w - kind.weights(i, n)).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn aperture_conventions() {
        for n in [0, 1] {
            assert_eq!(A::Kaiser { beta: 14.0 }.weights(0, n), 1.0);
            assert_eq!(A::Hanning.weights(0, n), 1.0);
        }
        assert_eq!(A::Gaussian { sigma: 0.25 }.weights(0, 9), (-2.0_f64).exp());
        let k = A::Kaiser { beta: 8.6 }.evaluator(9);
        assert!((k(0) - 0.0013325139979024198).abs() < 1e-14);
        assert_eq!(k(4), 1.0);
        assert_eq!(k(0), k(8));
    }

    #[test]
    fn broadside_pressure_matches_independent_fft() {
        // 64 isotropic point elements at half-wavelength pitch.
        // Independent references: scipy.signal.windows.kaiser(64, beta),
        // abs(rfft(w, 65536)) / sum(w). Bins correspond to sin(theta)=k/32768.
        // Sample the half-amplitude crossing and strongest sidelobe for
        // each window. Compute actual pressure by direct complex summation.
        for (beta, half, peak, peak_db) in [
            (0.0, 618, 1465, -13.25432382419),
            (5.0, 941, 2231, -37.24049579771),
            (8.6, 1192, 3212, -62.78053406813),
            (14.0, 1496, 4870, -105.72424676188),
        ] {
            let weight = A::Kaiser { beta }.evaluator(64);
            let gain: f64 = (0..64).map(&weight).sum();
            let pressure = |bin: i32| {
                let phase = std::f64::consts::PI * f64::from(bin) / 32768.0;
                let (mut re, mut im) = (0.0_f64, 0.0_f64);
                for i in 0..64 {
                    let (s, c) = (phase * i as f64).sin_cos();
                    let w = weight(i);
                    re += w * c;
                    im += w * s;
                }
                re.hypot(im) / gain
            };
            assert!(pressure(half - 1) > 0.5 && pressure(half) <= 0.5);
            let p = pressure(peak);
            assert!(p > pressure(peak - 1) && p > pressure(peak + 1));
            assert!((20.0 * p.log10() - peak_db).abs() < 1e-7);
        }
    }

    #[test]
    fn gaussian_units_zero_width_and_dynamic_range() {
        let g = A::Gaussian { sigma: 0.25 };
        assert!((g.linear_weight(0.75) - 0.6065306597126334).abs() < 1e-15);
        assert!((g.radial_weight(0.5) - 0.1353352832366127).abs() < 1e-15);
        for width in [f64::from_bits(1), 1e-250, -0.2, 1e250] {
            assert!(
                (super::gaussian_weight(width.abs(), width) - 0.6065306597126334).abs() < 1e-15
            );
        }
        for sigma in [-0.0, 0.0] {
            let w = A::Gaussian { sigma };
            assert_eq!(w.weight_vector(5), [0., 0., 1., 0., 0.]);
            assert_eq!(w.weight_vector(4), [0.; 4]);
            assert_eq!(w.weight_vector(1), [1.]);
            assert_eq!(w.radial_weight(0.0), 1.);
            assert_eq!(w.radial_weight(1e-250), 0.);
        }
        assert!(super::gaussian_weight(f64::NAN, 0.0).is_nan());
        assert!(super::gaussian_weight(0.0, f64::NAN).is_nan());
    }

    #[test]
    fn independent_quarter_span_coefficients() {
        for (kind, half) in [
            (A::Uniform, 1.),
            (A::Hanning, 0.5),
            (A::Hamming, 0.54),
            (A::Blackman, 0.34),
            (A::Tukey { r: 0.5 }, 1.),
        ] {
            assert!((kind.linear_weight(0.25) - half).abs() < 1e-14);
            assert!((kind.radial_weight(0.5) - half).abs() < 1e-14);
        }
    }
}
