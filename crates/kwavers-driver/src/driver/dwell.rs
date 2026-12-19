//! How long a drive waveform holds each of its levels (#1920, judge round 2 on #1936).
//!
//! A cycle of an `N`-level staircase takes `2·(N − 1)` equal steps of `V_pp/(N − 1)`
//! ([`crate::SwitchingScheme::edge_step`]), but the levels need not be held equally long: an edge
//! has only the dwell of the level it steps into before the next level is commanded, so whether
//! every edge settles is decided by the waveform's **shortest** level dwell, not by
//! `T/(2·(N − 1))`. [`DwellPattern`] names the dwell pattern; its default is the sine-following
//! staircase, the standard harmonic-optimised wave for every level count.
//!
//! Every pattern here is quarter-wave symmetric, as the standard staircase waveforms are: in the
//! first quarter period the wave steps up one level at each switching angle
//! `0 < α₁ < … < α_s < π/2`, `s = ⌊(N − 1)/2⌋`, and the rest of the cycle mirrors it. An odd level
//! count holds 0 V for `2α₁` around each zero crossing; an even level count (`±V, ±V/3`) also
//! steps at the zero crossing itself, holding `±V/(N − 1)` for `α₁`. The top level is held for
//! `π − 2α_s` (Rodriguez, Lai & Peng 2002, "Multilevel inverters: a survey of topologies,
//! controls, and applications", IEEE Trans. Ind. Electron. 49(4):724–738, §IV-A, fundamental
//! switching frequency staircase).

use std::f64::consts::PI;

/// Dwell pattern of a drive waveform: how long it holds each output level (#1920).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum DwellPattern {
    /// Nearest-level staircase following a sine whose peak is the top level (modulation index 1):
    /// the wave switches when the reference crosses the midpoint between two levels, so
    /// `α_k = asin(h_k/A)` with `A = (N − 1)/2` level steps and `h_k` the positive midpoints
    /// (Kouro et al. 2010, "Recent advances and industrial applications of multilevel
    /// converters", IEEE Trans. Ind. Electron. 57(8):2553–2580, nearest level control). For
    /// return-to-zero this is the 120° conduction-angle wave, 0 V for 60° around each zero
    /// crossing, which cancels the third harmonic (`V̂_h ∝ cos(h·α)`, `α = 30°`; Mohan, Undeland
    /// & Robbins, *Power Electronics*, 3rd ed., Wiley 2003, ch. 8, output control by voltage
    /// cancellation): its shortest dwell is `T/6`. A sine-following five-level wave holds 0 V for
    /// `2·asin(¼)/2π·T ≈ T/12.4`. Two levels give the square wave, `T/2`.
    #[default]
    SineFollowing,
    /// Every level held equally long, `T/(2·(N − 1))`: the square wave, the 90° quasi-square
    /// return-to-zero wave (`T/4` per level), and an equal-dwell staircase (`T/8` at five levels).
    EqualDwell,
    /// Explicit first-quarter switching angles: a return-to-zero conduction angle
    /// ([`StaircaseAngles::return_to_zero`]) or a selective-harmonic-elimination staircase
    /// (Cowell, Smith & Freear 2013, "Phase-inversion-based selective harmonic elimination
    /// (PI-SHE) in multi-level switched-mode tone- and frequency-modulated excitation", IEEE
    /// Trans. Ultrason. Ferroelectr. Freq. Control 60(6):1084–1097).
    Angles(StaircaseAngles),
}

impl DwellPattern {
    /// Shortest level dwell of an `n_levels`-level waveform with this pattern, as a fraction of
    /// the drive period. `NaN` for fewer than two levels, or for [`DwellPattern::Angles`] whose
    /// angle count is not `⌊(n_levels − 1)/2⌋`.
    #[must_use]
    pub fn shortest_dwell_fraction(self, n_levels: usize) -> f64 {
        if n_levels < 2 {
            return f64::NAN;
        }
        let odd = n_levels % 2 == 1;
        let s = (n_levels - 1) / 2;
        match self {
            Self::EqualDwell => 1.0 / (2.0 * (n_levels - 1) as f64),
            Self::SineFollowing => {
                // Positive midpoints between levels, in level steps: `k − ½` (odd) or `k` (even).
                let amplitude = (n_levels - 1) as f64 / 2.0;
                let offset = if odd { 0.5 } else { 0.0 };
                quarter_wave_shortest(
                    odd,
                    (1..=s).map(|k| ((k as f64 - offset) / amplitude).asin()),
                )
            }
            Self::Angles(angles) if angles.len == s => {
                quarter_wave_shortest(odd, angles.as_slice().iter().copied())
            }
            Self::Angles(_) => f64::NAN,
        }
    }
}

/// Shortest dwell (fraction of the period) of a quarter-wave-symmetric staircase with increasing
/// first-quarter switching angles `alphas` (radians); `odd` when the level count is odd.
fn quarter_wave_shortest(odd: bool, alphas: impl Iterator<Item = f64>) -> f64 {
    let mut shortest = f64::INFINITY;
    // An odd staircase holds 0 V from −α₁ to α₁; an even one steps at the zero crossing (0).
    let mut previous: Option<f64> = if odd { None } else { Some(0.0) };
    for alpha in alphas {
        let dwell = previous.map_or(2.0 * alpha, |p| alpha - p);
        shortest = shortest.min(dwell);
        previous = Some(alpha);
    }
    // Top level, from α_s to π − α_s (the whole half period for a two-level square wave).
    let top = PI - 2.0 * previous.unwrap_or(0.0);
    shortest.min(top) / (2.0 * PI)
}

/// Validated first-quarter switching angles of a staircase waveform: strictly increasing, in
/// `(0, π/2)`, at most [`StaircaseAngles::MAX_ANGLES`] of them (enough for 33 levels) (#1920).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaircaseAngles {
    angles: [f64; StaircaseAngles::MAX_ANGLES],
    len: usize,
}

impl StaircaseAngles {
    /// Most switching angles one pattern carries.
    pub const MAX_ANGLES: usize = 16;

    /// The angles `angles_rad` (radians), or `None` unless they are finite, strictly increasing,
    /// inside `(0, π/2)` and at most [`Self::MAX_ANGLES`]. An `N`-level wave takes
    /// `⌊(N − 1)/2⌋` of them (none for two levels).
    #[must_use]
    pub fn new(angles_rad: &[f64]) -> Option<Self> {
        if angles_rad.len() > Self::MAX_ANGLES {
            return None;
        }
        let in_range = angles_rad.iter().all(|&a| a > 0.0 && a < PI / 2.0);
        let increasing = angles_rad.windows(2).all(|w| w[0] < w[1]);
        if !(in_range && increasing) {
            return None;
        }
        let mut angles = [0.0; Self::MAX_ANGLES];
        angles[..angles_rad.len()].copy_from_slice(angles_rad);
        Some(Self {
            angles,
            len: angles_rad.len(),
        })
    }

    /// A return-to-zero wave holding `±V` for `conduction_angle_rad` of each half period and
    /// 0 V for the rest (`α₁ = (π − θ)/2`), or `None` unless `0 < θ < π`. 120° (`2π/3`) is the
    /// third-harmonic-free wave [`DwellPattern::SineFollowing`] gives; 90° is the quarter-wave
    /// quasi-square.
    #[must_use]
    pub fn return_to_zero(conduction_angle_rad: f64) -> Option<Self> {
        Self::new(&[(PI - conduction_angle_rad) / 2.0])
    }

    /// The angles (radians), increasing.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.angles[..self.len]
    }
}
