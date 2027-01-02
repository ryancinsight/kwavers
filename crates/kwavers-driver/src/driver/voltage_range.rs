//! The one voltage-rating convention for pulser outputs and T/R switches (#1909): a
//! [`VoltageRange`] is the pair of most-positive and most-negative voltages a node may reach,
//! referred to ground, typed as Aequitas [`ElectricPotential`]s.
//!
//! Datasheets quote ratings three ways — a unipolar `0 to +150 V`, a bipolar `0 to ±100 V`, or a
//! `200 Vpp` span — and a drive is specified by its peak-to-peak swing `V_pp` (the quantity the
//! loss model's `C·V_pp²` uses). A rating alone cannot be compared with `V_pp`: the same ±100 V
//! part takes a 200 Vpp two-level swing but only ±75 V of a 150 Vpp return-to-zero drive, and a
//! `0 to +150 V` part takes 150 Vpp two-level and no return-to-zero drive at all. So the drive is
//! placed in the rails as the waveform requires ([`VoltageRange::excursion`]) and the resulting
//! excursion, itself a [`VoltageRange`], is what a T/R switch must contain.

use aequitas_014::systems::si::quantities::ElectricPotential;

use super::SwitchingScheme;

/// Most-positive and most-negative voltage of a node, referred to ground; `negative ≤ 0 ≤
/// positive`. Used both as a rating (the limits a pulser output or T/R switch may reach) and as
/// a drive's excursion inside those limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoltageRange {
    positive: ElectricPotential,
    negative: ElectricPotential,
}

impl VoltageRange {
    /// `0 V` to `+peak`: a unipolar output such as HV7355's "0 to +150V output voltage"; `None`
    /// unless `peak` is finite and `≥ 0` (a NaN or negative peak was silently taken as `|peak|`,
    /// #1915).
    #[must_use]
    pub const fn unipolar(peak: ElectricPotential) -> Option<Self> {
        let p = *peak.as_base();
        if p.is_finite() && p >= 0.0 {
            Some(Self {
                positive: peak,
                negative: ElectricPotential::from_base(0.0),
            })
        } else {
            None
        }
    }

    /// `±peak`: a symmetric bipolar output such as STHVUP32's "0V～±100V" (200 Vpp); `None`
    /// unless `peak` is finite and `≥ 0` (#1915).
    #[must_use]
    pub const fn bipolar(peak: ElectricPotential) -> Option<Self> {
        let p = *peak.as_base();
        if p.is_finite() && p >= 0.0 {
            Some(Self {
                positive: peak,
                negative: ElectricPotential::from_base(-p),
            })
        } else {
            None
        }
    }

    /// The rails scaled toward ground by `derating` (each rail times
    /// [`VoltageDerating::fraction`]): the range a design may use when it keeps a margin below the
    /// absolute rating (#1915). [`VoltageDerating::NONE`] returns the range unchanged.
    #[must_use]
    pub fn derated(self, derating: VoltageDerating) -> Self {
        Self {
            positive: self.positive * derating.fraction(),
            negative: self.negative * derating.fraction(),
        }
    }

    /// Rails `positive` and `negative`, or `None` unless both are finite and
    /// `negative ≤ 0 ≤ positive`.
    #[must_use]
    pub fn new(positive: ElectricPotential, negative: ElectricPotential) -> Option<Self> {
        let (p, n) = (positive.into_base(), negative.into_base());
        (p.is_finite() && n.is_finite() && n <= 0.0 && p >= 0.0)
            .then_some(Self { positive, negative })
    }

    /// Most-positive voltage (≥ 0).
    #[must_use]
    pub fn positive(self) -> ElectricPotential {
        self.positive
    }

    /// Most-negative voltage (≤ 0).
    #[must_use]
    pub fn negative(self) -> ElectricPotential {
        self.negative
    }

    /// Span `positive − negative`: the datasheets' "Vpp" figure.
    #[must_use]
    pub fn peak_to_peak(self) -> ElectricPotential {
        self.positive - self.negative
    }

    /// Whether the range reaches below ground.
    #[must_use]
    pub fn is_bipolar(self) -> bool {
        self.negative.into_base() < 0.0
    }

    /// Number of high-voltage rails the range needs: one for unipolar, two for bipolar.
    #[must_use]
    pub fn rail_count(self) -> usize {
        1 + usize::from(self.is_bipolar())
    }

    /// Whether `other` lies within this range (a T/R switch rating containing a drive excursion).
    #[must_use]
    pub fn contains(self, other: Self) -> bool {
        other.positive <= self.positive && other.negative >= self.negative
    }

    /// Largest peak-to-peak swing `scheme` can take within this range: the full span for a
    /// two-level drive, `2·min(positive, −negative)` for a ground-symmetric one.
    #[must_use]
    pub fn max_swing(self, scheme: SwitchingScheme) -> ElectricPotential {
        if scheme.is_ground_symmetric() {
            self.positive.min(-self.negative) * 2.0
        } else {
            self.peak_to_peak()
        }
    }

    /// Excursion of a `v_pp` drive with `scheme` inside this range, or `None` when it does not
    /// fit (or `v_pp` is negative or not finite). Ground-symmetric schemes sit at `±V_pp/2`; a
    /// two-level drive is centred on ground as far as the rails allow, so a unipolar part swings
    /// `0 → V_pp` and a bipolar one `±V_pp/2`.
    #[must_use]
    pub fn excursion(self, scheme: SwitchingScheme, v_pp: ElectricPotential) -> Option<Self> {
        let v = v_pp.into_base();
        if !(v.is_finite() && v >= 0.0) || v_pp > self.max_swing(scheme) {
            return None;
        }
        let (p, n) = (self.positive.into_base(), self.negative.into_base());
        let low = if scheme.is_ground_symmetric() {
            -0.5 * v
        } else {
            (-0.5 * v).max(n).min(p - v)
        };
        Some(Self {
            positive: ElectricPotential::from_base(low + v),
            negative: ElectricPotential::from_base(low),
        })
    }
}

/// Unwrap a rating in a `const` item: a rejected rating (NaN or negative peak) fails the build
/// instead of reaching a catalog table.
pub(crate) const fn const_rating(range: Option<VoltageRange>) -> VoltageRange {
    match range {
        Some(range) => range,
        None => panic!("voltage rating must be finite with negative ≤ 0 ≤ positive"),
    }
}

/// Fraction of a part's absolute voltage rating a design allows itself, in `(0, 1]`: `0.8` keeps
/// a 20 % margin below the rails, [`VoltageDerating::NONE`] qualifies at 100 % of the rating
/// (#1915). Component-derating practice applies a voltage factor of this kind to the absolute
/// maximum rating (NASA EEE-INST-002 derates power-MOSFET drain–source voltage to 75 %); the
/// factor is a design policy, not a datasheet figure, so it is the caller's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoltageDerating(f64);

impl VoltageDerating {
    /// No derating: the full rating is usable.
    pub const NONE: Self = Self(1.0);

    /// `fraction` of the rating, or `None` unless `0 < fraction ≤ 1` (NaN included).
    #[must_use]
    pub const fn new(fraction: f64) -> Option<Self> {
        if fraction > 0.0 && fraction <= 1.0 {
            Some(Self(fraction))
        } else {
            None
        }
    }

    /// The usable fraction of the rating, in `(0, 1]`.
    #[must_use]
    pub const fn fraction(self) -> f64 {
        self.0
    }
}

impl Default for VoltageDerating {
    fn default() -> Self {
        Self::NONE
    }
}
