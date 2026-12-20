//! The strength of a difference-graph prior together with its units
//! (kwavers#1926, #1876).
//!
//! A prior on the [`super::GridGraph`] (smoothness `(w/2)·Σ|Dm|²`, smoothed TV
//! `w·Σ√(|Dm|² + ε)`, `ε` added to `|Dm|²`) differentiates the model either in grid cells
//! (`h = 1`, the units every kwavers prior used before kwavers#1876) or in
//! physical units on the grid spacing (`D_α m = Δ_α m / h_α`). The same
//! number means different things in the two: on an isotropic grid of
//! spacing `h` a per-cell weight `w` equals a physical weight `w·h` for TV
//! and `w·h²` for smoothness ([`RegularizationWeight::physical_equivalent`]);
//! on an anisotropic grid no single physical weight reproduces it, since the
//! per-cell prior weighs each axis by `h_α^p` (smoothness `p = 2`, and TV's
//! square root couples the axes). The weight therefore carries its units,
//! and [`RegularizationWeight::spacing`] picks the spacing its graph is built
//! on, so a per-cell weight gives the per-cell prior on every grid exactly.

/// Weight of a difference-graph prior, tagged with the units of the
/// differences it multiplies (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RegularizationWeight {
    /// Dimensionless strength per grid cell: the prior differentiates in
    /// grid-index units (`h = 1` on every axis), so its effect on the model
    /// does not depend on the spacing but its physical meaning does.
    PerCell(f64),
    /// Strength in physical units: the prior differentiates on the grid
    /// spacing (`∇m` in units of `m` per metre), so a weight keeps its
    /// meaning when the resolution or the axis ratio changes.
    Physical(f64),
}

impl RegularizationWeight {
    /// The prior switched off.
    pub const OFF: Self = Self::PerCell(0.0);

    /// The numeric weight, in the units of its variant.
    #[must_use]
    pub const fn value(self) -> f64 {
        match self {
            Self::PerCell(w) | Self::Physical(w) => w,
        }
    }

    /// Whether the prior contributes (`value() > 0`).
    #[must_use]
    pub fn is_active(self) -> bool {
        self.value() > 0.0
    }

    /// Whether the weight is in physical units.
    #[must_use]
    pub const fn is_physical(self) -> bool {
        matches!(self, Self::Physical(_))
    }

    /// The same units with the value multiplied by `factor` (an adaptive
    /// schedule, a continuation step).
    #[must_use]
    pub fn scaled(self, factor: f64) -> Self {
        match self {
            Self::PerCell(w) => Self::PerCell(w * factor),
            Self::Physical(w) => Self::Physical(w * factor),
        }
    }

    /// The spacing the prior's graph is built on: the grid's `physical`
    /// spacing for [`Self::Physical`], unit spacing for [`Self::PerCell`].
    #[must_use]
    pub const fn spacing<const N: usize>(self, physical: [f64; N]) -> [f64; N] {
        match self {
            Self::PerCell(_) => [1.0; N],
            Self::Physical(_) => physical,
        }
    }

    /// The physical weight with the same effect on an isotropic grid of
    /// spacing `h`, for a prior homogeneous of degree `order` in `D` (1 for
    /// TV, whose smoothing `ε` then scales by `1/h²` too, 2 for smoothness):
    /// `w·h^order` for [`Self::PerCell`], the value itself for
    /// [`Self::Physical`].
    #[must_use]
    pub fn physical_equivalent(self, h: f64, order: i32) -> f64 {
        match self {
            Self::PerCell(w) => w * h.powi(order),
            Self::Physical(w) => w,
        }
    }
}

impl Default for RegularizationWeight {
    /// [`Self::OFF`].
    fn default() -> Self {
        Self::OFF
    }
}
