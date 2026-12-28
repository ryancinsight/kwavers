//! Driver-specific readings. Electra owns board checks and typed comparisons.
use crate::ssot::*;
use aequitas_014::systems::si::quantities::{Dimensionless, Power, Pressure};
use electra_board_field::validate::Bound;

/// Beam and pulser checks keep native quantities through comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BeamCheck {
    /// Achieved pressure at the focus.
    Focal(Pressure),
    /// Mechanical index.
    MechanicalIndex(Dimensionless),
    /// Steering passes the grating-lobe criterion.
    GratingFree(bool),
    /// Minimum power headroom across the tiles.
    Resistor(Power),
    /// Longest edge duration divided by its step.
    Edge(Dimensionless),
    /// Number of limited tiles. A missing measurement fails validation.
    Limited(Option<usize>, usize),
}
impl BeamCheck {
    /// Stable name used by the experiment recorder.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Focal(_) => CHECK_FOCAL_PRESSURE_NAME,
            Self::MechanicalIndex(_) => CHECK_MI_NAME,
            Self::GratingFree(_) => CHECK_GRATING_LOBE_NAME,
            Self::Resistor(_) => CHECK_RESISTOR_MARGIN_NAME,
            Self::Edge(_) => CHECK_EDGE_SETTLE_NAME,
            Self::Limited(..) => CHECK_CURRENT_LIMITED_NAME,
        }
    }
    /// Apply the shared limits in their declared dimensions.
    #[must_use]
    pub fn passes(self) -> bool {
        let name = self.name();
        match self {
            Self::Focal(v) => Bound::lower(
                name,
                v,
                Pressure::from_base(KWVERS_MIN_FOCAL_PRESSURE_1MPA_IN_PA),
            )
            .passes(),
            Self::MechanicalIndex(v) => Bound::upper(
                name,
                v,
                Dimensionless::from_base(KWVERS_MI_CAVITATION_CEILING),
            )
            .passes(),
            Self::GratingFree(ok) => ok,
            Self::Resistor(v) => {
                Bound::lower(name, v, Power::from_base(KWVERS_MIN_RESISTOR_MARGIN_W)).passes()
            }
            Self::Edge(v) => Bound::upper(name, v, Dimensionless::from_base(1.)).passes(),
            Self::Limited(Some(n), tiles) => tiles > 0 && Bound::upper(name, n, tiles).passes(),
            Self::Limited(None, _) => false,
        }
    }
}

/// Driver checks from the analytical or simulated beam and optional edge data.
#[derive(Clone, Debug, PartialEq)]
pub struct BeamReport {
    /// Individual contributions.
    pub checks: Vec<BeamCheck>,
    /// True when all requested checks passed.
    pub all_pass: bool,
}
impl BeamReport {
    pub(crate) fn new(checks: Vec<BeamCheck>) -> Self {
        let all_pass = checks.iter().all(|c| c.passes());
        Self { checks, all_pass }
    }
    pub(crate) fn metrics(
        pressure: Pressure,
        mi: Dimensionless,
        grating_free: bool,
        margin: Power,
    ) -> Self {
        let mut checks = Vec::with_capacity(6);
        checks.extend([
            BeamCheck::Focal(pressure),
            BeamCheck::MechanicalIndex(mi),
            BeamCheck::GratingFree(grating_free),
            BeamCheck::Resistor(margin),
        ]);
        Self::new(checks)
    }

    pub(crate) fn with_edges(mut self, edges: [BeamCheck; 2]) -> Self {
        self.all_pass &= edges.iter().all(|c| c.passes());
        self.checks.extend(edges);
        self
    }
}
