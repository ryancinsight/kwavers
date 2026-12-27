//! Placed component instances and their geometry.

use crate::board::{LayerId, NetId};
use crate::geom::{Nm, Point};
use crate::place::footprint::{FootprintDef, IsolationDomain};
pub use electra_board::place::{Placement, Rect};

/// A component instance: a footprint (by library index), per-pad net assignment, a placement, and
/// an optional association to the IC it decouples.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Component {
    /// Index into the footprint library.
    pub fp: usize,
    /// Per-pad nets, aligned to the footprint's `pads` (`None` = unconnected).
    pub nets: Vec<Option<NetId>>,
    /// Reference designator (e.g. `"U1"`), for emit/debug.
    pub refdes: String,
    /// Current placement.
    pub placement: Placement,
    /// For a decoupling cap: the component index of the IC it bypasses.
    pub assoc_ic: Option<usize>,
    /// Fixed-position: the placer must not move or rotate this instance. Used for inter-tile mating
    /// connectors that must sit at an identical board position on every stacked tile so they mate.
    pub locked: bool,
    /// LV↔HV isolation domain — drives the placement `t.isolation_drift` term so LV components
    /// stay on the axis-min side of [`crate::place::energy::PlaceConfig::isolation_axis`] and HV on
    /// the axis-max side. Default [`IsolationDomain::Lv`] (preserved by struct-update sites that
    /// use `..Component::default()`); opt in for HV parts via [`Self::with_isolation_domain`].
    pub isolation_domain: IsolationDomain,
}

/// Component-to-component assembly clearance violation.
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentClearanceViolation {
    /// First reference designator.
    pub first: String,
    /// Second reference designator.
    pub second: String,
    /// Overlap area of the clearance-inflated courtyards, in square millimetres.
    pub overlap_mm2: f64,
}

/// Find component pairs whose courtyards violate the required assembly clearance.
#[must_use]
pub fn component_clearance_violations(
    comps: &[Component],
    lib: &[FootprintDef],
    clearance: Nm,
) -> Vec<ComponentClearanceViolation> {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::place::component_clearance_violations(&e_comps, &e_lib, clearance)
        .into_iter()
        .map(|v| ComponentClearanceViolation {
            first: v.first,
            second: v.second,
            overlap_mm2: v.overlap.into_base() * 1.0e6,
        })
        .collect()
}

impl Component {
    /// Convert this component instance into [`electra_board::place::Component`].
    #[must_use]
    pub(crate) fn to_electra(&self) -> electra_board::place::Component {
        electra_board::place::Component {
            fp: self.fp,
            nets: self.nets.clone(),
            refdes: self.refdes.clone(),
            placement: self.placement,
            assoc_ic: self.assoc_ic,
            locked: self.locked,
            isolation_domain: self.isolation_domain,
        }
    }

    /// Absolute position of pad `k` under the current placement.
    #[must_use]
    pub fn pad_pos(&self, lib: &[FootprintDef], k: usize) -> Point {
        let off = self.placement.rot.apply(lib[self.fp].pads[k].offset);
        Point::new(self.placement.pos.x + off.x, self.placement.pos.y + off.y)
    }

    /// Iterate `(absolute position, layers, net)` for every pad.
    pub fn placed_pads<'a>(
        &'a self,
        lib: &'a [FootprintDef],
    ) -> impl Iterator<Item = (Point, &'a [LayerId], Option<NetId>)> + 'a {
        let fp = &lib[self.fp];
        fp.pads
            .iter()
            .enumerate()
            .map(move |(k, pad)| (self.pad_pos(lib, k), pad.layers.as_slice(), self.nets[k]))
    }

    /// Courtyard rectangle under the current placement.
    #[must_use]
    pub fn courtyard(&self, lib: &[FootprintDef]) -> Rect {
        let (w, h) = self.placement.rot.apply_size(lib[self.fp].courtyard);
        let hw = Nm(w.0 / 2);
        let hh = Nm(h.0 / 2);
        Rect {
            min: Point::new(self.placement.pos.x - hw, self.placement.pos.y - hh),
            max: Point::new(self.placement.pos.x + hw, self.placement.pos.y + hh),
        }
    }

    /// Builder: tag this component as an HV-side part. Used by examples and tests to opt into
    /// the isolation-barrier placer (`t.isolation_drift`). Default is LV; an HV tag park the
    /// component on the axis-max side of [`crate::place::energy::PlaceConfig::isolation_axis`].
    #[must_use]
    pub fn with_isolation_domain(mut self, domain: IsolationDomain) -> Self {
        self.isolation_domain = domain;
        self
    }
}
