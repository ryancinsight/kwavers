//! Physics-guided base cost model, delegating to [`electra_board::cost::PhysicsCost`].

use std::ops::{Deref, DerefMut};

use crate::board::Board;
use crate::geom::GridSpec;
use crate::rules::{CreepageRule, DesignRules};

/// High-speed routing via-cost multiplier relative to power/ground.
#[allow(dead_code)]
pub(super) const HIGH_SPEED_VIA_MULTIPLIER: f64 = 2.0;

/// Precomputed per-cell spatial cost field driving the negotiated-congestion router.
#[derive(Debug, Clone)]
pub struct PhysicsCost(pub(crate) electra_board::cost::PhysicsCost);

impl PhysicsCost {
    /// Precompute spatial cost fields for `board` under `rules`, `creepage`, and weights.
    #[must_use]
    pub fn new(
        spec: GridSpec,
        board: &Board,
        rules: &DesignRules,
        creepage: CreepageRule,
        creepage_weight: f64,
        affinity_weight: f64,
    ) -> Self {
        Self(electra_board::cost::PhysicsCost::new(
            spec,
            board,
            &rules.to_electra(),
            creepage,
            creepage_weight,
            affinity_weight,
        ))
    }
}

impl Deref for PhysicsCost {
    type Target = electra_board::cost::PhysicsCost;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for PhysicsCost {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
