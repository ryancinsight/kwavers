//! `RoutingCost` trait bridge for [`PhysicsCost`].

use crate::board::{LayerId, NetClassKind};
use crate::geom::Point;

use super::physics::PhysicsCost;
use super::routing_cost::RoutingCost;

impl RoutingCost for PhysicsCost {
    fn node_base(&self, p: Point, layer: LayerId, class: NetClassKind) -> f64 {
        self.0.node_base(p, layer, class)
    }

    fn via_cost(&self, class: NetClassKind) -> f64 {
        self.0.via_cost(class)
    }
}
