//! The negotiated-congestion routing loop (PathFinder), delegating to [`electra_board::route`].

pub use electra_board::route::{
    NetRoute, NetTerminals, PadObstacle, PathFinderParams, RouteOutcome,
};

use crate::cost::RoutingCost;
use crate::route::grid::Grid;

/// The router: owns the grid resource model and the (physics-guided) cost.
pub struct Router<C: RoutingCost>(pub(crate) electra_board::route::Router<C>);

impl<C: RoutingCost> Router<C> {
    /// Build a router over a grid with a cost model and the default schedule.
    pub fn new(grid: Grid, cost: C) -> Self {
        Self(electra_board::route::Router::new(grid, cost))
    }

    /// Override the negotiation schedule.
    #[must_use]
    pub fn with_params(self, params: PathFinderParams) -> Self {
        Self(self.0.with_params(params))
    }

    /// Borrow the underlying grid mutably (for blocking foreign keepouts before routing).
    pub fn grid_mut(&mut self) -> &mut Grid {
        self.0.grid_mut()
    }

    /// Borrow the underlying grid (e.g. to read the congestion field back for co-optimization).
    pub fn grid(&self) -> &Grid {
        self.0.grid()
    }

    /// Route all nets to convergence (legal) or `max_iter`. Foreign pads are hard keepouts per net.
    pub fn route(&mut self, nets: &[NetTerminals]) -> RouteOutcome {
        self.0.route(nets)
    }

    /// Like [`Router::route`], but each net additionally avoids the clearance **halo** of every
    /// foreign pad ([`PadObstacle`]).
    pub fn route_with_obstacles(
        &mut self,
        nets: &[NetTerminals],
        obstacles: &[PadObstacle],
    ) -> RouteOutcome {
        self.0.route_with_obstacles(nets, obstacles)
    }
}
