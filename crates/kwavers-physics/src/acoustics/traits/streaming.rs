use crate::acoustics::traits::PhysicsModel;
use aequitas::systems::si::quantities::Time;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use leto::Array3;

/// Trait for acoustic streaming models.
///
/// Implementors of this trait simulate the fluid motion induced by acoustic waves.
pub trait StreamingModelTrait: PhysicsModel {
    /// Advances the streaming velocity field by a single time step `dt`.
    ///
    /// # Arguments
    ///
    /// * `mean_square_pressure` - Cycle-averaged mean-square pressure
    ///   field `⟨p²⟩` in Pa² (Hamilton & Blackstock 1998, eq. 2.27).
    ///   This is **not** an instantaneous pressure field: callers must
    ///   average `p²` over an acoustic cycle before calling (for a
    ///   sinusoid of peak amplitude `P`, `⟨p²⟩ = P²/2`).
    /// * `grid` - Simulation grid.
    /// * `medium` - Medium properties.
    /// * `dt` - Time step.
    ///
    /// # Errors
    /// Returns an error when the requested update is invalid.
    fn update_velocity(
        &mut self,
        mean_square_pressure: &Array3<f64>,
        grid: &Grid,
        medium: &dyn Medium,
        dt: Time<f64>,
    ) -> KwaversResult<()>;

    /// Returns a reference to the 3D array of the streaming velocity field (m/s).
    fn velocity(&self) -> &Array3<f64>;
}
