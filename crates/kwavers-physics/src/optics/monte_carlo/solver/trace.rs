//! Adapt Kwavers source, grid and energy tallies to Hyperion packet transport.
use super::{
    tally::{atomic_add, Fields},
    MonteCarloSolver,
};
use crate::optics::monte_carlo::SimulationConfig;
use aequitas::systems::si::units::PerMeter;
use hyperion_photon_mc::{
    photon::Photon,
    transport::{trace, Boundary, Cell, End, Estimator, Grid, Material, Medium},
};
use rand::Rng;
use std::sync::atomic::AtomicU64;

struct Tissue<'a> {
    solver: &'a MonteCarloSolver,
    reflect: bool,
}
impl Medium for Tissue<'_> {
    fn material(&self, [i, j, k]: Cell) -> Option<Material> {
        let p = self.solver.optical_map.get_properties(i, j, k)?;
        Some(Material {
            absorption: p.absorption_coefficient(),
            extinction: p
                .optical_coefficients()
                .total_attenuation()
                .expect("validated material")
                .in_unit::<PerMeter>(),
            anisotropy: p.anisotropy(),
            index: p.refractive_index(),
        })
    }
    fn exterior(&self, _: Cell, next: Option<Cell>, axis: usize, positive: bool) -> Boundary {
        if next.is_some() {
            Boundary::Open
        } else if axis == 2 && !positive {
            Boundary::Dielectric(1.)
        } else if self.reflect {
            Boundary::Mirror
        } else {
            Boundary::Open
        }
    }
}
impl MonteCarloSolver {
    pub(crate) fn transport_grid(&self) -> Grid {
        Grid {
            shape: [self.grid.nx, self.grid.ny, self.grid.nz],
            spacing: [self.grid.dx, self.grid.dy, self.grid.dz],
        }
    }
    pub(super) fn trace_photon<R: Rng>(
        &self,
        photon: Photon,
        config: &SimulationConfig,
        absorbed: &[AtomicU64],
        fluence: &[AtomicU64],
        reflected: &AtomicU64,
        rng: &mut R,
    ) {
        let grid = self.transport_grid();
        let mut fields = Fields {
            shape: grid.shape,
            absorbed,
            fluence,
        };
        let mode = Estimator::Weighted {
            threshold: config.russian_roulette_threshold,
            survival: config.russian_roulette_survival,
        };
        let medium = Tissue {
            solver: self,
            reflect: config.boundary_reflection,
        };
        if let End::Escaped {
            axis: 2,
            positive: false,
            weight,
        } = trace(
            grid,
            photon,
            &medium,
            &mut fields,
            mode,
            [
                config.max_steps,
                config.max_steps.saturating_mul(grid.shape.iter().sum()),
            ],
            rng,
        ) {
            atomic_add(reflected, weight);
        }
    }
}
