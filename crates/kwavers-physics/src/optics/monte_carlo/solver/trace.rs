//! Adapt Kwavers source, grid and energy tallies to Hyperion packet transport.
use super::{
    tally::{atomic_add, Fields},
    MonteCarloSolver,
};
use crate::optics::monte_carlo::SimulationConfig;
use crate::optics::monte_carlo::UniformAdapter;
use aequitas::systems::si::quantities::{Dimensionless, Length};

use hyperion_photon_mc::{
    photon::Photon,
    transport::{
        Boundary, Cell, End, Estimator, Grid, Material, Medium, PreparedGrid, TraceLimits,
    },
};
use rand::Rng;
use std::sync::atomic::AtomicU64;

// Both versions store reciprocal length in inverse metres. Keep both sides
// dimensioned so that an unrelated material quantity cannot cross this seam.
fn attenuation(
    value: aequitas::systems::si::quantities::ReciprocalLength,
) -> aequitas::systems::si::quantities::ReciprocalLength {
    aequitas::systems::si::quantities::ReciprocalLength::from_base(value.into_base())
}

struct Tissue<'a> {
    solver: &'a MonteCarloSolver,
    reflect: bool,
}
impl Medium for Tissue<'_> {
    fn material(&self, [i, j, k]: Cell) -> Option<Material> {
        let p = self.solver.optical_map.get_properties(i, j, k)?;
        Some(Material {
            absorption: attenuation(*p.optical_coefficients().absorption().quantity()),
            extinction: attenuation(
                p.optical_coefficients()
                    .total_attenuation()
                    .expect("validated material")
                    .into_quantity(),
            ),
            anisotropy: Dimensionless::from_base(p.anisotropy()),
            index: Dimensionless::from_base(p.refractive_index()),
        })
    }
    fn exterior(&self, _: Cell, next: Option<Cell>, axis: usize, positive: bool) -> Boundary {
        if next.is_some() {
            Boundary::Open
        } else if axis == 2 && !positive {
            Boundary::Dielectric(Dimensionless::from_base(1.))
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
            spacing: [self.grid.dx, self.grid.dy, self.grid.dz].map(Length::from_base),
        }
    }
    pub(super) fn trace_photon<R: Rng>(
        &self,
        grid: &PreparedGrid,
        photon: Photon,
        config: &SimulationConfig,
        fields: &mut Fields<'_>,
        reflected: &AtomicU64,
        rng: &mut R,
    ) {
        let mode = Estimator::Weighted {
            threshold: Dimensionless::from_base(config.russian_roulette_threshold),
            survival: Dimensionless::from_base(config.russian_roulette_survival),
        };
        let medium = Tissue {
            solver: self,
            reflect: config.boundary_reflection,
        };
        if let End::Escaped {
            axis: 2,
            positive: false,
            weight,
        } = grid
            .try_trace(
                photon,
                &medium,
                fields,
                mode,
                TraceLimits {
                    collisions: config.max_steps,
                    faces: config.max_steps.saturating_mul(fields.shape.iter().sum()),
                },
                &mut UniformAdapter(rng),
            )
            .expect("valid optical transport")
        {
            atomic_add(reflected, weight.into_base());
        }
    }
}

#[test]
fn attenuation_preserves_inverse_metres_exactly() {
    use aequitas::systems::si::quantities::ReciprocalLength;
    for value in [0.0_f64, 0.03125, 12_345.678_9] {
        let converted = attenuation(ReciprocalLength::from_base(value));
        assert_eq!(converted.into_base().to_bits(), value.to_bits());
    }
}
