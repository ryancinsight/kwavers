//! Parallel Monte Carlo launch and result assembly.

use super::{tally::Fields, MonteCarloSolver};
use aequitas_photon::systems::si::quantities::Dimensionless;
use anyhow::Result;
use moirai_parallel::{for_each_index_with, Adaptive};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::optics::monte_carlo::config::SimulationConfig;
use crate::optics::monte_carlo::interfaces::{fresnel_reflectance, RefractivePair};
use crate::optics::monte_carlo::result::MCResult;
use crate::optics::monte_carlo::source::PhotonSource;
use kwavers_grid::{Grid3D, GridDimensions};

impl MonteCarloSolver {
    /// Run Monte Carlo simulation.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn simulate(&self, source: &PhotonSource, config: &SimulationConfig) -> Result<MCResult> {
        let transport_grid = self.transport_grid();
        let shape = transport_grid.shape;
        let grid = transport_grid.prepare()?;
        let num_photons = config.num_photons;
        let lanes = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let chunk_size = (num_photons / lanes).max(1000);
        let chunk_count = num_photons.div_ceil(chunk_size);
        let total_voxels = total_voxels(&self.grid);
        let absorbed_energy = Arc::new(new_atomic_vec(total_voxels));
        let fluence = Arc::new(new_atomic_vec(total_voxels));
        let reflected_weight = Arc::new(AtomicU64::new(0));

        for_each_index_with::<Adaptive, _>(chunk_count, |chunk_idx| {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(num_photons);
            let mut rng = rand::thread_rng();
            let mut fields = Fields {
                shape,
                absorbed: &absorbed_energy,
                fluence: &fluence,
            };

            for _ in start..end {
                let mut photon = source.launch_photon(&mut rng);
                if let Some(sp) = grid
                    .locate(photon.position)
                    .and_then(|[i, j, k]| self.optical_map.get_properties(i, j, k))
                {
                    let n = sp.refractive_index();
                    if n > 1.0 + 1e-9 {
                        let normal = RefractivePair {
                            incident: Dimensionless::from_base(1.0),
                            transmitted: Dimensionless::from_base(n),
                        };
                        let reflectance =
                            fresnel_reflectance(normal, Dimensionless::from_base(1.0));
                        photon.weight *= 1.0 - reflectance.into_base();
                    }
                }
                self.trace_photon(
                    &grid,
                    photon,
                    config,
                    &mut fields,
                    &reflected_weight,
                    &mut rng,
                );
            }
        });

        let voxel_volume = self.grid.dx * self.grid.dy * self.grid.dz;
        let inv_voxel_volume = if voxel_volume > 0.0 {
            1.0 / voxel_volume
        } else {
            1.0
        };
        let absorbed_energy = collect_atomic_vec_scaled(&absorbed_energy, inv_voxel_volume);
        let fluence = collect_atomic_vec_scaled(&fluence, inv_voxel_volume);
        let reflected = f64::from_bits(reflected_weight.load(Ordering::Relaxed));
        let diffuse_reflectance = reflected / num_photons as f64;

        Ok(MCResult {
            dimensions: GridDimensions::from_grid(&self.grid),
            absorbed_energy,
            fluence,
            num_photons,
            diffuse_reflectance,
        })
    }
}

fn total_voxels(grid: &Grid3D) -> usize {
    grid.nx * grid.ny * grid.nz
}

fn new_atomic_vec(len: usize) -> Vec<AtomicU64> {
    (0..len).map(|_| AtomicU64::new(0)).collect()
}

fn collect_atomic_vec_scaled(values: &[AtomicU64], scale: f64) -> Vec<f64> {
    values
        .iter()
        .map(|value| f64::from_bits(value.load(Ordering::Relaxed)) * scale)
        .collect()
}
