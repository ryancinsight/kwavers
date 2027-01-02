//! Parallel Monte Carlo launch and result assembly.

use super::{tally::LocalTally, MonteCarloSolver};
use aequitas::systems::si::quantities::Dimensionless;
use anyhow::Result;
use moirai_parallel::{map_collect_index_with, Adaptive};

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
        let total_voxels = total_voxels(&self.grid)?;
        if num_photons == 0 {
            return Ok(MCResult {
                dimensions: GridDimensions::from_grid(&self.grid),
                absorbed_energy: vec![0.0; total_voxels],
                fluence: vec![0.0; total_voxels],
                num_photons: 0,
                diffuse_reflectance: 0.0,
            });
        }

        let lanes = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let chunk_size = (num_photons / lanes).max(1000);
        let chunk_count = num_photons.div_ceil(chunk_size);

        let run_chunk = |chunk_idx: usize| {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(num_photons);
            let mut rng = rand::thread_rng();
            let mut tally = LocalTally::new(shape, total_voxels);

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
                self.trace_photon(&grid, photon, config, &mut tally, &mut rng);
            }
            tally
        };

        let mut merged = if chunk_count == 1 {
            run_chunk(0)
        } else {
            let mut tallies = map_collect_index_with::<Adaptive, _, _>(chunk_count, run_chunk);
            let mut head = tallies.remove(0);
            for tally in &tallies {
                head.merge_from(tally);
            }
            head
        };

        let voxel_volume = self.grid.dx * self.grid.dy * self.grid.dz;
        let inv_voxel_volume = if voxel_volume > 0.0 {
            1.0 / voxel_volume
        } else {
            1.0
        };
        merged.scale_in_place(inv_voxel_volume);
        let diffuse_reflectance = merged.reflected_weight / num_photons as f64;

        Ok(MCResult {
            dimensions: GridDimensions::from_grid(&self.grid),
            absorbed_energy: merged.absorbed,
            fluence: merged.fluence,
            num_photons,
            diffuse_reflectance,
        })
    }
}

fn total_voxels(grid: &Grid3D) -> Result<usize> {
    grid.nx
        .checked_mul(grid.ny)
        .and_then(|xy| xy.checked_mul(grid.nz))
        .ok_or_else(|| anyhow::anyhow!("grid voxel count overflows usize"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_medium::optical_map::OpticalPropertyMap;
    use kwavers_medium::properties::OpticalPropertyData;

    fn test_solver(nx: usize, ny: usize, nz: usize) -> MonteCarloSolver {
        let dv = 0.001_f64;
        let grid = Grid3D::new(nx, ny, nz, dv, dv, dv).expect("grid");
        let dims = GridDimensions::new(nx, ny, nz, dv, dv, dv);
        let props = OpticalPropertyData::new(50.0, 200.0, 0.9, 1.0).expect("props");
        let map = OpticalPropertyMap::homogeneous(&props, dims);
        MonteCarloSolver::new(grid, map)
    }

    #[test]
    fn simulate_zero_photons_returns_zero_reflectance_without_nan() {
        let solver = test_solver(4, 4, 4);
        let source = PhotonSource::pencil_beam([0.002, 0.002, 0.0005], [0.0, 0.0, 1.0]);
        let config = SimulationConfig::default().num_photons(0).max_steps(100);
        let result = solver.simulate(&source, &config).expect("zero photons");
        assert_eq!(result.num_photons, 0);
        assert_eq!(result.diffuse_reflectance, 0.0);
        assert!(!result.diffuse_reflectance.is_nan());
        assert_eq!(result.absorbed_energy.len(), 64);
        assert_eq!(result.fluence.len(), 64);
        assert!(result.absorbed_energy.iter().all(|&v| v == 0.0));
        assert!(result.fluence.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn total_voxels_rejects_overflow() {
        let mut grid = Grid3D::new(2, 2, 2, 0.001, 0.001, 0.001).expect("grid");
        grid.nx = usize::MAX;
        grid.ny = 2;
        grid.nz = 2;
        assert!(total_voxels(&grid).is_err());
    }

    #[test]
    fn simulate_multi_chunk_tallies_are_finite_and_non_negative() {
        let solver = test_solver(8, 8, 12);
        let source = PhotonSource::pencil_beam([0.004, 0.004, 0.0005], [0.0, 0.0, 1.0]);
        let config = SimulationConfig::default()
            .num_photons(3_000)
            .max_steps(500);
        let result = solver.simulate(&source, &config).expect("multi-chunk");
        assert_eq!(result.num_photons, 3_000);
        assert!(result.diffuse_reflectance.is_finite());
        assert!(result.diffuse_reflectance >= 0.0);
        assert!(result
            .absorbed_energy
            .iter()
            .all(|&v| v.is_finite() && v >= 0.0));
        assert!(result.fluence.iter().all(|&v| v.is_finite() && v >= 0.0));
        assert!(result.total_absorbed_energy() > 0.0);
    }
}
