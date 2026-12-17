//! Domain partitioning algorithms

use super::analyzer::DomainDecompQualityMetrics;
use super::region::{DomainRegion, DomainType};
use crate::hybrid::config::HybridDecompositionStrategy;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;

/// Rounding allowance for comparing a block score with a threshold: a few
/// ulps of the three-term weighted sum of values in `[0, 1]`.
const SCORE_ROUNDING: f64 = 1.0e-12;

/// Partitions domain into regions for different solvers
#[derive(Debug)]
pub struct DomainPartitioner {
    /// Minimum region size to avoid excessive fragmentation
    min_region_size: usize,
    /// Score threshold for PSTD selection
    pstd_threshold: f64,
    /// Score threshold for FDTD selection
    fdtd_threshold: f64,
}

impl DomainPartitioner {
    /// Create a new domain partitioner
    #[must_use]
    pub fn new() -> Self {
        Self {
            min_region_size: 8,  // Minimum 8x8x8 region
            pstd_threshold: 0.7, // High homogeneity/smoothness for PSTD
            fdtd_threshold: 0.3, // Low homogeneity/smoothness for FDTD
        }
    }

    /// Partition the domain based on quality metrics and strategy
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn partition(
        &self,
        grid: &Grid,
        metrics: &DomainDecompQualityMetrics,
        strategy: HybridDecompositionStrategy,
    ) -> KwaversResult<Vec<DomainRegion>> {
        if let HybridDecompositionStrategy::UserDefined(regions) = strategy {
            return Ok(regions);
        }

        let mut regions = Vec::new();

        // Simple partitioning: divide into uniform blocks and classify each
        // In production, use adaptive partitioning algorithms
        let block_size = 32.max(self.min_region_size);

        for i in (0..grid.nx).step_by(block_size) {
            for j in (0..grid.ny).step_by(block_size) {
                for k in (0..grid.nz).step_by(block_size) {
                    let start = (i, j, k);
                    let end = (
                        (i + block_size).min(grid.nx),
                        (j + block_size).min(grid.ny),
                        (k + block_size).min(grid.nz),
                    );

                    let score = Self::compute_region_score(start, end, metrics);
                    let domain_type = self.classify_region(score);

                    regions.push(DomainRegion::new(start, end, domain_type, score));
                }
            }
        }

        Ok(regions)
    }

    /// Compute quality score for a region.
    ///
    /// `0.2·mean(spectral) + 0.4·min(h) + 0.4·mean(smoothness)`: the block's
    /// homogeneity is its *least* homogeneous voxel, so one material
    /// interface marks the whole block instead of being averaged away
    /// (#1422).
    fn compute_region_score(
        start: (usize, usize, usize),
        end: (usize, usize, usize),
        metrics: &DomainDecompQualityMetrics,
    ) -> f64 {
        let [nx, ny, nz] = metrics.homogeneity.shape();
        let mut spectral = 0.0;
        let mut smoothness = 0.0;
        let mut homogeneity = f64::INFINITY;
        let mut count = 0u32;

        for i in start.0..end.0.min(nx) {
            for j in start.1..end.1.min(ny) {
                for k in start.2..end.2.min(nz) {
                    spectral += metrics.spectral_content[[i, j, k]];
                    smoothness += metrics.smoothness[[i, j, k]];
                    homogeneity = homogeneity.min(metrics.homogeneity[[i, j, k]]);
                    count += 1;
                }
            }
        }

        if count == 0 {
            return 0.5;
        }
        let n = f64::from(count);
        (spectral / n).mul_add(0.2, homogeneity.mul_add(0.4, smoothness / n * 0.4))
    }

    /// Classify region based on score.
    ///
    /// The thresholds are compared with a [`SCORE_ROUNDING`] allowance so
    /// that a block lying exactly on a threshold (a uniform block scores
    /// exactly 0.7 in exact arithmetic) is not decided by the rounding of
    /// the weighted sum.
    fn classify_region(&self, score: f64) -> DomainType {
        if score >= self.pstd_threshold - SCORE_ROUNDING {
            DomainType::PSTD
        } else if score <= self.fdtd_threshold + SCORE_ROUNDING {
            DomainType::FDTD
        } else {
            DomainType::Hybrid
        }
    }
}

impl Default for DomainPartitioner {
    fn default() -> Self {
        Self::new()
    }
}
