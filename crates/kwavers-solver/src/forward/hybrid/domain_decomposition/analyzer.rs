//! Domain analysis for optimal solver selection

use crate::forward::hybrid::adaptive_selection::metrics::relative_contrast;
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use leto::Array3;

/// Analyzes domain characteristics for solver selection
#[derive(Debug)]
pub struct DomainAnalyzer {}

impl DomainAnalyzer {
    /// Create a new domain analyzer
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }

    /// Analyze the domain and compute quality metrics
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn analyze(
        &self,
        grid: &Grid,
        medium: &dyn Medium,
    ) -> KwaversResult<DomainDecompQualityMetrics> {
        let metrics = DomainDecompQualityMetrics {
            homogeneity: compute_homogeneity(grid, medium)?,
            smoothness: compute_smoothness(grid, medium)?,
            spectral_content: estimate_spectral_content(grid)?,
        };
        Ok(metrics)
    }
}

/// Compute the local homogeneity of the medium.
///
/// `h = 1 − J`, where `J` is the largest symmetric relative jump
/// `|a − b| / max(|a|, |b|)` of density or sound speed between a voxel and
/// its six face neighbours. A uniform medium gives exactly `h = 1` (no
/// round-off from a summed global mean), and an internally uniform layer is
/// homogeneous away from its faces, so only blocks that contain an interface
/// lose homogeneity (#1422). A material jump is where a global spectral
/// derivative suffers Gibbs oscillations and loses spectral convergence
/// (Gottlieb & Shu 1997, SIAM Rev. 39(4):644–668), which is why such
/// blocks are steered away from PSTD.
/// # Errors
/// - Returns [`KwaversError::Validation`] if the density or sound-speed
///   array does not match the grid shape.
fn compute_homogeneity(grid: &Grid, medium: &dyn Medium) -> KwaversResult<Array3<f64>> {
    let shape = [grid.nx, grid.ny, grid.nz];
    let density = medium.density_array();
    let sound_speed = medium.sound_speed_array();
    for (name, actual) in [
        ("density", density.shape()),
        ("sound_speed", sound_speed.shape()),
    ] {
        if actual != shape {
            return Err(KwaversError::Validation(
                ValidationError::DimensionMismatch {
                    expected: format!("{name} {shape:?}"),
                    actual: format!("{name} {actual:?}"),
                },
            ));
        }
    }

    let mut homogeneity = grid.array_fill(1.0);
    for ([i, j, k], h) in homogeneity.indexed_iter_mut()? {
        let mut jump = 0.0f64;
        for (axis, n) in shape.iter().enumerate() {
            let here = [i, j, k][axis];
            for neighbour in [here.checked_sub(1), Some(here + 1).filter(|&v| v < *n)]
                .into_iter()
                .flatten()
            {
                let mut idx = [i, j, k];
                idx[axis] = neighbour;
                jump = jump
                    .max(relative_contrast(density[idx], density[[i, j, k]]))
                    .max(relative_contrast(sound_speed[idx], sound_speed[[i, j, k]]));
            }
        }
        *h = 1.0 - jump;
    }

    Ok(homogeneity)
}

/// Compute smoothness metric for the field.
///
/// Returns constant 0.5 as a neutral smoothness estimate. Actual gradient computation would
/// require field data which is not available at setup time. The hybrid solver adapts dynamically
/// during simulation based on discontinuity detection.
/// # Errors
/// - Returns [`Err`] if an internal constraint is violated.
fn compute_smoothness(grid: &Grid, _medium: &dyn Medium) -> KwaversResult<Array3<f64>> {
    Ok(grid.array_fill(0.5))
}

/// Estimate spectral content.
///
/// Returns constant 0.5 as a neutral frequency content estimate. Actual spectral analysis requires
/// field data available during runtime. The hybrid solver uses discontinuity detection for
/// adaptive method selection.
/// # Errors
/// - Returns [`Err`] if an internal constraint is violated.
fn estimate_spectral_content(grid: &Grid) -> KwaversResult<Array3<f64>> {
    Ok(grid.array_fill(0.5))
}

impl Default for DomainAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

/// Quality metrics for domain characterization
#[derive(Debug)]
pub struct DomainDecompQualityMetrics {
    /// Local homogeneity map `1 − max neighbour ρ/c jump`
    /// (0=heterogeneous, 1=homogeneous)
    pub homogeneity: Array3<f64>,
    /// Smoothness map (0=discontinuous, 1=smooth)
    pub smoothness: Array3<f64>,
    /// Spectral content map (0=low frequency, 1=high frequency)
    pub spectral_content: Array3<f64>,
}
