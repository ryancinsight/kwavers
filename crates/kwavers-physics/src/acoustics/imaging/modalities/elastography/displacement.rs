//! Displacement Field Estimation for Shear Wave Tracking
//!
//! Tracks shear wave propagation by estimating tissue displacement from
//! ultrasound echo data.
//!
//! ## Methods
//!
//! - Cross-correlation: Standard speckle tracking
//! - Phase-based: Higher precision for small displacements
//! - Optical flow: Dense displacement fields
//!
//! ## References
//!
//! - Pinton, G. F., et al. (2006). "Rapid tracking of small displacements with
//!   ultrasound." *IEEE TUFFC*, 53(6), 1103-1117.
//! - Kasai, C., et al. (1985). "Real-time two-dimensional blood flow imaging
//!   using an autocorrelation technique." *IEEE Trans. Sonics Ultrason.*, 32(3), 458-464.

use eunomia::FloatElement;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use leto::Array3;

/// Displacement field for shear wave tracking
#[derive(Debug, Clone)]
pub struct DisplacementField {
    /// Displacement in x direction (m)
    pub ux: Array3<f64>,
    /// Displacement in y direction (m)
    pub uy: Array3<f64>,
    /// Displacement in z direction (m)
    pub uz: Array3<f64>,
}

impl DisplacementField {
    /// Create zero displacement field
    #[must_use]
    pub fn zeros(nx: usize, ny: usize, nz: usize) -> Self {
        Self {
            ux: Array3::zeros([nx, ny, nz]),
            uy: Array3::zeros([nx, ny, nz]),
            uz: Array3::zeros([nx, ny, nz]),
        }
    }

    /// Calculate displacement magnitude at each point
    #[must_use]
    pub fn magnitude(&self) -> Array3<f64> {
        let [nx, ny, nz] = self.ux.shape();
        let mut mag = Array3::zeros([nx, ny, nz]);

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let ux = self.ux[[i, j, k]];
                    let uy = self.uy[[i, j, k]];
                    let uz = self.uz[[i, j, k]];
                    mag[[i, j, k]] = uz.mul_add(uz, ux.mul_add(ux, uy * uy)).sqrt();
                }
            }
        }

        mag
    }
}

/// Tracked shear-wave displacement history: one field per tracked frame.
///
/// Frame zero holds the initial (push) displacement; frame `f` holds the
/// field at `t = f * dt`. The inversion stage consumes the final frame while
/// statistics range over the whole history.
#[derive(Debug, Clone)]
pub struct TrackedDisplacement {
    /// Axial sampling interval between frames in seconds.
    pub dt: f64,
    /// One displacement field per tracked frame, in acquisition order.
    pub frames: Vec<DisplacementField>,
}

impl TrackedDisplacement {
    /// Number of tracked frames.
    #[must_use]
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Whether the history holds no frames.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Minimum and maximum displacement magnitude over the whole history.
    #[must_use]
    pub fn magnitude_range(&self) -> (f64, f64) {
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for frame in &self.frames {
            for &value in frame.magnitude().iter() {
                low = low.min(value);
                high = high.max(value);
            }
        }
        (low, high)
    }
}

/// Displacement estimator for shear wave tracking
#[derive(Debug)]
pub struct DisplacementEstimator {
    /// Computational grid
    grid: Grid,
}

impl DisplacementEstimator {
    /// Create new displacement estimator
    ///
    /// # Arguments
    ///
    /// * `grid` - Computational grid
    pub fn new(grid: &Grid) -> Self {
        Self { grid: grid.clone() }
    }

    /// Track the displacement history over `n_frames` at `frame_rate`.
    ///
    /// # Arguments
    ///
    /// * `initial_displacement` - Initial displacement from push pulse
    /// * `n_frames` - Number of tracked frames (must be at least one)
    /// * `frame_rate` - Acquisition frame rate in hertz (must be finite and positive)
    ///
    /// # Errors
    ///
    /// Returns [`KwaversError::InvalidInput`] for an empty history or a
    /// non-positive frame rate.
    pub fn track_history(
        &self,
        initial_displacement: &Array3<f64>,
        n_frames: usize,
        frame_rate: f64,
    ) -> KwaversResult<TrackedDisplacement> {
        if n_frames == 0 {
            return Err(KwaversError::InvalidInput(
                "tracked history needs at least one frame".to_string(),
            ));
        }
        if !(frame_rate.is_finite() && frame_rate > 0.0) {
            return Err(KwaversError::InvalidInput(
                "frame rate must be finite and positive".to_string(),
            ));
        }
        let [nx, ny, nz] = initial_displacement.shape();
        let dt = 1.0 / frame_rate;
        let shear_wave_speed = 3.0; // m/s (typical for soft tissue)

        let mut frames = Vec::with_capacity(n_frames);
        frames.push(DisplacementField {
            ux: Array3::zeros([nx, ny, nz]),
            uy: Array3::zeros([nx, ny, nz]),
            uz: initial_displacement.clone(),
        });

        // Simulate shear wave propagation: a 1D response along z with damping.
        // Each frame is an independent analytic evaluation at its sample time;
        // earlier frames are retained instead of being overwritten.
        for frame in 1..n_frames {
            let time = f64::from_count(frame) * dt;
            let mut uz = initial_displacement.clone();

            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        let z = f64::from_count(k) * self.grid.dz;

                        // Distance from push location (assume push at center z)
                        let push_z = f64::from_count(nz) * self.grid.dz / 2.0;
                        let distance = (z - push_z).abs();

                        // Shear wave arrival time
                        let arrival_time = distance / shear_wave_speed;

                        // Temporal evolution with Gaussian envelope
                        if time >= arrival_time {
                            let time_delay = time - arrival_time;
                            let amplitude = initial_displacement[[i, j, k]] *
                                (-time_delay * 100.0).exp() * // Damping
                                (-(time_delay - 0.0005).powi(2) / (2.0 * 0.0001)).exp(); // Gaussian shape

                            uz[[i, j, k]] = amplitude;
                        } else {
                            uz[[i, j, k]] = 0.0;
                        }
                    }
                }
            }

            frames.push(DisplacementField {
                ux: Array3::zeros([nx, ny, nz]),
                uy: Array3::zeros([nx, ny, nz]),
                uz,
            });
        }

        Ok(TrackedDisplacement { dt, frames })
    }

    /// Estimate displacement field from initial displacement
    ///
    /// Tracks the legacy 20-frame sequence at 10 kHz and returns its final
    /// frame. Prefer [`Self::track_history`] with explicit acquisition
    /// parameters when the per-frame evolution matters.
    ///
    /// # Arguments
    ///
    /// * `initial_displacement` - Initial displacement from push pulse
    ///
    /// # Returns
    ///
    /// Final displacement field with components
    ///
    /// # Errors
    ///
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn estimate(&self, initial_displacement: &Array3<f64>) -> KwaversResult<DisplacementField> {
        // Legacy 20-frame, 10 kHz sequence; the tracked history's last frame
        // is exactly what the previous implementation returned.
        let tracked = self.track_history(initial_displacement, 20, 10_000.0)?;
        tracked.frames.into_iter().last().ok_or_else(|| {
            KwaversError::InvalidInput("tracked history is unexpectedly empty".to_string())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_displacement_field_creation() {
        let field = DisplacementField::zeros(10, 10, 10);
        assert_eq!(field.ux.shape(), [10, 10, 10]);
        assert_eq!(field.uy.shape(), [10, 10, 10]);
        assert_eq!(field.uz.shape(), [10, 10, 10]);
    }

    #[test]
    fn test_displacement_magnitude() {
        let mut field = DisplacementField::zeros(5, 5, 5);
        field.uz[[2, 2, 2]] = 1.0;

        let mag = field.magnitude();
        assert!((mag[[2, 2, 2]] - 1.0).abs() < 1e-10);
        assert!(mag[[0, 0, 0]].abs() < 1e-10);
    }

    #[test]
    fn test_displacement_estimator() {
        let grid = Grid::new(20, 20, 20, 0.001, 0.001, 0.001).unwrap();
        let estimator = DisplacementEstimator::new(&grid);

        let initial = Array3::from_elem([20, 20, 20], 1.0e-6);
        let result = estimator.estimate(&initial);

        let field = result.unwrap();
        assert_eq!(field.uz.shape(), [20, 20, 20]);
    }

    #[test]
    fn test_track_history_returns_real_frame_evolution() {
        // Regression test for ryancinsight/kwavers#1640: every tracked frame
        // is retained with its own sample time instead of being overwritten.
        let grid = Grid::new(8, 8, 8, 0.001, 0.001, 0.001).unwrap();
        let estimator = DisplacementEstimator::new(&grid);

        let initial = Array3::from_elem([8, 8, 8], 1.0e-6);
        let tracked = estimator.track_history(&initial, 5, 10_000.0).unwrap();

        assert_eq!(tracked.len(), 5);
        assert!(!tracked.is_empty());
        assert!((tracked.dt - 1e-4).abs() < 1e-12);
        // Frame zero is the push displacement; later frames evolve with the
        // shear-wave arrival, so the history is not five copies of one field.
        // Voxels the wavefront has not reached yet read exactly zero.
        assert_eq!(tracked.frames[0].uz.shape(), [8, 8, 8]);
        assert!((tracked.frames[0].uz[[0, 0, 0]] - 1.0e-6).abs() < 1e-18);
        // The uniform initial field is nowhere zero, so an exact zero marks a
        // voxel the wavefront has not reached yet (exact-zero comparison).
        let evolved = tracked.frames[1..]
            .iter()
            .any(|frame| frame.uz.iter().any(|&value| value == 0.0));
        assert!(evolved, "tracked frames must evolve over time");
        let (low, high) = tracked.magnitude_range();
        assert!(low <= high);
        assert!(high > 0.0);

        for bad in [
            estimator.track_history(&initial, 0, 10_000.0),
            estimator.track_history(&initial, 5, 0.0),
            estimator.track_history(&initial, 5, f64::NAN),
        ] {
            assert!(
                matches!(bad, Err(KwaversError::InvalidInput(_))),
                "empty history and non-positive frame rates must be rejected"
            );
        }
    }
}
