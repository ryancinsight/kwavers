//! Zero-state absorbing layer — the memory-first boundary option
//! (Pinton 2026, arXiv:2612.01936, §5), beside [`crate::cpml`].
//!
//! # The trade this module makes
//!
//! CPML absorbs by carrying auxiliary memory variables: per split
//! field component, per PML cell — the best absorption kwavers has,
//! at the largest boundary state. The zero-state layer carries **no
//! field state at all**: once per step, the pressure and velocity in
//! an `n_bdy`-cell layer are multiplied by a fixed taper profile
//! `≤ 1`. Its entire persistent footprint is one profile vector of
//! length `n_bdy`. It is the boundary to reach for when memory, not
//! reflection floor, is the binding constraint — checkpoint size,
//! GPU residency, or the many-seed sweeps where boundary state is
//! replicated per run.
//!
//! # Tier (a): the sin² taper (this module)
//!
//! The profile is the paper's Eq. (28) family with the absorption
//! strength held at `κ ≡ 1`:
//!
//! ```text
//!   w(q) = sin²( π (q + 1) / (2 n_bdy) ),   q = 0 … n_bdy − 1
//! ```
//!
//! with `q` the cell distance from the face (`w → 1` at the layer's
//! inner edge, so the interior is untouched). Per-cell factors are
//! the product of the per-axis factors. The paper's optimized tier —
//! a `κ` profile fitted per problem by a differentiable twin — is
//! **not** implemented: it needs the twin-based optimization loop,
//! which is out of scope here; tier (a) is the closed-form member of
//! the family.
//!
//! # Measured absorption (Stage 3 replication, Dec 2026)
//!
//! At an equal 20-cell footprint, normal incidence, homogeneous
//! water-like medium, 6 ppw: the replica's sin² sponge measured
//! **−36.1 dB** (pressure) / **−38.6 dB** (energy) round-trip
//! reflection, against **−89.5 dB** for the CPML control in the same
//! harness. The paper's own −22.5 dB sponge figure did not reproduce
//! under the stated protocol (both replica realizations of the
//! sponge beat it; the gap is attributed to protocol details the
//! preprint does not pin down, not to the layer). Read the numbers
//! as: zero-state tier (a) is a ~−36 dB boundary — serviceable for
//! bulk propagation, ~53 dB short of CPML where a low reflection
//! floor matters.

use crate::traits::{BoundaryCondition, BoundaryDirections};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::GridTopology;
use leto::{Array3, ArrayViewMut3};

/// Configuration for [`ZeroStateLayer`].
#[derive(Debug, Clone)]
pub struct ZeroStateConfig {
    /// Layer thickness in cells, applied at every active face.
    pub thickness: usize,
    /// Which faces carry the layer.
    pub directions: BoundaryDirections,
}

impl Default for ZeroStateConfig {
    /// 20 cells on all faces — the footprint at which the Stage 3
    /// absorption numbers above were measured.
    fn default() -> Self {
        Self {
            thickness: 20,
            directions: BoundaryDirections::all(),
        }
    }
}

/// The zero-state absorbing layer: a fixed taper, no field state.
///
/// See the module documentation for the measured absorption and the
/// trade against CPML.
#[derive(Debug, Clone)]
pub struct ZeroStateLayer {
    config: ZeroStateConfig,
    /// `profile[q]` = taper factor at `q` cells from a face,
    /// `q = 0 … thickness − 1`; rises to exactly 1 at the inner edge.
    profile: Vec<f64>,
}

impl ZeroStateLayer {
    /// Build the layer from its configuration.
    ///
    /// # Errors
    /// Rejects a zero thickness.
    pub fn new(config: ZeroStateConfig) -> KwaversResult<Self> {
        if config.thickness == 0 {
            return Err(KwaversError::InvalidInput(
                "zero-state layer requires thickness >= 1".to_owned(),
            ));
        }
        let n = config.thickness;
        let profile = (0..n)
            .map(|q| {
                let s = (std::f64::consts::PI * ((q + 1) as f64) / (2.0 * (n as f64))).sin();
                s * s
            })
            .collect();
        Ok(Self { config, profile })
    }

    /// The taper profile, outermost cell first.
    #[must_use]
    pub fn profile(&self) -> &[f64] {
        &self.profile
    }

    /// Layer thickness in cells.
    #[must_use]
    pub fn thickness(&self) -> usize {
        self.config.thickness
    }

    /// Persistent full-grid field count: **zero**, by construction —
    /// the C4 accounting identity for this boundary. The only
    /// storage is the length-`thickness` profile.
    #[must_use]
    pub fn persistent_field_count(&self) -> usize {
        0
    }

    /// Per-axis factor vector for an axis of length `n`: 1 in the
    /// interior, the taper inside the layer at each active face.
    fn axis_factors(&self, n: usize, low_active: bool, high_active: bool) -> Vec<f64> {
        let t = self.config.thickness.min(n);
        let mut f = vec![1.0f64; n];
        if low_active {
            for (i, slot) in f.iter_mut().take(t).enumerate() {
                *slot = self.profile[i];
            }
        }
        if high_active {
            for q in 0..t {
                let idx = n - 1 - q;
                // Where the two faces' layers overlap (n < 2t), the
                // stronger damping wins.
                f[idx] = f[idx].min(self.profile[q]);
            }
        }
        f
    }
}

impl BoundaryCondition for ZeroStateLayer {
    fn apply_scalar_spatial(
        &mut self,
        mut field: ArrayViewMut3<f64>,
        grid: &dyn GridTopology,
        _time_step: usize,
        _dt: f64,
    ) -> KwaversResult<()> {
        let [nx, ny, nz] = grid.dimensions();
        let d = &self.config.directions;
        let fx = self.axis_factors(nx, d.x_min, d.x_max);
        let fy = self.axis_factors(ny, d.y_min, d.y_max);
        let fz = self.axis_factors(nz, d.z_min, d.z_max);
        // Interior cells have factor exactly 1 on every axis; skip
        // the multiply there by bounding the loops to the union of
        // the slabs. The full triple loop with a factor of 1.0 would
        // be a wasted pass over the volume every step.
        let tx = self.config.thickness.min(nx);
        let ty = self.config.thickness.min(ny);
        let tz = self.config.thickness.min(nz);
        let in_x_slab = |i: usize| i < tx || i >= nx - tx;
        let in_y_slab = |j: usize| j < ty || j >= ny - ty;
        let in_z_slab = |k: usize| k < tz || k >= nz - tz;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    if in_x_slab(i) || in_y_slab(j) || in_z_slab(k) {
                        field[[i, j, k]] *= fx[i] * fy[j] * fz[k];
                    }
                }
            }
        }
        Ok(())
    }

    fn apply_scalar_frequency(
        &mut self,
        _field: &mut Array3<kwavers_math::fft::Complex64>,
        _grid: &dyn GridTopology,
        _time_step: usize,
        _dt: f64,
    ) -> KwaversResult<()> {
        // The taper is a spatial-domain multiply; in the frequency
        // domain it would be a convolution, which no spectral path
        // should ask of this layer. A no-op, matching the periodic
        // boundary's frequency-domain behaviour: spectral solvers
        // do not select this boundary.
        Ok(())
    }

    fn active_directions(&self) -> BoundaryDirections {
        self.config.directions
    }

    fn reset(&mut self) {
        // No state to reset — that is the point of the layer.
    }

    fn is_stateful(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "ZeroStateLayer (sin^2 taper, kappa = 1)"
    }
}

/// Convenience constructor matching the crate's other boundary
/// entry points: a default 20-cell layer on all faces.
impl Default for ZeroStateLayer {
    fn default() -> Self {
        Self::new(ZeroStateConfig::default()).expect("default thickness is nonzero")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_grid::{Grid, GridTopologyExt};

    fn grid(nx: usize, ny: usize, nz: usize) -> Grid {
        Grid::new(nx, ny, nz, 1e-4, 1e-4, 1e-4).unwrap()
    }

    #[test]
    fn profile_endpoints_and_monotonicity() {
        let layer = ZeroStateLayer::default();
        let p = layer.profile();
        assert_eq!(p.len(), 20);
        // Inner edge is exactly transparent.
        assert!((p[19] - 1.0).abs() < 1e-12);
        // Outermost cell is strongly damped: sin^2(pi/40) ~ 0.0062.
        assert!(p[0] > 0.0 && p[0] < 0.01, "p[0] = {}", p[0]);
        assert!(p.windows(2).all(|w| w[1] >= w[0]));
    }

    #[test]
    fn zero_thickness_refused() {
        assert!(ZeroStateLayer::new(ZeroStateConfig {
            thickness: 0,
            directions: BoundaryDirections::all(),
        })
        .is_err());
    }

    #[test]
    fn apply_damps_faces_and_leaves_interior_exact() {
        let mut layer = ZeroStateLayer::new(ZeroStateConfig {
            thickness: 4,
            directions: BoundaryDirections::all(),
        })
        .unwrap();
        let g = grid(16, 16, 16);
        let mut field: Array3<f64> = Array3::ones((16, 16, 16));
        layer
            .apply_scalar_spatial(field.view_mut(), &g.as_topology(), 0, 1e-8)
            .unwrap();
        // Interior untouched, exactly.
        assert_eq!(field[[8, 8, 8]], 1.0);
        // Face cell: product of three axis factors at q = 0.
        let expect = layer.profile()[0].powi(3);
        assert!((field[[0, 0, 0]] - expect).abs() < 1e-15);
        // A cell in only the x slab carries only the x factor.
        assert!((field[[0, 8, 8]] - layer.profile()[0]).abs() < 1e-15);
        // Repeated application damps monotonically toward zero.
        let before = field[[0, 8, 8]];
        layer
            .apply_scalar_spatial(field.view_mut(), &g.as_topology(), 0, 1e-8)
            .unwrap();
        assert!(field[[0, 8, 8]] < before);
    }

    #[test]
    fn inactive_faces_are_untouched() {
        let mut dirs = BoundaryDirections::all();
        dirs.x_min = false;
        dirs.x_max = false;
        let mut layer = ZeroStateLayer::new(ZeroStateConfig {
            thickness: 4,
            directions: dirs,
        })
        .unwrap();
        let g = grid(12, 12, 12);
        let mut field: Array3<f64> = Array3::ones((12, 12, 12));
        layer
            .apply_scalar_spatial(field.view_mut(), &g.as_topology(), 0, 1e-8)
            .unwrap();
        assert_eq!(field[[0, 6, 6]], 1.0);
        assert!(field[[6, 0, 6]] < 1.0);
    }

    /// C4-style audit: the layer's persistent state is the profile
    /// vector only — no full-grid fields.
    #[test]
    fn state_audit_zero_fields() {
        let layer = ZeroStateLayer::default();
        assert_eq!(layer.persistent_field_count(), 0);
        assert_eq!(layer.profile().len(), layer.thickness());
    }
}
