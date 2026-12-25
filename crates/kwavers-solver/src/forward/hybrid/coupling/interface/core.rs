//! CouplingInterface implementation

use crate::forward::hybrid::coupling::{
    HybridCouplingConservationEnforcer, HybridInterpolationScheme, InterfaceGeometry,
    InterfaceQualityMetrics, InterpolationManager, QualityMonitor, TransferOperators,
};
use crate::forward::hybrid::domain_decomposition::DomainRegion;
use kwavers_core::error::{ConfigError, KwaversError, KwaversResult};
use kwavers_field::mapping::UnifiedFieldType;
use kwavers_grid::Grid;
use leto::{Array3, Array4, ArrayViewMut3};

use super::face::SharedFace;

/// Main coupling interface between PSTD and FDTD domains
#[derive(Debug)]
pub struct CouplingInterface {
    geometry: InterfaceGeometry,
    source_face_shape: (usize, usize),
    interpolation: InterpolationManager,
    conservation: HybridCouplingConservationEnforcer,
    quality: QualityMonitor,
    transfer: TransferOperators,
}

impl CouplingInterface {
    /// Create a new coupling interface
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn new(
        source_grid: &Grid,
        target_grid: &Grid,
        scheme: HybridInterpolationScheme,
    ) -> KwaversResult<Self> {
        let geometry = InterfaceGeometry::from_grids(source_grid, target_grid)?;
        let source_face_shape = match geometry.normal_direction {
            0 => (source_grid.ny, source_grid.nz),
            1 => (source_grid.nx, source_grid.nz),
            2 => (source_grid.nx, source_grid.ny),
            _ => {
                return Err(KwaversError::Config(ConfigError::InvalidValue {
                    parameter: "normal_direction".to_owned(),
                    value: geometry.normal_direction.to_string(),
                    constraint: "Must be 0, 1, or 2".to_owned(),
                }))
            }
        };
        let interpolation = InterpolationManager::new(scheme);
        let conservation = HybridCouplingConservationEnforcer::new(&geometry);
        let quality = QualityMonitor::new();
        let transfer = TransferOperators::from_grids(&geometry, source_grid, target_grid)?;

        Ok(Self {
            geometry,
            source_face_shape,
            interpolation,
            conservation,
            quality,
            transfer,
        })
    }

    /// Transfer fields from source to target domain
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn transfer_fields(
        &mut self,
        source_fields: &Array3<f64>,
        target_fields: &mut Array3<f64>,
        t: f64,
    ) -> KwaversResult<()> {
        let source_coords = self.get_interface_coords(true)?;
        let target_coords = self.get_interface_coords(false)?;

        let interpolated =
            self.interpolation
                .interpolate(source_fields, &source_coords, &target_coords)?;

        let conserved = self.conservation.enforce(&interpolated, source_fields)?;

        self.transfer.apply(&conserved, target_fields)?;

        self.quality.update(&conserved, source_fields, t);

        Ok(())
    }

    /// Couple every pair of adjacent regions across the face they share.
    ///
    /// For each face (see `SharedFace`), each side's pressure trace is
    /// resampled onto the halo the other side reads across the face, given
    /// the source integral and energy (#1420, Farhat, Lesoinne & Le Tallec
    /// 1998, CMAME 157:95–114), and written there. The halo of the upper
    /// region is the lower region's last plane and vice versa.
    ///
    /// The hybrid runs both sub-solvers over the whole of one conforming grid
    /// and assembly (`HybridSolver::advance`) takes each region from its
    /// owner, so the shared field already is the halo exchange: each halo is
    /// the neighbour's own face plane, the very plane the trace is read from.
    /// Such a transfer is the identity and is skipped, so no resampling or
    /// conservation rescale touches the face planes, both traces leave the
    /// coupling bit for bit as they entered it, whatever the field's scale,
    /// and `update` agrees with `step_forward`, which never couples. A source
    /// on either side of a face therefore radiates as in a single-method run.
    /// Before #1844 the start plane of `regions[0]` was
    /// copied onto the start plane of `regions[1]` (planes that need not be
    /// adjacent), wiping a source there, and further pairs were never coupled.
    ///
    /// # Errors
    /// - Returns [`KwaversError::Config`] if `fields` has no pressure
    ///   component.
    /// - Propagates interpolation and conservation errors.
    pub fn apply_coupling(
        &mut self,
        fields: &mut Array4<f64>,
        regions: &[DomainRegion],
        grid: &Grid,
    ) -> KwaversResult<()> {
        let [n_fields, nx, ny, nz] = fields.shape();
        let p_idx = UnifiedFieldType::Pressure.index();
        if p_idx >= n_fields {
            return Err(KwaversError::Config(ConfigError::InvalidValue {
                parameter: "field_layout".to_owned(),
                value: format!("{n_fields} components"),
                constraint: format!("at least {} component(s)", p_idx + 1),
            }));
        }
        let mut pressure = fields.index_axis_mut::<3>(0, p_idx)?;
        for (n, a) in regions.iter().enumerate() {
            for b in &regions[n + 1..] {
                let Some(face) = SharedFace::between(a, b, [nx, ny, nz]) else {
                    continue;
                };
                // Lower → upper: the upper region's halo is the plane below
                // its first plane; upper → lower likewise above.
                for (from, halo) in [
                    (face.lower_plane, face.upper_plane - 1),
                    (face.upper_plane, face.lower_plane + 1),
                ] {
                    self.transfer_trace(&mut pressure, grid, &face, from, halo)?;
                }
            }
        }
        Ok(())
    }

    /// Resample the trace on plane `from` onto plane `halo`, conserve it and
    /// write it there; nothing when `halo` is `from` itself.
    fn transfer_trace(
        &mut self,
        pressure: &mut ArrayViewMut3<'_, f64>,
        grid: &Grid,
        face: &SharedFace,
        from: usize,
        halo: usize,
    ) -> KwaversResult<()> {
        if from == halo {
            // The halo is the trace itself: copying it onto itself is exact,
            // while the conservation rescale is not (it rounds `m + α(u − m)`
            // and, below its round-off floor, flattens the trace to its mean).
            return Ok(());
        }
        let source_trace = face.trace(&pressure.as_view(), from);
        let interpolated = self.interpolation.interpolate(
            &source_trace,
            &face.coordinates(grid, from),
            &face.coordinates(grid, halo),
        )?;
        let conserved = self.conservation.enforce(&interpolated, &source_trace)?;
        face.write(pressure, halo, &conserved);
        self.quality.update(&conserved, &source_trace, 0.0);
        Ok(())
    }

    /// Get quality metrics
    #[must_use]
    pub fn quality_metrics(&self) -> InterfaceQualityMetrics {
        self.quality.get_metrics()
    }

    fn get_interface_coords(&self, _source: bool) -> KwaversResult<Vec<(f64, f64, f64)>> {
        let (n1, n2) = self.source_face_shape;
        let mut coords = Vec::with_capacity(n1.saturating_mul(n2));
        let plane_pos = self.geometry.plane_position;
        let (extent_1, extent_2) = self.geometry.extent;

        let step_1 = if n1 > 0 { extent_1 / n1 as f64 } else { 0.0 };
        let step_2 = if n2 > 0 { extent_2 / n2 as f64 } else { 0.0 };

        match self.geometry.normal_direction {
            0 => {
                for j in 0..n1 {
                    for k in 0..n2 {
                        coords.push((plane_pos, j as f64 * step_1, k as f64 * step_2));
                    }
                }
            }
            1 => {
                for i in 0..n1 {
                    for k in 0..n2 {
                        coords.push((i as f64 * step_1, plane_pos, k as f64 * step_2));
                    }
                }
            }
            2 => {
                for i in 0..n1 {
                    for j in 0..n2 {
                        coords.push((i as f64 * step_1, j as f64 * step_2, plane_pos));
                    }
                }
            }
            _ => {
                return Err(KwaversError::Config(ConfigError::InvalidValue {
                    parameter: "normal_direction".to_owned(),
                    value: self.geometry.normal_direction.to_string(),
                    constraint: "Must be 0, 1, or 2".to_owned(),
                }))
            }
        }

        Ok(coords)
    }
}

#[cfg(test)]
mod tests;
