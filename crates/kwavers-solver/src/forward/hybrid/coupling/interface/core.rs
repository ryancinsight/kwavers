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
        let interpolation = InterpolationManager::new(scheme);
        let conservation = HybridCouplingConservationEnforcer::new(&geometry);
        let quality = QualityMonitor::new();
        let transfer = TransferOperators::new(&geometry)?;

        Ok(Self {
            geometry,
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
    /// The hybrid runs both sub-solvers on one conforming grid, so each halo
    /// is the neighbour's own face plane: the resampling is exact, the
    /// conservation scale is one, and both traces leave the coupling as they
    /// entered it. A source on either side of a face therefore radiates as in
    /// a single-method run. Before #1844 the start plane of `regions[0]` was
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
    /// write it there.
    fn transfer_trace(
        &mut self,
        pressure: &mut ArrayViewMut3<'_, f64>,
        grid: &Grid,
        face: &SharedFace,
        from: usize,
        halo: usize,
    ) -> KwaversResult<()> {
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

    #[cfg(test)]
    fn extract_interface_data(
        &self,
        fields: &Array4<f64>,
        region: &DomainRegion,
    ) -> KwaversResult<Array3<f64>> {
        let [n_fields, nx, ny, nz] = fields.shape();
        let p_idx = UnifiedFieldType::Pressure.index();
        if p_idx >= n_fields {
            return Err(KwaversError::Config(ConfigError::InvalidValue {
                parameter: "field_layout".to_owned(),
                value: format!("{n_fields} components"),
                constraint: format!("at least {} component(s)", p_idx + 1),
            }));
        }

        let (sx, sy, sz) = region.start;
        let (ex, ey, ez) = region.end;
        let ex = ex.min(nx);
        let ey = ey.min(ny);
        let ez = ez.min(nz);

        // Store a region-shaped pressure buffer with only the coupling plane
        // populated. This preserves the existing interpolation/conservation
        // contract while enforcing the component-first field layout.
        let mut interface_data = Array3::zeros((ex - sx, ey - sy, ez - sz));
        let pressure = fields
            .index_axis::<3>(0, p_idx)
            .expect("invariant: pressure component index within field stack");

        match self.geometry.normal_direction {
            0 => {
                if sx < nx {
                    interface_data
                        .slice_with_mut::<2>(&s![0, .., ..])
                        .expect("invariant: active-plane index 0 in non-empty first axis")
                        .assign(
                            &pressure
                                .slice_with::<2>(&s![sx, sy..ey, sz..ez])
                                .expect("invariant: source plane slice is valid"),
                        );
                }
            }
            1 => {
                if sy < ny {
                    interface_data
                        .slice_with_mut::<2>(&s![.., 0, ..])
                        .expect("invariant: active-plane index 0 in non-empty second axis")
                        .assign(
                            &pressure
                                .slice_with::<2>(&s![sx..ex, sy, sz..ez])
                                .expect("invariant: source plane slice is valid"),
                        );
                }
            }
            2 => {
                if sz < nz {
                    interface_data
                        .slice_with_mut::<2>(&s![.., .., 0])
                        .expect("invariant: active-plane index 0 in non-empty third axis")
                        .assign(
                            &pressure
                                .slice_with::<2>(&s![sx..ex, sy..ey, sz])
                                .expect("invariant: source plane slice is valid"),
                        );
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

        Ok(interface_data)
    }

    #[cfg(test)]
    fn apply_to_target(
        &self,
        fields: &mut Array4<f64>,
        data: &Array3<f64>,
        region: &DomainRegion,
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

        let (sx, sy, sz) = region.start;
        let (ex, ey, ez) = region.end;
        let ex = ex.min(nx);
        let ey = ey.min(ny);
        let ez = ez.min(nz);
        let pressure = fields
            .index_axis_mut::<3>(0, p_idx)
            .expect("invariant: pressure component index within field stack");

        match self.geometry.normal_direction {
            0 => {
                if sx < nx && sx < ex {
                    pressure
                        .slice_with_mut::<2>(&s![sx, sy..ey, sz..ez])
                        .expect("invariant: sx < nx && sx < ex checked above; target plane valid")
                        .assign(
                            &data
                                .slice_with::<2>(&s![0, .., ..])
                                .expect("invariant: source plane slice is valid"),
                        );
                }
            }
            1 => {
                if sy < ny && sy < ey {
                    pressure
                        .slice_with_mut::<2>(&s![sx..ex, sy, sz..ez])
                        .expect("invariant: sy < ny && sy < ey checked above; target plane valid")
                        .assign(
                            &data
                                .slice_with::<2>(&s![.., 0, ..])
                                .expect("invariant: source plane slice is valid"),
                        );
                }
            }
            2 => {
                if sz < nz && sz < ez {
                    pressure
                        .slice_with_mut::<2>(&s![sx..ex, sy..ey, sz])
                        .expect("invariant: sz < nz && sz < ez checked above; target plane valid")
                        .assign(
                            &data
                                .slice_with::<2>(&s![.., .., 0])
                                .expect("invariant: source plane slice is valid"),
                        );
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

        Ok(())
    }

    fn get_interface_coords(&self, _source: bool) -> KwaversResult<Vec<(f64, f64, f64)>> {
        let mut coords = Vec::with_capacity(self.geometry.num_points);
        let plane_pos = self.geometry.plane_position;
        let (extent_1, extent_2) = self.geometry.extent;

        let grid_size = (self.geometry.num_points as f64).sqrt() as usize;
        let step_1 = extent_1 / grid_size as f64;
        let step_2 = extent_2 / grid_size as f64;

        match self.geometry.normal_direction {
            0 => {
                for j in 0..grid_size {
                    for k in 0..grid_size {
                        coords.push((plane_pos, j as f64 * step_1, k as f64 * step_2));
                    }
                }
            }
            1 => {
                for i in 0..grid_size {
                    for k in 0..grid_size {
                        coords.push((i as f64 * step_1, plane_pos, k as f64 * step_2));
                    }
                }
            }
            2 => {
                for i in 0..grid_size {
                    for j in 0..grid_size {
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
