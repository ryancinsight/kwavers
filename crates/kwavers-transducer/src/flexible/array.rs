//! Main flexible transducer array implementation
//!
//! This module provides the main `FlexibleTransducerArray` struct that
//! integrates configuration, geometry, and calibration components.

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_signal::Signal;
use kwavers_source::Source;
use leto::Array3;
use std::sync::Arc;

use super::calibration::{
    calibration_epoch, CalibrationManager, Dimensionless as Score, Instant,
    Length as TrackingLength, Point,
};
use super::config::{CalibrationMethod, FlexibilityModel, FlexibleTransducerConfig};
use super::geometry::{DeformationState, GeometryState};
use aequitas::systems::si::quantities::{
    Dimensionless, EnergyPerVolume, Length, Pressure, Time, Velocity,
};
use aequitas::systems::si::units::{Meter, NewtonPerMeter, Pascal};
use kwavers_math::geometry::{dot3, unit3};

/// Flexible transducer array with real-time geometry tracking
#[derive(Debug)]
pub struct FlexibleTransducerArray {
    /// Configuration
    config: FlexibleTransducerConfig,
    /// Current geometry state
    geometry_state: GeometryState,
    /// Calibration processor
    calibration_processor: CalibrationManager,
    /// Signal generator
    signal: Arc<dyn Signal>,
    /// Last update timestamp
    last_update_time: Instant<f64>,
}

impl FlexibleTransducerArray {
    /// Create a new flexible transducer array
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new(config: FlexibleTransducerConfig, signal: Arc<dyn Signal>) -> KwaversResult<Self> {
        let geometry_state = GeometryState::flat_array(config.num_elements, config.nominal_spacing);

        let calibration_processor = CalibrationManager::new();

        Ok(Self {
            config,
            geometry_state,
            calibration_processor,
            signal,
            last_update_time: calibration_epoch(),
        })
    }

    /// Update geometry based on measurements
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn update_geometry(
        &mut self,
        measurement_data: &[Point],
        timestamp: Instant<f64>,
    ) -> KwaversResult<()> {
        let noise = match &self.config.calibration_method {
            CalibrationMethod::SelfCalibration {
                calibration_interval,
                ..
            } => {
                // The 2-D fallback is active only strictly after the configured interval.
                let elapsed = timestamp.into_time() - self.last_update_time.into_time();
                if !calibration_interval.as_base().is_finite()
                    || *calibration_interval < super::calibration::Time::from_base(0.0)
                {
                    return Err(KwaversError::InvalidInput(
                        "invalid calibration interval".to_owned(),
                    ));
                }
                if elapsed <= *calibration_interval {
                    return Ok(());
                }
                TrackingLength::from_base(1e-3)
            }
            CalibrationMethod::ExternalTracking {
                measurement_noise, ..
            } => *measurement_noise,
            _ => return Ok(()),
        };
        if measurement_data.len() != self.config.num_elements {
            return Err(KwaversError::Shape(format!(
                "expected {} tracking points, got {}",
                self.config.num_elements,
                measurement_data.len()
            )));
        }
        let frame =
            self.calibration_processor
                .track_snapshot(measurement_data, noise, timestamp)?;
        // The only dense boundary. Write validated positions straight into the existing mesh.
        for (i, row) in frame.positions.iter().enumerate() {
            for (j, coordinate) in row.iter().enumerate() {
                self.geometry_state.element_positions[[i, j]] = coordinate.into_base();
            }
        }
        self.geometry_state
            .position_confidence
            .copy_from_slice(&frame.confidence);
        self.geometry_state.element_normals = Self::calculate_normals(
            &self.geometry_state.element_positions,
            &self.geometry_state.element_normals,
        );
        self.geometry_state.timestamp = timestamp;

        // Update deformation state
        self.update_deformation_state()?;

        self.last_update_time = timestamp;

        Ok(())
    }

    /// Element surface normals of the tracked line array.
    ///
    /// The normal of element `i` is the in-plane surface normal: it lies in
    /// the bending plane, perpendicular to the local tangent `t̂_i`, and is
    /// transported continuously from the element's previous normal by
    /// projecting it onto the plane perpendicular to the new tangent,
    /// `n_i = normalize(n_i⁻ − (n_i⁻·t̂_i) t̂_i)`. A strip that bends about its
    /// elevation axis keeps `n ⟂ elevation`, and the facing side is carried
    /// over, so straight, tilted and S-shaped arrays and the end elements all
    /// get the surface normal (#1365). It is not the binormal `t₁ × t₂`,
    /// which is perpendicular to the bending plane, and not the principal
    /// normal of the curve (do Carmo 1976 §1-5), which points toward the
    /// centre of curvature and so flips sign at an inflection point; this
    /// normal does not flip there. Continuity holds while the tangent turns
    /// less than 90° between updates. Tangents are central differences
    /// inside and second-order one-sided differences at the ends.
    fn calculate_normals(
        positions: &leto::Array2<f64>,
        previous: &leto::Array2<f64>,
    ) -> leto::Array2<f64> {
        let n = positions.shape()[0];
        let row = |a: &leto::Array2<f64>, r: usize| [a[[r, 0]], a[[r, 1]], a[[r, 2]]];
        let combine = |weights: [(f64, usize); 3]| -> [f64; 3] {
            let mut v = [0.0; 3];
            for (weight, r) in weights {
                for (axis, value) in v.iter_mut().enumerate() {
                    *value = weight.mul_add(positions[[r, axis]], *value);
                }
            }
            v
        };
        let mut normals = leto::Array2::zeros([n, 3]);
        for i in 0..n {
            let tangent = match (n, i) {
                (1, _) => [0.0; 3],
                (2, _) => combine([(-1.0, 0), (1.0, 1), (0.0, 0)]),
                (_, 0) => combine([(-3.0, 0), (4.0, 1), (-1.0, 2)]),
                (_, last) if last == n - 1 => {
                    combine([(3.0, last), (-4.0, last - 1), (1.0, last - 2)])
                }
                _ => combine([(-1.0, i - 1), (1.0, i + 1), (0.0, i)]),
            };
            let normal = Self::surface_normal(
                unit3(tangent),
                (i < previous.shape()[0]).then(|| row(previous, i)),
            );
            for (axis, value) in normal.into_iter().enumerate() {
                normals[[i, axis]] = value;
            }
        }
        normals
    }

    /// Unit vector perpendicular to `tangent` nearest to the previous normal,
    /// falling back to +z, +y, +x when that is missing or along the tangent.
    fn surface_normal(tangent: Option<[f64; 3]>, previous: Option<[f64; 3]>) -> [f64; 3] {
        let candidates =
            previous
                .into_iter()
                .chain([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]);
        for candidate in candidates {
            let Some(c) = unit3(candidate) else { continue };
            let Some(t) = tangent else { return c };
            let along = dot3(c, t);
            // Reject candidates within ~0.6° of the tangent.
            if let Some(n) = unit3([
                along.mul_add(-t[0], c[0]),
                along.mul_add(-t[1], c[1]),
                along.mul_add(-t[2], c[2]),
            ])
            .filter(|_| along.abs() < 1.0 - 1e-4)
            {
                return n;
            }
        }
        [0.0, 0.0, 1.0]
    }

    /// Update deformation state based on current geometry
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn update_deformation_state(&mut self) -> KwaversResult<()> {
        let curvature = self.geometry_state.calculate_curvature();
        let curvature_per_meter = curvature.in_unit::<aequitas::systems::si::units::PerMeter>();

        // Update deformation based on flexibility model
        match &self.config.flexibility {
            FlexibilityModel::Rigid => {
                // No deformation for rigid arrays
                self.geometry_state.deformation = DeformationState {
                    curvature_radius: None,
                    strain: vec![Dimensionless::from_base(0.0); self.config.num_elements],
                    stress: vec![Pressure::from_unit::<Pascal>(0.0); self.config.num_elements],
                    deformation_energy_density: EnergyPerVolume::from_base(0.0),
                    max_safe_deformation: Dimensionless::from_base(1.0),
                };
            }
            FlexibilityModel::Elastic {
                young_modulus,
                poisson_ratio: _,
                thickness,
            } => {
                // Scalar extraction at formula boundary.
                let strain =
                    self.calculate_strain(curvature_per_meter, thickness.in_unit::<Meter>());
                let stress = Self::calculate_stress(&strain, young_modulus.in_unit::<Pascal>());

                let mut deformation = DeformationState {
                    curvature_radius: if curvature_per_meter > 0.0 {
                        Some(Length::from_unit::<Meter>(1.0 / curvature_per_meter))
                    } else {
                        None
                    },
                    strain,
                    stress,
                    deformation_energy_density: EnergyPerVolume::from_base(0.0),
                    max_safe_deformation: Dimensionless::from_base(0.1), // 10% strain limit
                };

                deformation.calculate_energy();
                self.geometry_state.deformation = deformation;
            }
            FlexibilityModel::FluidFilled {
                fluid_bulk_modulus: _,
                membrane_tension,
            } => {
                // Fluid-filled flexible transducer model
                // Membrane strain-stress: ε = κ·d, σ = T (membrane tension)
                // Energy: U = T·κ per thin shell theory (Timoshenko & Woinowsky-Krieger 1959)
                self.geometry_state.deformation = DeformationState {
                    curvature_radius: if curvature_per_meter > 0.0 {
                        Some(Length::from_unit::<Meter>(1.0 / curvature_per_meter))
                    } else {
                        None
                    },
                    // Scalar extraction at formula boundary.
                    strain: vec![
                        Dimensionless::from_base(curvature_per_meter * 0.001);
                        self.config.num_elements
                    ],
                    stress: vec![
                        Pressure::from_unit::<Pascal>(
                            membrane_tension.in_unit::<NewtonPerMeter>() * curvature_per_meter,
                        );
                        self.config.num_elements
                    ],
                    deformation_energy_density: EnergyPerVolume::from_unit::<
                        aequitas::systems::si::units::JoulePerCubicMeter,
                    >(
                        membrane_tension.in_unit::<NewtonPerMeter>() * curvature_per_meter,
                    ),
                    max_safe_deformation: Dimensionless::from_base(0.2),
                };
            }
        }

        Ok(())
    }

    /// Calculate strain from curvature
    fn calculate_strain(&self, curvature: f64, thickness: f64) -> Vec<Dimensionless<f64>> {
        // Simple bending strain calculation
        vec![Dimensionless::from_base(curvature * thickness / 2.0); self.config.num_elements]
    }

    /// Calculate stress from strain
    fn calculate_stress(strain: &[Dimensionless<f64>], young_modulus: f64) -> Vec<Pressure<f64>> {
        strain
            .iter()
            .map(|s| Pressure::from_unit::<Pascal>(s.into_base() * young_modulus))
            .collect()
    }

    /// Get current geometry state
    #[must_use]
    pub fn geometry_state(&self) -> &GeometryState {
        &self.geometry_state
    }

    /// Get configuration
    #[must_use]
    pub fn config(&self) -> &FlexibleTransducerConfig {
        &self.config
    }

    /// Get calibration confidence
    #[must_use]
    pub fn calibration_confidence(&self) -> Score<f64> {
        self.calibration_processor.get_confidence()
    }

    /// Conformal delay-and-sum **focusing delays** \`s` for the array's current
    /// (tracked, possibly deformed) geometry, focusing at `focus` \`m` in a
    /// medium of sound speed `c`. Recompute after each [`update_geometry`] to
    /// keep the focus on target as the array bends.
    ///
    /// [`update_geometry`]: Self::update_geometry
    #[must_use]
    pub fn focusing_delays(&self, focus: [Length<f64>; 3], c: Velocity<f64>) -> Vec<Time<f64>> {
        super::beamforming::focusing_delays(&self.geometry_state.element_positions.view(), focus, c)
    }

    /// Far-field **plane-wave steering delays** \`s` toward unit direction `dir`
    /// for the current geometry.
    #[must_use]
    pub fn steering_delays(&self, dir: [f64; 3], c: Velocity<f64>) -> Vec<Time<f64>> {
        super::beamforming::steering_delays(&self.geometry_state.element_positions.view(), dir, c)
    }

    /// Per-element transmit apodization from the CMUT flex-derating at each
    /// element's locally-measured curvature — the conformal array "populated" by
    /// the [`CmutCell`](crate::mems::CmutCell) model. Output falls where the
    /// array is tightly wrapped (sub-micron gap perturbed by the sag, §33.8).
    #[must_use]
    pub fn cmut_flex_apodization(&self, cell: &crate::mems::CmutCell) -> Vec<Dimensionless<f64>> {
        let curvatures = super::beamforming::per_element_curvature(
            &self.geometry_state.element_positions.view(),
        );
        super::beamforming::cmut_flex_apodization(&curvatures, cell)
    }
}

impl Source for FlexibleTransducerArray {
    fn create_mask(&self, grid: &Grid) -> Array3<f64> {
        let mut mask = grid.array_zeros();
        self.create_mask_into(grid, &mut mask);
        mask
    }

    fn create_mask_into(&self, grid: &Grid, mask: &mut Array3<f64>) {
        debug_assert_eq!(mask.shape(), [grid.nx, grid.ny, grid.nz]);
        mask.fill(0.0);

        // Add mask for each element position
        for element_idx in 0..self.geometry_state.element_positions.shape()[0] {
            let (hx, hy, hz) = grid.physical_size();
            // Find nearest grid point
            let i = ((self.geometry_state.element_positions[[element_idx, 0]] + hx / 2.0) / grid.dx)
                .round() as usize;
            let j = ((self.geometry_state.element_positions[[element_idx, 1]] + hy / 2.0) / grid.dy)
                .round() as usize;
            let k = ((self.geometry_state.element_positions[[element_idx, 2]] + hz / 2.0) / grid.dz)
                .round() as usize;

            // Check bounds and set mask
            if i < grid.nx && j < grid.ny && k < grid.nz {
                mask[[i, j, k]] = 1.0;
            }
        }
    }

    fn amplitude(&self, t: f64) -> f64 {
        self.signal.amplitude(t)
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        (0..self.geometry_state.element_positions.shape()[0])
            .map(|idx| {
                (
                    self.geometry_state.element_positions[[idx, 0]],
                    self.geometry_state.element_positions[[idx, 1]],
                    self.geometry_state.element_positions[[idx, 2]],
                )
            })
            .collect()
    }

    fn for_each_position(&self, visitor: &mut dyn FnMut((f64, f64, f64))) {
        for idx in 0..self.geometry_state.element_positions.shape()[0] {
            visitor((
                self.geometry_state.element_positions[[idx, 0]],
                self.geometry_state.element_positions[[idx, 1]],
                self.geometry_state.element_positions[[idx, 2]],
            ));
        }
    }

    fn signal(&self) -> &dyn Signal {
        self.signal.as_ref()
    }
}

#[cfg(test)]
#[path = "array_tests.rs"]
mod tests;
