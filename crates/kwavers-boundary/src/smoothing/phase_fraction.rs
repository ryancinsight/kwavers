//! Local arithmetic phase-fraction averaging for material-property maps.
//!
//! For a partial cell with fraction f, estimate p_in and p_out from pure
//! face-adjacent cells and return f*p_in + (1-f)*p_out. Pure cells and cells
//! lacking a pure neighbor of either phase retain their original values.
//! This is not an immersed-interface finite-difference stencil method.

use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;

/// Bounded, local two-phase material-property averaging.
#[derive(Debug)]
pub struct PhaseFractionAveraging;

impl PhaseFractionAveraging {
    /// Blend material values at partial cells without changing pure cells.
    ///
    /// Geometry is the inside-phase volume fraction in [0, 1]. Only pure
    /// neighbors (exactly 0 or 1) contribute to each local phase estimate.
    ///
    /// # Errors
    /// Returns an error for unequal shapes, nonfinite properties, invalid
    /// volume fractions or an unrepresentable blend.
    pub fn apply(
        property: &Array3<f64>,
        geometry: &Array3<f64>,
    ) -> KwaversResult<Array3<f64>> {
        if property.shape() != geometry.shape() {
            return Err(KwaversError::DimensionMismatch(
                "Phase-fraction property and geometry shapes must match".to_owned(),
            ));
        }
        if property.iter().any(|value| !value.is_finite())
            || geometry
                .iter()
                .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            return Err(KwaversError::InvalidInput(
                "Phase-fraction averaging requires finite properties and fractions in [0, 1]"
                    .to_owned(),
            ));
        }

        let mut result = property.clone();
        let [nx, ny, nz] = property.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let fraction = geometry[[i, j, k]];
                    if fraction == 0.0 || fraction == 1.0 {
                        continue;
                    }
                    let neighbors = [
                        [i.wrapping_sub(1), j, k],
                        [i + 1, j, k],
                        [i, j.wrapping_sub(1), k],
                        [i, j + 1, k],
                        [i, j, k.wrapping_sub(1)],
                        [i, j, k + 1],
                    ];
                    let mut means = [0.0; 2];
                    let mut counts = [0_u32; 2];
                    for index in neighbors {
                        if index[0] >= nx || index[1] >= ny || index[2] >= nz {
                            continue;
                        }
                        let phase = match geometry[index] {
                            0.0 => 0,
                            1.0 => 1,
                            _ => continue,
                        };
                        counts[phase] += 1;
                        let weight = 1.0 / f64::from(counts[phase]);
                        means[phase] = (1.0 - weight)
                            .mul_add(means[phase], property[index] * weight);
                    }
                    if counts[0] != 0 && counts[1] != 0 {
                        let mixed = fraction.mul_add(means[1], (1.0 - fraction) * means[0]);
                        if !mixed.is_finite() {
                            return Err(KwaversError::InvalidInput(
                                "Phase-fraction blend is not representable".to_owned(),
                            ));
                        }
                        result[[i, j, k]] = mixed;
                    }
                }
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use crate::smoothing::{BoundarySmoothing, BoundarySmoothingConfig, SmoothingMethod};
    use kwavers_core::error::KwaversError;
    use leto::Array3;

    fn smoother() -> BoundarySmoothing {
        BoundarySmoothing::new(BoundarySmoothingConfig {
            method: SmoothingMethod::PhaseFraction,
            ..Default::default()
        })
    }

    #[test]
    fn public_smoothing_blends_values_not_jumps() {
        let property = Array3::from_shape_vec([3, 1, 1], vec![3000.0, 1500.0, 1500.0])
            .unwrap();
        for (fraction, expected) in [(0.25, 1875.0), (0.5, 2250.0), (0.75, 2625.0)] {
            let geometry =
                Array3::from_shape_vec([3, 1, 1], vec![1.0, fraction, 0.0]).unwrap();
            let output = smoother().smooth(&property, &geometry).unwrap();
            assert_eq!(output[[1, 0, 0]], expected);
            assert_eq!(output[[0, 0, 0]], 3000.0);
            assert_eq!(output[[2, 0, 0]], 1500.0);
            let swapped = geometry.mapv(|value| 1.0 - value);
            assert_eq!(smoother().smooth(&property, &swapped).unwrap(), output);
        }
    }

    #[test]
    fn missing_phase_preserves_seed_and_uniform_values_stay_uniform() {
        let property = Array3::from_shape_vec([3, 1, 1], vec![1500.0, 1800.0, 1500.0])
            .unwrap();
        let one_phase = Array3::from_shape_vec([3, 1, 1], vec![0.0, 0.5, 0.0]).unwrap();
        assert_eq!(smoother().smooth(&property, &one_phase).unwrap(), property);
        let uniform = Array3::from_elem([3, 1, 1], 1540.0);
        let two_phases = Array3::from_shape_vec([3, 1, 1], vec![1.0, 0.5, 0.0]).unwrap();
        assert_eq!(smoother().smooth(&uniform, &two_phases).unwrap(), uniform);
    }

    #[test]
    fn invalid_geometry_does_not_panic_or_produce_a_map() {
        let property = Array3::from_elem([3, 1, 1], 1500.0);
        let wrong_shape = Array3::zeros([2, 1, 1]);
        assert!(matches!(
            smoother().smooth(&property, &wrong_shape),
            Err(KwaversError::DimensionMismatch(_))
        ));
        for fraction in [-0.1, 1.1, f64::NAN] {
            let invalid =
                Array3::from_shape_vec([3, 1, 1], vec![1.0, fraction, 0.0]).unwrap();
            assert!(matches!(
                smoother().smooth(&property, &invalid),
                Err(KwaversError::InvalidInput(_))
            ));
        }
    }
}
