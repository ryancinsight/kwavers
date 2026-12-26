use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array2;

/// Registration transformation (rigid or affine)
#[derive(Debug, Clone)]
pub struct RegistrationTransform {
    /// Transformation type
    pub transform_type: TransformationType,
    /// 4×4 transformation matrix (homogeneous coordinates)
    pub matrix: Array2<f64>,
    /// Registration error (RMS geometric distance in mm after alignment), if
    /// reported by the registration backend. `None` when only a dimensionless
    /// similarity metric such as [`Self::ncc_deficit`] is available.
    pub registration_error_mm: Option<f64>,
    /// Dimensionless normalized cross-correlation deficit (`1.0 - NCC`, in
    /// `[0, 2]`), when reported by the registration backend.
    pub ncc_deficit: Option<f64>,
    /// Number of iterations until convergence
    pub iterations: usize,
}

/// Transformation type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformationType {
    /// Rigid (6 DOF): translation + rotation
    Rigid,
    /// Affine (12 DOF): rigid + scaling + shear
    Affine,
    /// Non-rigid (many DOF): deformable registration
    NonRigid,
}

impl RegistrationTransform {
    /// Create identity transformation
    #[must_use]
    pub fn identity() -> Self {
        let mut matrix = Array2::zeros([4, 4]);
        for i in 0..4 {
            matrix[[i, i]] = 1.0;
        }

        Self {
            transform_type: TransformationType::Rigid,
            matrix,
            registration_error_mm: Some(0.0),
            ncc_deficit: None,
            iterations: 0,
        }
    }

    /// Apply transformation to 3D point
    #[must_use]
    pub fn apply_to_point(&self, point: (f64, f64, f64)) -> (f64, f64, f64) {
        // Convert to homogeneous coordinates
        let p = [point.0, point.1, point.2, 1.0];

        // Apply transformation
        let mut result = [0.0; 4];
        for (i, item) in result.iter_mut().enumerate() {
            *item = (0..4).map(|j| self.matrix[[i, j]] * p[j]).sum();
        }

        // Convert back to 3D
        (
            result[0] / result[3],
            result[1] / result[3],
            result[2] / result[3],
        )
    }

    /// Apply this mm-space transform to a 3D point given as typed SI
    /// [`aequitas::systems::si::quantities::Length`] coordinates.
    #[must_use]
    pub fn apply_to_point_typed(
        &self,
        point: (
            aequitas::systems::si::quantities::Length<f64>,
            aequitas::systems::si::quantities::Length<f64>,
            aequitas::systems::si::quantities::Length<f64>,
        ),
    ) -> (
        aequitas::systems::si::quantities::Length<f64>,
        aequitas::systems::si::quantities::Length<f64>,
        aequitas::systems::si::quantities::Length<f64>,
    ) {
        let out_mm = self.apply_to_point((
            point.0.into_base() * 1.0e3,
            point.1.into_base() * 1.0e3,
            point.2.into_base() * 1.0e3,
        ));
        (
            aequitas::systems::si::quantities::Length::from_base(out_mm.0 * 1.0e-3),
            aequitas::systems::si::quantities::Length::from_base(out_mm.1 * 1.0e-3),
            aequitas::systems::si::quantities::Length::from_base(out_mm.2 * 1.0e-3),
        )
    }

    /// Registration error as a typed SI [`aequitas::systems::si::quantities::Length`] (converted from mm),
    /// or `None` when no geometric distance error was computed.
    #[must_use]
    pub fn registration_error_typed(
        &self,
    ) -> Option<aequitas::systems::si::quantities::Length<f64>> {
        self.registration_error_mm
            .map(|mm| aequitas::systems::si::quantities::Length::from_base(mm * 1.0e-3))
    }

    /// Invert the homogeneous transformation.
    ///
    /// `Affine` and `NonRigid` (whose matrix holds the affine part) use the
    /// general 4×4 inverse by partially pivoted LU (`leto_ops::inv`), so
    /// scale and shear are inverted exactly. `Rigid` uses the closed form
    /// below when its linear block is orthonormal, and the general inverse
    /// otherwise, so a mislabelled scaled matrix is still inverted correctly.
    ///
    /// ## Theorem — Inverse of a 4×4 Homogeneous Rigid Transform
    ///
    /// A rigid-body transform in homogeneous coordinates is:
    /// ```text
    ///   T = [ R  t ]    where R ∈ SO(3), t ∈ ℝ³
    ///       [ 0  1 ]
    /// ```
    ///
    /// Its exact inverse is:
    /// ```text
    ///   T⁻¹ = [ Rᵀ   −Rᵀ·t ]
    ///         [ 0       1   ]
    /// ```
    ///
    /// **Proof**: T · T⁻¹ =
    ///   [ R  t ] · [ Rᵀ  −Rᵀt ] = [ R·Rᵀ  −R·Rᵀt + t ] = [ I  0 ] = I₄  ✓
    ///   [ 0  1 ]   [ 0     1  ]   [ 0         1       ]   [ 0  1 ]
    ///
    /// Since R ∈ SO(3), R·Rᵀ = I₃ (orthogonality) and det(R) = 1. The
    /// closed form keeps the result in SE(3); it is wrong for any R that is
    /// not orthonormal, which is why the other types use the general inverse.
    ///
    /// ## Reference
    ///
    /// Craig, J.J. (2005). *Introduction to Robotics: Mechanics and Control*.
    /// 3rd ed. Pearson. §2.3, Eq. 2.45.
    /// # Errors
    /// - Returns [`KwaversError::InvalidInput`] if the matrix is not 4×4, is
    ///   singular, or its inverse is not finite.
    pub fn invert(&self) -> KwaversResult<Self> {
        let matrix = if self.transform_type == TransformationType::Rigid && self.is_rigid() {
            self.rigid_inverse()
        } else {
            let singular = || {
                KwaversError::InvalidInput(
                    "registration transform matrix is singular or not 4×4".to_owned(),
                )
            };
            let inverse = leto_ops::inv(&self.matrix.view()).map_err(|_| singular())?;
            if inverse.shape() != [4, 4] || inverse.iter().any(|value| !value.is_finite()) {
                return Err(singular());
            }
            inverse
        };
        Ok(Self {
            transform_type: self.transform_type,
            matrix,
            registration_error_mm: self.registration_error_mm,
            ncc_deficit: self.ncc_deficit,
            iterations: self.iterations,
        })
    }

    /// Whether the matrix is `[R t; 0 1]` with `RᵀR = I₃` (to 1e-9).
    fn is_rigid(&self) -> bool {
        let m = &self.matrix;
        if m.shape() != [4, 4] {
            return false;
        }
        let bottom = (0..4).all(|j| (m[[3, j]] - f64::from(u8::from(j == 3))).abs() <= 1e-9);
        bottom
            && (0..3).all(|i| {
                (0..3).all(|j| {
                    let dot: f64 = (0..3).map(|k| m[[k, i]] * m[[k, j]]).sum();
                    (dot - f64::from(u8::from(i == j))).abs() <= 1e-9
                })
            })
    }

    /// `[Rᵀ, −Rᵀ·t; 0, 1]` (Craig 2005, eq. 2.45).
    fn rigid_inverse(&self) -> Array2<f64> {
        let m = &self.matrix;
        let mut inv = Array2::<f64>::zeros([4, 4]);
        for i in 0..3 {
            let mut neg_rt_t = 0.0;
            for j in 0..3 {
                inv[[i, j]] = m[[j, i]];
                neg_rt_t -= m[[j, i]] * m[[j, 3]];
            }
            inv[[i, 3]] = neg_rt_t;
        }
        inv[[3, 3]] = 1.0;
        inv
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_registration_transform_identity() {
        let transform = RegistrationTransform::identity();
        assert_eq!(transform.transform_type, TransformationType::Rigid);

        // Identity transform should preserve coordinates
        let point = (10.0, 20.0, 30.0);
        let result = transform.apply_to_point(point);
        assert!((result.0 - point.0).abs() < 0.01);
        assert!((result.1 - point.1).abs() < 0.01);
        assert!((result.2 - point.2).abs() < 0.01);
    }

    /// Identity transform inverted must still be identity.
    ///
    /// T = I₄  ⟹  T⁻¹ = I₄  (Craig 2005, §2.3)
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn test_invert_identity() {
        let id = RegistrationTransform::identity();
        let inv = id.invert().unwrap();
        for i in 0..4 {
            for j in 0..4 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (inv.matrix[[i, j]] - expected).abs() < 1e-14,
                    "identity.invert()[[{i},{j}]] = {}, expected {expected}",
                    inv.matrix[[i, j]]
                );
            }
        }
    }

    /// A pure translation T(d) inverted must give T(-d).
    ///
    /// T = [ I  d ]  ⟹  T⁻¹ = [ I  -d ]
    ///     [ 0  1 ]             [ 0   1 ]
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn test_invert_pure_translation() {
        let dx = 5.0_f64;
        let mut t = RegistrationTransform::identity();
        t.matrix[[0, 3]] = dx;

        let inv = t.invert().unwrap();
        assert!(
            (inv.matrix[[0, 3]] - (-dx)).abs() < 1e-14,
            "translation inverse x = {}, expected {}",
            inv.matrix[[0, 3]],
            -dx
        );
        assert!((inv.matrix[[1, 3]]).abs() < 1e-14);
        assert!((inv.matrix[[2, 3]]).abs() < 1e-14);
    }

    /// Round-trip T · T⁻¹ ≈ I₄ for a combined rotation + translation.
    ///
    /// Uses a 90° rotation about the z-axis with a non-trivial translation.
    /// The round-trip error must be below f64 machine epsilon × grid_size (12).
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    #[test]
    fn test_invert_round_trip() {
        use std::f64::consts::FRAC_PI_2;

        // 90° rotation about z: R_z(π/2) = [[0,-1,0],[1,0,0],[0,0,1]]
        let mut t = RegistrationTransform::identity();
        t.matrix[[0, 0]] = FRAC_PI_2.cos();
        t.matrix[[0, 1]] = -FRAC_PI_2.sin();
        t.matrix[[1, 0]] = FRAC_PI_2.sin();
        t.matrix[[1, 1]] = FRAC_PI_2.cos();
        // Translation
        t.matrix[[0, 3]] = 3.0;
        t.matrix[[1, 3]] = -7.0;
        t.matrix[[2, 3]] = 1.5;

        let inv = t.invert().unwrap();

        // Compute T · T⁻¹
        let mut product = Array2::<f64>::zeros((4, 4));
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    product[[i, j]] += t.matrix[[i, k]] * inv.matrix[[k, j]];
                }
            }
        }

        for i in 0..4 {
            for j in 0..4 {
                let expected = if i == j { 1.0 } else { 0.0 };
                let err = (product[[i, j]] - expected).abs();
                assert!(
                    err < 1e-12,
                    "T·T⁻¹[[{i},{j}]] = {:.2e} error, expected ~0",
                    err
                );
            }
        }
    }

    /// A scaled, sheared and translated affine inverse satisfies T·T⁻¹ = I₄;
    /// the rigid formula [Rᵀ, −Rᵀt] does not for a non-orthonormal block.
    #[test]
    fn test_invert_affine_with_scale_and_shear() {
        let mut t = RegistrationTransform::identity();
        t.transform_type = TransformationType::Affine;
        t.matrix = Array2::from_shape_vec(
            [4, 4],
            vec![
                2.0, 0.5, 0.0, 3.0, 0.0, 1.5, 0.0, -1.0, 0.0, 0.0, 0.5, 2.0, 0.0, 0.0, 0.0, 1.0,
            ],
        )
        .unwrap();
        let inv = t.invert().unwrap();
        for i in 0..4 {
            for j in 0..4 {
                let product: f64 = (0..4).map(|k| t.matrix[[i, k]] * inv.matrix[[k, j]]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((product - expected).abs() < 1e-12, "[{i},{j}] = {product}");
            }
        }
        // A matrix labelled Rigid but scaled is still inverted exactly.
        t.transform_type = TransformationType::Rigid;
        let relabelled = t.invert().unwrap();
        assert!((relabelled.matrix[[0, 0]] - 0.5).abs() < 1e-12);
    }

    /// A singular matrix (zero scale on z) has no inverse.
    #[test]
    fn test_invert_singular_affine_is_rejected() {
        let mut t = RegistrationTransform::identity();
        t.transform_type = TransformationType::Affine;
        t.matrix[[2, 2]] = 0.0;
        assert!(t.invert().is_err());
    }

    #[test]
    fn test_error_and_ncc_deficit_are_distinct() {
        let id = RegistrationTransform::identity();
        assert_eq!(id.registration_error_mm, Some(0.0));
        assert_eq!(
            id.registration_error_typed().map(|l| l.into_base()),
            Some(0.0)
        );
        assert_eq!(id.ncc_deficit, None);

        let mut reg = RegistrationTransform::identity();
        reg.registration_error_mm = None;
        reg.ncc_deficit = Some(0.25);
        let inv = reg.invert().unwrap();
        assert_eq!(inv.registration_error_mm, None);
        assert!(inv.registration_error_typed().is_none());
        assert_eq!(inv.ncc_deficit, Some(0.25));
    }
}
