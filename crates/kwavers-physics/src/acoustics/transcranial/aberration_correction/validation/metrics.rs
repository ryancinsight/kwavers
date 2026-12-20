use super::super::phase_correction::TranscranialAberrationCorrection;
use kwavers_core::constants::fundamental::DENSITY_WATER_NOMINAL;
use kwavers_math::numerics::operators::interpolation::trilinear_index_space;
use leto::Array3;

impl TranscranialAberrationCorrection {
    /// Calculate focal acoustic intensity at the target using trilinear interpolation.
    ///
    /// ## Theorem: Trilinear Interpolation of Acoustic Intensity
    /// For a pressure-squared field `field[i,j,k] = |p(i,j,k)|²`, the intensity
    /// at a sub-voxel point r = (x, y, z) is obtained by trilinear interpolation:
    /// ```text
    ///   I(r) = TRILINEAR(field, x/Δx, y/Δy, z/Δz) / (2 ρ₀ c₀)
    /// ```
    ///
    /// ## Algorithm
    /// 1. Convert physical coordinates to fractional grid indices (xi, yj, zk).
    /// 2. Clamp to [0, N−2] so the upper corner is always valid.
    /// 3. Perform 3D trilinear interpolation over the enclosing unit cell.
    /// 4. Divide by 2ρ₀c₀ (ρ₀ = 1000 kg/m³, c₀ = reference_speed).
    ///
    /// ## References
    /// - O'Neil (1949). J. Acoust. Soc. Am. 21(5):516–526.
    /// - Press et al. (2007). Numerical Recipes §3.6.
    pub(super) fn calculate_focal_intensity(
        &self,
        field: &Array3<f64>,
        target_point: &[f64; 3],
    ) -> f64 {
        let [nx, ny, nz] = field.shape();
        let xi = (target_point[0] / self.grid.dx).clamp(0.0, nx.saturating_sub(2) as f64);
        let yj = (target_point[1] / self.grid.dy).clamp(0.0, ny.saturating_sub(2) as f64);
        let zk = (target_point[2] / self.grid.dz).clamp(0.0, nz.saturating_sub(2) as f64);

        let p2_interp = trilinear_index_space(field, xi, yj, zk);
        let rho0 = DENSITY_WATER_NOMINAL;
        p2_interp / (2.0 * rho0 * self.reference_speed)
    }

    pub(super) fn focal_metrics(
        &self,
        field: &Array3<f64>,
        target: &[f64; 3],
    ) -> kwavers_core::error::KwaversResult<kwavers_field::focal::FocalMetrics> {
        kwavers_field::focal::measure(
            field,
            kwavers_field::focal::FieldKind::Intensity,
            [self.grid.dx, self.grid.dy, self.grid.dz],
            *target,
        )
    }
}
