//! CPMLConfig struct, Default, constructors, and computed methods.

use super::per_dimension::{PerDimensionAlpha, PerDimensionPML};
use kwavers_core::error::{ConfigError, KwaversResult};
use serde::{Deserialize, Serialize};

/// Minimum cosine theta value to prevent division by zero in reflection estimation.
const MIN_COS_THETA_FOR_REFLECTION: f64 = 0.1;

/// Configuration for Convolutional PML.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CPMLConfig {
    /// Number of PML cells in each direction (legacy; use `per_dimension` instead).
    pub thickness: usize,
    /// Per-dimension PML thickness for k-Wave parity.
    pub per_dimension: PerDimensionPML,
    /// Polynomial order `m` for profile grading: `σ(q) ∝ q^m` and
    /// `κ(q) = 1 + (κ_max − 1)·q^m`, where `q ∈ (0, 1]` is the normalized
    /// depth into the layer.
    ///
    /// The default is `4.0` — the k-Wave grading the profile kernel has
    /// always delivered. This field previously read `3.0` but was never
    /// consumed by the kernel, which hardcoded `q⁴`; the default is `4.0`
    /// (not the historical field value) so that wiring the field through
    /// preserves current behavior exactly at default settings.
    pub polynomial_order: f64,
    /// Maximum conductivity scaling factor (uniform; overridden by
    /// `per_dimension_alpha`). This is k-Wave's `pml_alpha`; k-Wave's own
    /// default is `2.0`, **this crate's is `3.0`**.
    ///
    /// Measured at 70° incidence with σ-only CPML on the default 20-cell PML,
    /// `3.0` absorbs an order of magnitude better on both paths that read this
    /// knob:
    ///
    /// | `sigma_factor` | convolutional FDTD | split-field PSTD |
    /// |---|---|---|
    /// | 2.0 (k-Wave) | 4.26e-7 | 6.87e-6 |
    /// | **3.0** | **6.84e-9** (62×) | **5.89e-8** (117×) |
    /// | 4.0 | 9.12e-9 | 9.06e-8 |
    ///
    /// Above 3 the optimum is given back. At thinner PMLs the two paths disagree
    /// (at 10 cells FDTD still prefers 3 while PSTD prefers 4), so 3.0 is chosen
    /// as the value both agree on at the shipping thickness.
    ///
    /// Set `2.0` — via [`Self::with_alpha`] — for bit-parity with k-Wave.
    /// Evidence: `sigma_factor_three_outperforms_the_kwave_default_at_grazing_incidence`
    /// and `pstd_sigma_factor_three_outperforms_the_kwave_default`.
    pub sigma_factor: f64,
    /// Per-dimension sigma scaling factors (k-Wave `pml_alpha` vector).
    pub per_dimension_alpha: PerDimensionAlpha,
    /// Maximum κ (real coordinate stretch) at the PML wall; `≥ 1`. `1` disables
    /// the κ term (σ-only CPML). Set via [`Self::with_cfs_pml`].
    ///
    /// The literature range is `≈ 5–20` (Komatitsch & Martin 2009). Measured
    /// against a reflection-free reference at the shipping `sigma_factor = 3.0`,
    /// 70° incidence, as a fraction of the direct peak:
    ///
    /// | `κ_max` | 10 cells | 20 cells (default) | 40 cells |
    /// |---|---|---|---|
    /// | 1 | 4.51e-5 | 6.84e-9 | 3.47e-10 |
    /// | 2 | 3.01e-5 | 7.07e-9 | 3.43e-10 |
    /// | 5 | 1.59e-4 | 1.92e-6 | 3.74e-10 |
    /// | 10 | 4.38e-3 | 3.13e-4 | 1.08e-8 |
    ///
    /// **Leave at `1`.** `κ ≥ 5` is harmful at every thickness measured, and at
    /// the default 20 cells `κ_max = 10` costs four orders of magnitude — so the
    /// literature's `5–20` range is the wrong advice for this discretisation.
    /// `κ_max = 2` is the only value that ever helps (1.5× at 10 cells) and is
    /// within noise of `1` at 20 and 40, which is not worth a knob.
    ///
    /// Thickness raises the κ that becomes harmful — the q⁴ grading varies less
    /// steeply per cell — but never makes κ profitable: even at 40 cells the
    /// best κ ties `1`. Evidence: KW-BND-098.
    pub kappa_max: f64,
    /// Maximum α (complex frequency shift) at the physical-domain interface; `≥ 0`.
    /// `0` disables the α term. CFS-PML uses `≈ π·f₀` to absorb evanescent and
    /// low-frequency/grazing energy (Roden & Gedney 2000). Set via [`Self::with_cfs_pml`].
    pub alpha_max: f64,
    /// Target reflection coefficient (e.g., 1e-6) used to *estimate* boundary
    /// performance via [`Self::theoretical_reflection`].
    ///
    /// It does **not** shape the absorbing profile. σ follows the k-Wave form
    /// `pml_alpha·(c/dx)·q^m` (`m = polynomial_order`, default 4), which
    /// carries no R₀ term, so tightening this
    /// value does not make the layer absorb more — raise `sigma_factor` or the
    /// PML thickness instead. Asserted by
    /// `target_reflection_does_not_enter_the_profile`; whether to adopt the
    /// Roden–Gedney `σ_max = −(m+1)c₀ln(R₀)/(2d)` grading in its place is
    /// tracked as KW-BND-099.
    pub target_reflection: f64,
    /// Enable grazing angle absorption.
    pub grazing_angle_absorption: bool,
    /// Suppress inner (low-index) z-PML cells for axisymmetric one-sided radial PML.
    pub radial_inner_z_transparent: bool,
}

impl Default for CPMLConfig {
    fn default() -> Self {
        let thickness = 20;
        Self {
            thickness,
            per_dimension: PerDimensionPML::uniform(thickness),
            polynomial_order: 4.0,
            sigma_factor: 3.0,
            per_dimension_alpha: PerDimensionAlpha::default(),
            // σ-only CPML by default (κ=1, α=0). These match the behavior that
            // was always effective: the prior 15.0/0.24 defaults were never read
            // by the profile kernel (dead config), and 0.24 is negligible vs the
            // physically-correct α_max ≈ π·f₀. CFS-PML is opt-in via with_cfs_pml.
            kappa_max: 1.0,
            alpha_max: 0.0,
            target_reflection: 1e-6,
            grazing_angle_absorption: true,
            radial_inner_z_transparent: false,
        }
    }
}

impl CPMLConfig {
    /// Create CPML configuration with uniform thickness.
    #[must_use]
    pub fn with_thickness(thickness: usize) -> Self {
        Self {
            thickness,
            per_dimension: PerDimensionPML::uniform(thickness),
            ..Default::default()
        }
    }

    /// Create CPML configuration with per-dimension thickness.
    #[must_use]
    pub fn with_per_dimension_thickness(x: usize, y: usize, z: usize) -> Self {
        let max_thickness = x.max(y).max(z);
        Self {
            thickness: max_thickness,
            per_dimension: PerDimensionPML::new(x, y, z),
            ..Default::default()
        }
    }

    /// Set per-dimension PML thickness (builder).
    #[must_use]
    pub fn with_pml_size(self, x: usize, y: usize, z: usize) -> Self {
        let max_thickness = x.max(y).max(z);
        Self {
            thickness: max_thickness,
            per_dimension: PerDimensionPML::new(x, y, z),
            ..self
        }
    }

    /// Set uniform sigma absorption factor (builder; k-Wave `pml_alpha` scalar).
    #[must_use]
    pub fn with_alpha(self, alpha: f64) -> Self {
        Self {
            sigma_factor: alpha,
            per_dimension_alpha: PerDimensionAlpha::uniform(alpha),
            ..self
        }
    }

    /// Enable complex-frequency-shifted PML (CFS-PML) with the given maxima (builder).
    ///
    /// Adds the graded real stretch `κ(q) = 1 + (κ_max−1)·q^m`
    /// (`m = polynomial_order`, default 4) and frequency shift
    /// `α(q) = α_max·(1−q)` to the σ-only CPML, reducing spurious reflections at
    /// grazing incidence and for evanescent/low-frequency energy. This affects the
    /// convolutional (FDTD) boundary path; the k-Wave split-field (PSTD) decay
    /// factors derive from σ alone and are unchanged.
    ///
    /// Measured at the shipping defaults (20-cell PML, `sigma_factor = 3.0`),
    /// 70° incidence, as a fraction of the direct peak:
    ///
    /// | configuration | reflection |
    /// |---|---|
    /// | σ-only (`κ=1, α=0`) | 6.84e-9 |
    /// | `κ=1, α=π·f₀` | **5.25e-9** (1.3×) |
    /// | `κ=1, α=4π·f₀` | 5.34e-6 (780× worse) |
    ///
    /// So the useful call is `with_cfs_pml_for_frequency(1.0, f0)` — κ left at 1
    /// (see [`Self::kappa_max`]; κ ≥ 5 is harmful) and α at the canonical
    /// Roden–Gedney `π·f₀`. The gain is modest, and α is sharply peaked: 4π·f₀
    /// is far worse than no α at all, so pass the real source frequency rather
    /// than an approximate scale.
    ///
    /// `kappa_max = 1`, `alpha_max = 0` reduces exactly to σ-only CPML.
    ///
    /// # Panics
    /// Panics if `kappa_max < 1.0` or `alpha_max < 0.0` (invalid CFS parameters).
    #[must_use]
    pub fn with_cfs_pml(self, kappa_max: f64, alpha_max: f64) -> Self {
        assert!(
            kappa_max >= 1.0,
            "with_cfs_pml: kappa_max must be >= 1.0, got {kappa_max}"
        );
        assert!(
            alpha_max >= 0.0,
            "with_cfs_pml: alpha_max must be >= 0.0, got {alpha_max}"
        );
        Self {
            kappa_max,
            alpha_max,
            ..self
        }
    }

    /// Enable CFS-PML choosing `alpha_max = π·f₀` from the dominant source
    /// frequency `f₀` (builder).
    ///
    /// `α_max ≈ π·f₀` is the canonical complex-frequency-shift for the CFS-PML
    /// (Roden & Gedney 2000): it places the shift pole near the source band so
    /// evanescent and grazing-incidence energy is absorbed without reflecting
    /// propagating waves. Equivalent to
    /// `self.with_cfs_pml(kappa_max, std::f64::consts::PI * center_frequency_hz)`.
    ///
    /// # Panics
    /// Panics if `kappa_max < 1.0` or `center_frequency_hz < 0.0`.
    #[must_use]
    pub fn with_cfs_pml_for_frequency(self, kappa_max: f64, center_frequency_hz: f64) -> Self {
        assert!(
            center_frequency_hz >= 0.0,
            "with_cfs_pml_for_frequency: center_frequency_hz must be >= 0.0, got {center_frequency_hz}"
        );
        self.with_cfs_pml(kappa_max, std::f64::consts::PI * center_frequency_hz)
    }

    /// Suppress inner z-PML cells for one-sided axisymmetric radial PML (builder).
    #[must_use]
    pub fn with_radial_inner_z_transparent(self) -> Self {
        Self {
            radial_inner_z_transparent: true,
            ..self
        }
    }

    /// Set per-dimension sigma absorption factors (builder; k-Wave `pml_alpha` vector).
    #[must_use]
    pub fn with_alpha_xyz(self, ax: f64, ay: f64, az: f64) -> Self {
        let max_alpha = ax.max(ay).max(az);
        Self {
            sigma_factor: max_alpha,
            per_dimension_alpha: PerDimensionAlpha::new(ax, ay, az),
            ..self
        }
    }

    /// Sigma factor for a specific dimension (respects `per_dimension_alpha`).
    /// # Errors
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    ///
    pub fn sigma_factor_for_dimension(&self, dim: usize) -> KwaversResult<f64> {
        self.per_dimension_alpha.get(dim)
    }

    /// PML thickness for a specific dimension (0=x, 1=y, 2=z).
    /// # Errors
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    ///
    pub fn thickness_for_dimension(&self, dim: usize) -> KwaversResult<usize> {
        self.per_dimension.get(dim)
    }

    /// Validate all configuration parameters.
    /// # Errors
    /// - Returns [`kwavers_core::error::KwaversError::Config`] if any parameter violates its constraint.
    ///
    pub fn validate(&self) -> KwaversResult<()> {
        if self.thickness == 0 {
            return Err(ConfigError::InvalidValue {
                parameter: "thickness".to_owned(),
                value: self.thickness.to_string(),
                constraint: "CPML thickness must be positive".to_owned(),
            }
            .into());
        }

        if self.per_dimension.x == 0 && self.per_dimension.y == 0 && self.per_dimension.z == 0 {
            return Err(ConfigError::InvalidValue {
                parameter: "per_dimension".to_owned(),
                value: format!(
                    "({}, {}, {})",
                    self.per_dimension.x, self.per_dimension.y, self.per_dimension.z
                ),
                constraint: "At least one per-dimension PML thickness must be positive".to_owned(),
            }
            .into());
        }

        if self.polynomial_order < 1.0 {
            return Err(ConfigError::InvalidValue {
                parameter: "polynomial_order".to_owned(),
                value: self.polynomial_order.to_string(),
                constraint: "Polynomial order must be >= 1.0".to_owned(),
            }
            .into());
        }

        if self.sigma_factor <= 0.0 {
            return Err(ConfigError::InvalidValue {
                parameter: "sigma_factor".to_owned(),
                value: self.sigma_factor.to_string(),
                constraint: "Sigma factor must be positive".to_owned(),
            }
            .into());
        }

        if self.kappa_max < 1.0 {
            return Err(ConfigError::InvalidValue {
                parameter: "kappa_max".to_owned(),
                value: self.kappa_max.to_string(),
                constraint: "Kappa max must be >= 1.0".to_owned(),
            }
            .into());
        }

        if self.alpha_max < 0.0 {
            return Err(ConfigError::InvalidValue {
                parameter: "alpha_max".to_owned(),
                value: self.alpha_max.to_string(),
                constraint: "Alpha max must be non-negative".to_owned(),
            }
            .into());
        }

        if self.target_reflection <= 0.0 || self.target_reflection >= 1.0 {
            return Err(ConfigError::InvalidValue {
                parameter: "target_reflection".to_owned(),
                value: self.target_reflection.to_string(),
                constraint: "Target reflection must be between 0 and 1".to_owned(),
            }
            .into());
        }

        Ok(())
    }

    /// Theoretical reflection coefficient for a given grazing angle.
    ///
    /// Uses maximum thickness across all dimensions.
    /// Reference: Collino & Tsogka (2001).
    ///
    /// # Reflection model
    ///
    /// Integrating the graded conductivity across the layer gives
    ///
    /// ```text
    /// R(θ) = exp(−2·cosθ·σ_max·L / ((m + 1)·c))
    /// ```
    ///
    /// with `L = thickness · dx` the layer depth in metres and
    /// `m = polynomial_order`. `σ_max` is taken as the Roden & Gedney
    /// R₀-derived value
    ///
    /// ```text
    /// σ_max = −(m + 1)·c·ln(R₀) / (2·L),   R₀ = target_reflection
    /// ```
    ///
    /// — the grading stated in the profiles module's governing theory —
    /// rather than the k-Wave `pml_alpha·(c/dx)` scale of the implemented
    /// profile. That choice makes the estimate exact at normal incidence
    /// by construction (`R(0) = R₀`) and degrades it as `R₀^cosθ` toward
    /// grazing. It remains an estimate of the design target, not of the
    /// shipped profile (see [`Self::target_reflection`] and KW-BND-099).
    /// A zero-thickness layer has no absorption length; the estimate then
    /// degenerates to `R₀` itself.
    #[must_use]
    pub fn theoretical_reflection(&self, cos_theta: f64, dx: f64, sound_speed: f64) -> f64 {
        let cos_theta = cos_theta.max(MIN_COS_THETA_FOR_REFLECTION);
        let m = self.polynomial_order;
        let layer_depth = self.per_dimension.max_thickness() as f64 * dx;
        if layer_depth <= 0.0 {
            return self.target_reflection;
        }
        let sigma_max =
            -(m + 1.0) * sound_speed * self.target_reflection.ln() / (2.0 * layer_depth);
        (-2.0 * cos_theta * sigma_max * layer_depth / ((m + 1.0) * sound_speed)).exp()
    }

    /// Theoretical reflection for a specific dimension.
    ///
    /// Same model as [`Self::theoretical_reflection`], with the layer depth
    /// taken from that dimension's thickness. Because `σ_max` is derived
    /// from the same depth, the depth cancels and every dimension reports
    /// the same estimate for a given angle; the per-dimension entry point
    /// is retained for call-site symmetry with the other per-dimension
    /// accessors.
    /// # Errors
    /// - Propagates any [`kwavers_core::error::KwaversError`] returned by called functions.
    ///
    pub fn theoretical_reflection_for_dimension(
        &self,
        dim: usize,
        cos_theta: f64,
        dx: f64,
        sound_speed: f64,
    ) -> KwaversResult<f64> {
        let cos_theta = cos_theta.max(MIN_COS_THETA_FOR_REFLECTION);
        let m = self.polynomial_order;
        let layer_depth = self.per_dimension.get(dim)? as f64 * dx;
        if layer_depth <= 0.0 {
            return Ok(self.target_reflection);
        }
        let sigma_max =
            -(m + 1.0) * sound_speed * self.target_reflection.ln() / (2.0 * layer_depth);
        Ok((-2.0 * cos_theta * sigma_max * layer_depth / ((m + 1.0) * sound_speed)).exp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn cfs_pml_for_frequency_sets_alpha_to_pi_f0() {
        let f0 = 1.5e6;
        let cfg = CPMLConfig::default().with_cfs_pml_for_frequency(10.0, f0);
        assert!(
            (cfg.alpha_max - PI * f0).abs() / (PI * f0) < 1e-12,
            "alpha_max {} should equal π·f₀ = {}",
            cfg.alpha_max,
            PI * f0
        );
        assert!((cfg.kappa_max - 10.0).abs() < 1e-12);
        cfg.validate().expect("π·f₀ CFS config must be valid");
    }

    /// With the R₀-derived `σ_max`, the reflection estimate must be exact
    /// at normal incidence: `R(0) = R₀ = target_reflection`. The previous
    /// formula multiplied `target_reflection` in as a prefactor over an
    /// exponent of ≈ −3×10⁶ at these defaults and returned exactly 0.0.
    #[test]
    fn theoretical_reflection_at_normal_incidence_equals_target() {
        let cfg = CPMLConfig::default();
        let r = cfg.theoretical_reflection(1.0, 1e-3, 1500.0);
        let r0 = cfg.target_reflection;
        assert!(
            (r - r0).abs() / r0 < 1e-9,
            "R(0) = {r:e} should equal R0 = {r0:e}"
        );
    }

    /// The exponent is linear in `cosθ`, so `R(θ) = R₀^cosθ`: at
    /// `cosθ = 0.5` the estimate is `sqrt(R₀)`, for the aggregate and the
    /// per-dimension entry point alike.
    #[test]
    fn theoretical_reflection_scales_as_r0_pow_cos_theta() {
        let cfg = CPMLConfig::default();
        let r0 = cfg.target_reflection;
        let expected = r0.sqrt();
        let r = cfg.theoretical_reflection(0.5, 1e-3, 1500.0);
        assert!(
            (r - expected).abs() / expected < 1e-9,
            "R(60°) = {r:e} should equal sqrt(R0) = {expected:e}"
        );
        for dim in 0..3 {
            let rd = cfg
                .theoretical_reflection_for_dimension(dim, 1.0, 1e-3, 1500.0)
                .expect("dimension in range");
            assert!(
                (rd - r0).abs() / r0 < 1e-9,
                "R_dim{dim}(0) = {rd:e} should equal R0 = {r0:e}"
            );
        }
    }

    #[test]
    fn cfs_pml_for_frequency_zero_reduces_to_sigma_only() {
        // f₀ = 0 ⇒ α_max = 0, i.e. σ-only CPML with the chosen κ.
        let cfg = CPMLConfig::default().with_cfs_pml_for_frequency(1.0, 0.0);
        assert_eq!(cfg.alpha_max, 0.0);
        assert_eq!(cfg.kappa_max, 1.0);
    }
}
