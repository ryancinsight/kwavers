//! CPMLConfig struct, Default, constructors, and computed methods.

use super::per_dimension::{PerDimensionAlpha, PerDimensionPML};
use kwavers_core::error::{ConfigError, KwaversResult};
use serde::{Deserialize, Serialize};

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
    /// Legacy summary (resolved from the maximum of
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
    /// Design reflection target (e.g., 1e-6), retained for configuration compatibility.
    ///
    /// The active k-Wave grading and its theoretical estimate use per-axis
    /// damping and thickness. A target-based conductivity calibration is tracked
    /// in KW-BND-099.
    pub target_reflection: f64,
    /// Enable grazing angle absorption.
    pub grazing_angle_absorption: bool,
    /// Suppress inner (low-index) z-PML cells for axisymmetric one-sided radial PML.
    pub radial_inner_z_transparent: bool,
}

impl Default for CPMLConfig {
    fn default() -> Self {
        let thickness = Self::DEFAULT_THICKNESS;
        Self {
            thickness,
            per_dimension: PerDimensionPML::uniform(thickness),
            polynomial_order: 4.0,
            sigma_factor: Self::DEFAULT_ALPHA,
            per_dimension_alpha: PerDimensionAlpha::uniform(Self::DEFAULT_ALPHA),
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
    const DEFAULT_ALPHA: f64 = 3.0;
    /// Native layer width before geometry resolution.
    pub const DEFAULT_THICKNESS: usize = 20;

    pub(crate) fn axis_limit(n: usize) -> usize {
        n.saturating_sub(2) / 2
    }

    /// Uniform default and upper limit, ignoring inactive axes.
    #[must_use]
    pub fn thickness_limits(shape: [usize; 3]) -> (usize, usize) {
        let limit = shape
            .into_iter()
            .filter(|&n| n > 1)
            .map(Self::axis_limit)
            .min()
            .unwrap_or(0);
        (Self::DEFAULT_THICKNESS.min(limit), limit)
    }

    /// For automatic solver setup, omit the layer when no requested strip
    /// fits. Explicit boundary construction still requires a usable face.
    ///
    /// # Errors
    /// Invalid grids and invalid damping remain errors even on tiny grids.
    pub fn resolved_if_supported(&self, shape: [usize; 3]) -> KwaversResult<Option<Self>> {
        let requested = [
            self.per_dimension.x,
            self.per_dimension.y,
            self.per_dimension.z,
        ];
        if !shape.contains(&0)
            && shape
                .into_iter()
                .zip(requested)
                .all(|(n, t)| t == 0 || Self::axis_limit(n) == 0)
        {
            self.validate()?;
            log::warn!("No requested CPML strip fits {shape:?}, omitting automatic absorption");
            return Ok(None);
        }
        self.resolved(shape).map(Some)
    }

    /// Preserve two interior planes per active axis. Resolve before allocating
    /// either convolution memory or split-field profiles.
    /// # Errors
    /// Rejects invalid parameters and domains without a usable absorbing face.
    pub fn resolved(&self, shape: [usize; 3]) -> KwaversResult<Self> {
        self.validate()?;
        let mut widths = [0; 3];
        let mut active = false;
        for (axis, n) in shape.into_iter().enumerate() {
            let requested = self.thickness_for_dimension(axis)?;
            let width = requested.min(Self::axis_limit(n));
            if n > 1 && width != requested {
                log::warn!("CPML axis {axis}, length {n}: reducing width {requested} to {width}");
            }
            widths[axis] = width;
            active |= width > 0 && self.sigma_factor_for_dimension(axis)? > 0.0;
        }
        if !active || shape.contains(&0) {
            return Err(ConfigError::InvalidValue {
                parameter: "CPML geometry".to_owned(),
                value: format!("{shape:?}, widths {widths:?}"),
                constraint: "Require a nonempty grid and at least one damped face".to_owned(),
            }
            .into());
        }
        let mut config = self.clone().with_pml_size(widths[0], widths[1], widths[2]);
        // Old serialized defaults held scalar 3 and effective axes [2; 3].
        // Preserve the actual coefficients used by saved simulations.
        let a = &self.per_dimension_alpha;
        config.sigma_factor = a.x.max(a.y).max(a.z);
        if config.sigma_factor.to_bits() != self.sigma_factor.to_bits() {
            log::warn!(
                "CPML retaining saved axis damping and updating legacy sigma_factor to {}",
                config.sigma_factor
            );
        }
        Ok(config)
    }

    /// Restore the k-Wave quartic sigma-only profile, preserving geometry.
    #[must_use]
    pub fn with_kwave_profile(self) -> Self {
        Self {
            polynomial_order: 4.0,
            ..self.with_alpha(2.0).with_cfs_pml(1.0, 0.0)
        }
    }

    /// Select the grading exponent without changing the peak damping.
    /// The default is quartic. Higher orders reduce damping near the interface
    /// but also reduce integrated attenuation at fixed thickness.
    #[must_use]
    pub fn with_polynomial_order(self, order: f64) -> Self {
        Self {
            polynomial_order: order,
            ..self
        }
    }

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

        if !self.polynomial_order.is_finite() || self.polynomial_order < 1.0 {
            return Err(ConfigError::InvalidValue {
                parameter: "polynomial_order".to_owned(),
                value: self.polynomial_order.to_string(),
                constraint: "Polynomial order must be finite and >= 1.0".to_owned(),
            }
            .into());
        }

        let mut peak = 0.0_f64;
        for axis in 0..3 {
            let alpha = self.sigma_factor_for_dimension(axis)?;
            if !alpha.is_finite() || alpha < 0.0 {
                return Err(ConfigError::InvalidValue {
                    parameter: format!("per_dimension_alpha[{axis}]"),
                    value: alpha.to_string(),
                    constraint: "Require finite nonnegative damping".to_owned(),
                }
                .into());
            }
            peak = peak.max(alpha);
        }
        if peak <= 0.0 || !self.sigma_factor.is_finite() || self.sigma_factor <= 0.0 {
            return Err(ConfigError::InvalidValue {
                parameter: "sigma_factor".to_owned(),
                value: self.sigma_factor.to_string(),
                constraint:
                    "Require a finite positive legacy scalar and at least one positive axis"
                        .to_owned(),
            }
            .into());
        }

        if !self.kappa_max.is_finite() || self.kappa_max < 1.0 {
            return Err(ConfigError::InvalidValue {
                parameter: "kappa_max".to_owned(),
                value: self.kappa_max.to_string(),
                constraint: "Kappa max must be >= 1.0".to_owned(),
            }
            .into());
        }

        if !self.alpha_max.is_finite() || self.alpha_max < 0.0 {
            return Err(ConfigError::InvalidValue {
                parameter: "alpha_max".to_owned(),
                value: self.alpha_max.to_string(),
                constraint: "Alpha max must be non-negative".to_owned(),
            }
            .into());
        }

        if !self.target_reflection.is_finite()
            || self.target_reflection <= 0.0
            || self.target_reflection >= 1.0
        {
            return Err(ConfigError::InvalidValue {
                parameter: "target_reflection".to_owned(),
                value: self.target_reflection.to_string(),
                constraint: "Target reflection must be between 0 and 1".to_owned(),
            }
            .into());
        }

        Ok(())
    }

    /// Theoretical amplitude reflection for the thickest PML axis.
    ///
    /// The input is the cosine of the angle from the axis normal. When
    /// multiple axes have the maximum thickness, this uses the smallest
    /// damping factor among them.
    ///
    /// The Collino–Tsogka (2001) continuous, conductivity-only model is
    /// `R(θ) = exp(−2·cosθ·σ_max·L / ((m+1)·c))`. For k-Wave grading,
    /// `σ_max = pml_alpha·c/dx` and `L = thickness·dx`, so the spacing and
    /// speed cancel. Zero thickness or grazing incidence gives `R = 1`.
    #[must_use]
    pub fn theoretical_reflection(&self, cos_theta: f64, _dx: f64, _sound_speed: f64) -> f64 {
        let thickness = self.per_dimension.max_thickness();
        let pml_alpha = [
            (self.per_dimension.x, self.per_dimension_alpha.x),
            (self.per_dimension.y, self.per_dimension_alpha.y),
            (self.per_dimension.z, self.per_dimension_alpha.z),
        ]
        .into_iter()
        .filter(|&(cells, _)| cells == thickness)
        .map(|(_, alpha)| alpha)
        .fold(f64::INFINITY, f64::min);
        self.reflection_from_profile(cos_theta, thickness, pml_alpha)
    }

    /// Theoretical amplitude reflection for an axis (0=x, 1=y, 2=z).
    ///
    /// Uses the model in [`Self::theoretical_reflection`] with the specified
    /// axis's thickness and damping factor.
    ///
    /// # Errors
    /// Returns an error when the axis index is out of range.
    pub fn theoretical_reflection_for_dimension(
        &self,
        dim: usize,
        cos_theta: f64,
        _dx: f64,
        _sound_speed: f64,
    ) -> KwaversResult<f64> {
        let thickness = self.per_dimension.get(dim)?;
        let pml_alpha = self.sigma_factor_for_dimension(dim)?;
        Ok(self.reflection_from_profile(cos_theta, thickness, pml_alpha))
    }

    fn reflection_from_profile(&self, cos_theta: f64, thickness: usize, pml_alpha: f64) -> f64 {
        let cos_theta = cos_theta.clamp(0.0, 1.0);
        if thickness == 0 || cos_theta == 0.0 {
            return 1.0;
        }
        (-2.0 * cos_theta * pml_alpha * thickness as f64 / (self.polynomial_order + 1.0)).exp()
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

    #[test]
    fn theoretical_reflection_at_default_normal_incidence() {
        let config = CPMLConfig::default();
        let expected = (-24.0_f64).exp();
        let actual = config.theoretical_reflection(1.0, 1e-3, 1500.0);
        assert!((actual - expected).abs() / expected < 1e-12);
    }

    #[test]
    fn theoretical_reflection_uses_weakest_damping_for_tied_thickest_axes() {
        let config = CPMLConfig::default()
            .with_pml_size(5, 5, 4)
            .with_alpha_xyz(6.0, 2.0, 1.0);
        let expected = (-4.0_f64).exp();
        let actual = config.theoretical_reflection(1.0, 1e-3, 1500.0);
        assert!((actual - expected).abs() / expected < 1e-12);
    }

    #[test]
    fn polynomial_order_must_be_finite() {
        for polynomial_order in [f64::NAN, f64::INFINITY] {
            let config = CPMLConfig {
                polynomial_order,
                ..CPMLConfig::default()
            };
            assert!(config.validate().is_err());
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

#[test]
fn legacy_profiles_preserve_axis_values() {
    let saved = CPMLConfig {
        sigma_factor: 3.0,
        ..CPMLConfig::default().with_alpha(2.0)
    };
    let cfg = saved.resolved([64, 64, 1]).unwrap();
    assert_eq!(cfg.sigma_factor.to_bits(), 2.0_f64.to_bits());
    let kw = cfg
        .with_polynomial_order(5.0)
        .with_cfs_pml(2.0, 100.0)
        .with_kwave_profile();
    assert_eq!(kw.polynomial_order.to_bits(), 4.0_f64.to_bits());
    assert_eq!(kw.kappa_max.to_bits(), 1.0_f64.to_bits());
    assert_eq!(kw.alpha_max.to_bits(), 0.0_f64.to_bits());
    assert_eq!(kw.per_dimension_alpha.x.to_bits(), 2.0_f64.to_bits());
}

#[test]
fn optional_absorption_preserves_valid_axes_and_rejects_invalid_parameters() {
    let cfg = CPMLConfig::with_per_dimension_thickness(10, 0, 10);
    assert!(cfg.resolved_if_supported([3, 3, 3]).unwrap().is_none());
    assert!(cfg.resolved_if_supported([3, 12, 3]).unwrap().is_none());
    let active = cfg.resolved_if_supported([3, 3, 32]).unwrap().unwrap();
    assert_eq!(active.per_dimension.z, 10);
    assert!(cfg.resolved([3, 3, 3]).is_err());
    assert!(cfg.resolved_if_supported([0, 3, 3]).is_err());
    assert!(cfg
        .with_alpha_xyz(-1.0, 2.0, 2.0)
        .resolved_if_supported([3, 3, 3])
        .is_err());
}
