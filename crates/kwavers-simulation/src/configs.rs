//! Focused configuration types for simulation solver orchestration.
//!
//! These config structs replace the scattered field-setter pattern on the Python
//! `Simulation` class. Each config bundles all parameters relevant to one
//! simulation concern (PML boundary, Helmholtz wavenumber, nonlinear acoustics,
//! thermal coupling) so the solver dispatch can accept a small number of
//! well-typed config objects instead of 20+ loose parameters.

use kwavers_solver::forward::pstd::config::PowerLawDispersion;
use serde::{Deserialize, Serialize};

// ============================================================================
// PmlConfig — PML absorbing boundary configuration
// ============================================================================

/// PML (perfectly matched layer) absorbing boundary configuration.
///
/// Controls the thickness, absorption profile, and placement of convolutional
/// perfectly matched layers at domain boundaries. Equivalent to k-Wave's
/// `PMLSize`, `PMLInside`, and `PMLAlpha` settings.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PmlConfig {
    /// Uniform PML thickness (grid cells on each face).
    /// `None` means auto-compute from grid dimensions (default 20).
    pub size: Option<usize>,
    /// Per-axis PML thickness `(x, y, z)` for k-Wave parity.
    /// When set, takes precedence over `size` for per-dimension control.
    pub size_xyz: Option<(usize, usize, usize)>,
    /// Whether PML is inside the computational domain (`true`) or padded
    /// outside it (`false`). Default: `true` (k-Wave default).
    pub inside: bool,
    /// Per-dimension PML absorption factor (k-Wave `pml_alpha`).
    /// `None` means use the CPML default. Set to `Some((ax, ay, az))` to
    /// control the absorption ramp steepness per axis.
    pub alpha_xyz: Option<(f64, f64, f64)>,
}

impl Default for PmlConfig {
    fn default() -> Self {
        Self {
            size: None,
            size_xyz: None,
            inside: true,
            alpha_xyz: None,
        }
    }
}

impl PmlConfig {
    /// Builder: set uniform PML thickness.
    #[must_use]
    pub fn with_size(mut self, size: usize) -> Self {
        self.size = Some(size);
        self.size_xyz = None;
        self
    }

    /// Builder: set per-axis PML thickness.
    #[must_use]
    pub fn with_size_xyz(mut self, x: usize, y: usize, z: usize) -> Self {
        self.size = Some(x.max(y).max(z));
        self.size_xyz = Some((x, y, z));
        self
    }

    /// Builder: set PML inside the domain.
    #[must_use]
    pub fn with_inside(mut self, inside: bool) -> Self {
        self.inside = inside;
        self
    }

    /// Builder: set uniform PML absorption factor.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha_xyz = Some((alpha, alpha, alpha));
        self
    }

    /// Builder: set per-axis PML absorption factors.
    #[must_use]
    pub fn with_alpha_xyz(mut self, ax: f64, ay: f64, az: f64) -> Self {
        self.alpha_xyz = Some((ax, ay, az));
        self
    }

    /// Compute the effective PML thickness in cells, clamping to domain limits.
    #[must_use]
    pub fn effective_thickness(&self, nx: usize, ny: usize, nz: usize) -> (usize, usize) {
        let (default, max_allowed) =
            kwavers_boundary::cpml::CPMLConfig::thickness_limits([nx, ny, nz]);
        let thickness = self.size.unwrap_or(default).min(max_allowed);
        (thickness, max_allowed)
    }

    fn requested_cpml(&self) -> Option<kwavers_boundary::cpml::CPMLConfig> {
        use kwavers_boundary::cpml::CPMLConfig;
        let t = self.size.unwrap_or(CPMLConfig::DEFAULT_THICKNESS);
        let (x, y, z) = self.size_xyz.unwrap_or((t, t, t));
        if (x, y, z) == (0, 0, 0) {
            return None;
        }
        let mut cfg = CPMLConfig::with_per_dimension_thickness(x, y, z);
        if let Some((ax, ay, az)) = self.alpha_xyz {
            cfg = cfg.with_alpha_xyz(ax, ay, az);
        }
        Some(cfg)
    }

    pub(crate) fn acoustic_cpml(
        &self,
        shape: [usize; 3],
    ) -> kwavers_core::error::KwaversResult<Option<kwavers_boundary::cpml::CPMLConfig>> {
        if self.alpha_is_zero() {
            return Ok(None);
        }
        let Some(cfg) = self.requested_cpml() else {
            return Ok(None);
        };
        cfg.resolved_if_supported(shape)
    }

    /// Size the computational grid before limiting exterior strips.
    /// Returns the boundary, padded shape and source/sensor offset together.
    /// # Errors
    /// Returns a configuration error for invalid damping or unrepresentable geometry.
    pub fn pstd_layout(
        &self,
        shape: [usize; 3],
        radial: bool,
    ) -> kwavers_core::error::KwaversResult<(
        Option<kwavers_boundary::cpml::CPMLConfig>,
        [usize; 3],
        [usize; 3],
    )> {
        use kwavers_core::error::KwaversError;
        if self.inside {
            return Ok((self.acoustic_cpml(shape)?, shape, [0; 3]));
        }
        let Some(mut cfg) = self.requested_cpml() else {
            return Ok((None, shape, [0; 3]));
        };
        if !self.alpha_is_zero() {
            cfg.validate()?;
        }
        let mut padded = shape;
        let mut offset = [0; 3];
        let overflow = || {
            KwaversError::InvalidInput("CPML padded grid exceeds addressable storage".to_owned())
        };
        for axis in 0..3 {
            if shape[axis] <= 1 || (radial && axis == 1) {
                continue;
            }
            let mut width = cfg.thickness_for_dimension(axis)?;
            if radial && axis == 2 {
                // The strip memory still reserves two disjoint halves.
                width = width.min(shape[axis].saturating_sub(2));
            } else {
                offset[axis] = width;
            }
            padded[axis] = shape[axis]
                .checked_add(width)
                .and_then(|n| n.checked_add(offset[axis]))
                .ok_or_else(overflow)?;
        }
        padded
            .iter()
            .try_fold(8_usize, |bytes, &n| bytes.checked_mul(n))
            .filter(|&bytes| isize::try_from(bytes).is_ok())
            .ok_or_else(overflow)?;
        // A transparent padded domain is useful as a reference run.
        if self.alpha_is_zero() {
            return Ok((None, padded, offset));
        }
        if radial {
            cfg = cfg.with_radial_inner_z_transparent();
            cfg.per_dimension.y = 0;
        }
        Ok((Some(cfg.resolved(padded)?), padded, offset))
    }

    /// True if the alpha factors are all zero (effectively no PML absorption).
    #[must_use]
    pub fn alpha_is_zero(&self) -> bool {
        self.alpha_xyz
            .map(|(ax, ay, az)| ax == 0.0 && ay == 0.0 && az == 0.0)
            .unwrap_or(false)
    }
}

// ============================================================================
// HelmholtzConfig — Helmholtz frequency-domain solver configuration
// ============================================================================

/// Helmholtz frequency-domain solver configuration.
///
/// Controls the wavenumber derivation for Helmholtz/BEM solvers, decoupling
/// the frequency-domain solve from the time step `dt`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct HelmholtzConfig {
    /// Source frequency in hertz for wavenumber derivation.
    /// `k = 2π · frequency / cₘₐₓ`.
    /// Helmholtz requires a frequency. Rayleigh–Sommerfeld uses the transducer
    /// frequency when this override is absent. BEM can derive its wavenumber
    /// from the time step when no frequency is configured.
    pub frequency: Option<f64>,
}

impl HelmholtzConfig {
    /// Builder: set the Helmholtz frequency.
    #[must_use]
    pub fn with_frequency(mut self, frequency_hz: f64) -> Self {
        self.frequency = Some(frequency_hz);
        self
    }

    /// Builder: set the Helmholtz frequency from a typed SI [`aequitas::systems::si::quantities::Frequency`].
    #[must_use]
    pub fn with_frequency_typed(
        self,
        frequency: aequitas::systems::si::quantities::Frequency<f64>,
    ) -> Self {
        self.with_frequency(frequency.into_base())
    }

    /// Return the configured Helmholtz frequency as a typed SI [`aequitas::systems::si::quantities::Frequency`].
    #[must_use]
    pub fn frequency_typed(&self) -> Option<aequitas::systems::si::quantities::Frequency<f64>> {
        self.frequency
            .map(aequitas::systems::si::quantities::Frequency::from_base)
    }
}

// ============================================================================
// NonlinearConfig — Nonlinear acoustics configuration
// ============================================================================

/// Nonlinear acoustics configuration.
///
/// Controls the Westervelt nonlinear source term and power-law absorption
/// parameters. Equivalent to k-Wave's `medium.BonA` (nonlinearity) and
/// `medium.alpha_coeff` / `medium.alpha_power` (absorption).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NonlinearConfig {
    /// Enable the Westervelt nonlinear source term in time-domain solvers.
    pub enabled: bool,
    /// Medium absorption coefficient [dB/(MHz^y·cm)] — k-Wave convention.
    /// `0.0` means lossless propagation.
    pub alpha_coeff: f64,
    /// Medium absorption power-law exponent (k-Wave default: 1.5 for tissue).
    pub alpha_power: f64,
    /// Whether the power law carries its Kramers–Kronig dispersion (k-Wave's
    /// default) or absorbs without it (k-Wave `alpha_mode = 'no_dispersion'`),
    /// which also admits `alpha_power = 1`. Absent from a serialized
    /// configuration, it is the causal form.
    #[serde(default)]
    pub power_law_dispersion: PowerLawDispersion,
}

impl Default for NonlinearConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            alpha_coeff: 0.0,
            alpha_power: 1.5,
            power_law_dispersion: PowerLawDispersion::Causal,
        }
    }
}

impl NonlinearConfig {
    /// Builder: enable the Westervelt nonlinear term.
    #[must_use]
    pub fn with_enabled(mut self) -> Self {
        self.enabled = true;
        self
    }

    /// Builder: set absorption coefficient [dB/(MHz^y·cm)].
    #[must_use]
    pub fn with_alpha_coeff(mut self, coeff: f64) -> Self {
        self.alpha_coeff = coeff;
        self
    }

    /// Builder: set absorption power-law exponent.
    #[must_use]
    pub fn with_alpha_power(mut self, power: f64) -> Self {
        self.alpha_power = power;
        self
    }

    /// Builder: select causal dispersion or absorption without it.
    #[must_use]
    pub fn with_power_law_dispersion(mut self, dispersion: PowerLawDispersion) -> Self {
        self.power_law_dispersion = dispersion;
        self
    }
}

// ============================================================================
// PoroelasticConfig — Biot poroelastic material configuration
// ============================================================================

/// Biot poroelastic material configuration.
///
/// Provides poroelastic-specific material properties for the Biot time-domain
/// solver. When `None` on a run request, the dispatch derives sensible defaults
/// from the `Medium` trait (frame moduli for `porosity` and `tortuosity`) and
/// SSOT constants (water density, viscosity, bulk modulus).
///
/// # Defaults (soft tissue / water-saturated)
///
/// | Parameter | Default | Unit |
/// |-----------|---------|------|
/// | `porosity` | 0.15 | — |
/// | `permeability` | 1e-11 | m² |
/// | `tortuosity` | computed from porosity | — |
/// | `fluid_density` | DENSITY_WATER_NOMINAL | kg/m³ |
/// | `fluid_bulk_modulus` | 2.25e9 | Pa |
/// | `fluid_viscosity` | VISCOSITY_WATER | Pa·s |
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PoroelasticConfig {
    /// Porosity (0 < φ < 1).
    pub porosity: f64,
    /// Intrinsic permeability in square metres.
    pub permeability: f64,
    /// Tortuosity (α ≥ 1).  Derived from porosity when `None`:
    /// `tortuosity = 1.0 / porosity.sqrt()`.
    pub tortuosity: Option<f64>,
    /// Fluid density [kg/m³].
    pub fluid_density: f64,
    /// Fluid bulk modulus in pascals.
    pub fluid_bulk_modulus: f64,
    /// Fluid dynamic viscosity [Pa·s].
    pub fluid_viscosity: f64,
}

impl Default for PoroelasticConfig {
    fn default() -> Self {
        Self {
            porosity: 0.15,
            permeability: 1e-11,
            tortuosity: None,
            fluid_density: 1000.0,
            fluid_bulk_modulus: 2.25e9,
            fluid_viscosity: 0.001,
        }
    }
}

impl PoroelasticConfig {
    /// Builder: set porosity.
    #[must_use]
    pub fn with_porosity(mut self, porosity: f64) -> Self {
        self.porosity = porosity;
        self
    }

    /// Builder: set permeability in square metres.
    #[must_use]
    pub fn with_permeability(mut self, permeability: f64) -> Self {
        self.permeability = permeability;
        self
    }

    /// Builder: set explicit tortuosity (overrides porosity-derived default).
    #[must_use]
    pub fn with_tortuosity(mut self, tortuosity: f64) -> Self {
        self.tortuosity = Some(tortuosity);
        self
    }

    /// Builder: set fluid properties in one call.
    #[must_use]
    pub fn with_fluid(mut self, density: f64, bulk_modulus: f64, viscosity: f64) -> Self {
        self.fluid_density = density;
        self.fluid_bulk_modulus = bulk_modulus;
        self.fluid_viscosity = viscosity;
        self
    }

    /// Effective tortuosity — explicit or porosity-derived.
    #[must_use]
    pub fn effective_tortuosity(&self) -> f64 {
        self.tortuosity
            .unwrap_or_else(|| 1.0 / self.porosity.sqrt())
    }
}

// ============================================================================
// ThermalConfig — Acoustic→thermal coupling configuration
// ============================================================================

/// Acoustic→thermal coupling configuration for PSTD-thermal co-simulation.
///
/// Drives a coupled PSTD acoustic + Pennes bioheat simulation. The acoustic
/// volumetric heat source Q = 2α·c·e [W/m³] (Nyborg 1981) is computed from
/// PSTD pressure/velocity fields and passed to the thermal diffusion solver.
///
/// # Thermal properties (defaults: soft tissue, ICRU Report 44)
///
/// | Parameter | Default | Unit |
/// |-----------|---------|------|
/// | `thermal_conductivity` | 0.5 | W/(m·K) |
/// | `density` | 1000.0 | kg/m³ |
/// | `specific_heat` | 3600.0 | J/(kg·K) |
/// | `perfusion_rate` | 5e-3 | 1/s |
/// | `blood_density` | 1050.0 | kg/m³ |
/// | `blood_specific_heat` | 3840.0 | J/(kg·K) |
/// | `arterial_temperature_c` | 37.0 | °C |
/// | `initial_temperature_c` | 37.0 | °C |
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ThermalConfig {
    /// Thermal conductivity k [W/(m·K)].
    pub thermal_conductivity: f64,
    /// Tissue density ρ [kg/m³].
    pub density: f64,
    /// Tissue specific heat capacity cp [J/(kg·K)].
    pub specific_heat: f64,
    /// Enable Pennes bioheat (perfusion + metabolic) terms.
    pub enable_bioheat: bool,
    /// Blood perfusion rate w_b [1/s].
    pub perfusion_rate: f64,
    /// Blood density ρ_b [kg/m³].
    pub blood_density: f64,
    /// Blood specific heat c_b [J/(kg·K)].
    pub blood_specific_heat: f64,
    /// Arterial blood temperature [°C].
    pub arterial_temperature_c: f64,
    /// Metabolic heat generation Q_m [W/m³].
    pub metabolic_heat: f64,
    /// Initial tissue temperature [°C].
    pub initial_temperature_c: f64,
    /// Track CEM43 thermal dose field.
    pub track_thermal_dose: bool,
    /// Center frequency in hertz for α(ω_c) computation.
    pub center_frequency_hz: f64,
    /// Acoustic steps per thermal update (≥ 1).
    pub n_acoustic_per_thermal: usize,
    /// Thermal time step in seconds. `None` uses `n_acoustic_per_thermal * dt_acoustic`.
    pub dt_thermal: Option<f64>,
}

impl Default for ThermalConfig {
    fn default() -> Self {
        Self {
            thermal_conductivity: 0.5,
            density: 1000.0,
            specific_heat: 3600.0,
            enable_bioheat: false,
            perfusion_rate: 5e-3,
            blood_density: 1050.0,
            blood_specific_heat: 3840.0,
            arterial_temperature_c: 37.0,
            metabolic_heat: 0.0,
            initial_temperature_c: 37.0,
            track_thermal_dose: true,
            center_frequency_hz: 1.0e6,
            n_acoustic_per_thermal: 1,
            dt_thermal: None,
        }
    }
}

impl ThermalConfig {
    /// Builder: set the center frequency for absorption evaluation.
    #[must_use]
    pub fn with_center_frequency(mut self, freq_hz: f64) -> Self {
        self.center_frequency_hz = freq_hz;
        self
    }

    /// Builder: set the center frequency from a typed SI [`aequitas::systems::si::quantities::Frequency`].
    #[must_use]
    pub fn with_center_frequency_typed(
        self,
        freq: aequitas::systems::si::quantities::Frequency<f64>,
    ) -> Self {
        self.with_center_frequency(freq.into_base())
    }

    /// Arterial blood temperature as a typed SI [`aequitas::systems::si::quantities::ThermodynamicTemperature`].
    #[must_use]
    pub fn arterial_temperature_typed(
        &self,
    ) -> aequitas::systems::si::quantities::ThermodynamicTemperature<f64> {
        aequitas::systems::si::quantities::ThermodynamicTemperature::from_affine_unit::<
            aequitas::systems::si::units::DegreeCelsius,
        >(self.arterial_temperature_c)
    }

    /// Initial tissue temperature as a typed SI [`aequitas::systems::si::quantities::ThermodynamicTemperature`].
    #[must_use]
    pub fn initial_temperature_typed(
        &self,
    ) -> aequitas::systems::si::quantities::ThermodynamicTemperature<f64> {
        aequitas::systems::si::quantities::ThermodynamicTemperature::from_affine_unit::<
            aequitas::systems::si::units::DegreeCelsius,
        >(self.initial_temperature_c)
    }

    /// Center frequency as a typed SI [`aequitas::systems::si::quantities::Frequency`].
    #[must_use]
    pub fn center_frequency_typed(&self) -> aequitas::systems::si::quantities::Frequency<f64> {
        aequitas::systems::si::quantities::Frequency::from_base(self.center_frequency_hz)
    }

    /// Thermal time step as a typed SI [`aequitas::systems::si::quantities::Time`], if explicitly set.
    #[must_use]
    pub fn dt_thermal_typed(&self) -> Option<aequitas::systems::si::quantities::Time<f64>> {
        self.dt_thermal
            .map(aequitas::systems::si::quantities::Time::from_base)
    }

    /// Builder: enable bioheat (Pennes perfusion) terms.
    #[must_use]
    pub fn with_bioheat(mut self) -> Self {
        self.enable_bioheat = true;
        self
    }

    /// Builder: set thermal material properties.
    #[must_use]
    pub fn with_material(mut self, k: f64, rho: f64, cp: f64) -> Self {
        self.thermal_conductivity = k;
        self.density = rho;
        self.specific_heat = cp;
        self
    }

    /// Builder: set acoustic/thermal step ratio.
    #[must_use]
    pub fn with_steps_per_thermal(mut self, n: usize) -> Self {
        self.n_acoustic_per_thermal = n;
        self
    }

    /// Builder: disable thermal dose tracking.
    #[must_use]
    pub fn without_dose(mut self) -> Self {
        self.track_thermal_dose = false;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pml_config_effective_thickness_clamps_to_domain() {
        let cfg = PmlConfig::default().with_size(100);
        let (thickness, max_allowed) = cfg.effective_thickness(32, 32, 32);
        // max_allowed = (32 - 2) / 2 = 15
        assert_eq!(max_allowed, 15);
        assert_eq!(thickness, 15); // clamped from 100 to 15
    }

    #[test]
    fn pml_config_alpha_is_zero_detection() {
        let cfg = PmlConfig::default().with_alpha(0.0);
        assert!(cfg.alpha_is_zero());

        let cfg2 = PmlConfig::default().with_alpha(2.0);
        assert!(!cfg2.alpha_is_zero());
    }

    #[test]
    fn nonlinear_config_builder_chaining() {
        let cfg = NonlinearConfig::default()
            .with_enabled()
            .with_alpha_coeff(0.75)
            .with_alpha_power(1.5);
        assert!(cfg.enabled);
        assert!((cfg.alpha_coeff - 0.75).abs() < 1e-12);
        assert!((cfg.alpha_power - 1.5).abs() < 1e-12);
        assert_eq!(cfg.power_law_dispersion, PowerLawDispersion::Causal);
        let omitted = cfg.with_power_law_dispersion(PowerLawDispersion::Omitted);
        assert_eq!(omitted.power_law_dispersion, PowerLawDispersion::Omitted);
    }

    /// A configuration serialized before the dispersion field existed keeps
    /// the causal form.
    #[test]
    fn nonlinear_config_without_dispersion_deserializes_as_causal() {
        let cfg: NonlinearConfig =
            serde_json::from_str(r#"{"enabled":false,"alpha_coeff":0.5,"alpha_power":1.1}"#)
                .expect("a configuration without the dispersion field parses");
        assert_eq!(cfg.power_law_dispersion, PowerLawDispersion::Causal);
        assert_eq!(cfg.alpha_power, 1.1);
    }

    #[test]
    fn thermal_config_defaults_match_icru_44_soft_tissue() {
        let cfg = ThermalConfig::default();
        assert!((cfg.thermal_conductivity - 0.5).abs() < 1e-12);
        assert!((cfg.density - 1000.0).abs() < 1e-12);
        assert!((cfg.specific_heat - 3600.0).abs() < 1e-12);
        assert!((cfg.arterial_temperature_c - 37.0).abs() < 1e-12);
    }

    #[test]
    fn poroelastic_config_effective_tortuosity() {
        // Explicit tortuosity takes precedence.
        let cfg = PoroelasticConfig::default().with_tortuosity(3.0);
        assert!((cfg.effective_tortuosity() - 3.0).abs() < 1e-15);

        // None → derived from porosity: 1 / sqrt(0.25) = 2.0
        let cfg = PoroelasticConfig::default().with_porosity(0.25);
        assert!((cfg.effective_tortuosity() - 2.0).abs() < 1e-15);

        // Default porosity 0.15 → 1 / sqrt(0.15)
        let cfg = PoroelasticConfig::default();
        let expected = 1.0 / 0.15_f64.sqrt();
        assert!((cfg.effective_tortuosity() - expected).abs() < 1e-15);
    }
}

#[test]
fn acoustic_dispatch_resolves_axes_and_disable_controls() {
    let p = PmlConfig::default().with_size_xyz(20, 20, 20);
    let shape = [32, 64, 1];
    let c = p.acoustic_cpml(shape).unwrap().unwrap();
    assert_eq!(
        (c.per_dimension.x, c.per_dimension.y, c.per_dimension.z),
        (15, 20, 0)
    );
    assert!(p
        .clone()
        .with_alpha(0.0)
        .acoustic_cpml(shape)
        .unwrap()
        .is_none());
    assert!(p
        .with_alpha_xyz(2.0, -1.0, 2.0)
        .acoustic_cpml(shape)
        .is_err());
}

#[test]
fn exterior_preserves_requested_widths_and_offsets() {
    let p = PmlConfig::default()
        .with_inside(false)
        .with_size_xyz(20, 7, 3);
    let (cfg, shape, offset) = p.pstd_layout([32, 12, 1], false).unwrap();
    assert_eq!(shape, [72, 26, 1]);
    assert_eq!(offset, [20, 7, 0]);
    assert_eq!(cfg.unwrap().per_dimension.x, 20);
    let (cfg, shape, offset) = p.pstd_layout([32, 1, 12], true).unwrap();
    assert_eq!(shape, [72, 1, 15]);
    assert_eq!(offset, [20, 0, 0]);
    assert!(cfg.unwrap().radial_inner_z_transparent);
    let (transparent, shape, offset) = p
        .clone()
        .with_alpha(0.0)
        .pstd_layout([32, 12, 1], false)
        .unwrap();
    assert!(transparent.is_none());
    assert_eq!((shape, offset), ([72, 26, 1], [20, 7, 0]));
    assert!(PmlConfig::default()
        .acoustic_cpml([2, 3, 1])
        .unwrap()
        .is_none());
    assert!(p
        .with_size(usize::MAX)
        .pstd_layout([32, 12, 1], false)
        .is_err());
    let c = PmlConfig::default()
        .acoustic_cpml([2, 64, 1])
        .unwrap()
        .unwrap();
    assert_eq!((c.per_dimension.x, c.per_dimension.y), (0, 20));
}
