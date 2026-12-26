//! Three-variant property-bracket driver and report (kwavers #1728).
//!
//! A single transcranial simulation with point-estimate properties hides
//! the dominant input uncertainty: Kosciessa et al. (2026) found skull
//! attenuation alone brackets peak brain intensity roughly threefold.
//! [`run_property_bracket`] runs a configured simulation once per
//! [`PropertyBracket`] variant (Liberal / Default / Conservative property
//! sets from `kwavers_core::constants::bracketing`, applied to media via
//! `kwavers_medium::bracketing`) and collects the standard exposure
//! metrics into an [`ExposureBracketReport`], where every metric is
//! presented as default-with-range so treatment planning and safety
//! monitoring can carry the bracket instead of a point estimate.
//!
//! The driver is deliberately simulation-agnostic: the caller's closure
//! configures and runs one simulation for the variant it is given and
//! returns its [`ExposureMetrics`]. Wiring a specific production solver
//! into a closure is the caller's choice; the bracket mechanics — variant
//! iteration, metric collection, default-with-range reporting — are what
//! this module owns and tests (against the analytic attenuation-only slab,
//! the same cross-check that reproduces the paper's headline bracket).

use aequitas::systems::si::quantities::{
    Dimensionless, Intensity, Pressure, ThermodynamicTemperature, Time,
};
use aequitas::systems::si::units::{Kelvin, Pascal, Second, WattPerSquareMeter};
use kwavers_core::constants::bracketing::PropertyBracket;

/// One exposure metric under all three bracket variants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BracketedMetric {
    /// Value under the Liberal set (high brain intensity, low heating).
    pub liberal: f64,
    /// Value under the Default set.
    pub default: f64,
    /// Value under the Conservative set (low brain intensity, high heating).
    pub conservative: f64,
}

impl BracketedMetric {
    /// The (min, max) range across the three variants.
    #[must_use]
    pub fn range(&self) -> (f64, f64) {
        let lo = self.liberal.min(self.default).min(self.conservative);
        let hi = self.liberal.max(self.default).max(self.conservative);
        (lo, hi)
    }

    /// Max/min spread across the bracket (1.0 = no spread).
    #[must_use]
    pub fn spread_ratio(&self) -> f64 {
        let (lo, hi) = self.range();
        hi / lo
    }
}

/// The standard exposure metrics of one simulation run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExposureMetrics {
    /// Peak pressure in the brain [Pa].
    pub peak_brain_pressure_pa: f64,
    /// Peak intensity in the brain [W/m²].
    pub peak_brain_intensity_w_m2: f64,
    /// Mechanical index at the brain focus (dimensionless).
    pub mechanical_index: f64,
    /// Maximum temperature rise in the skull [K].
    pub max_skull_delta_t_k: f64,
    /// CEM43 thermal dose in the skull [min], when the run models it.
    pub cem43_min: Option<f64>,
}

impl ExposureMetrics {
    /// Peak brain pressure as a typed SI [`Pressure`].
    #[must_use]
    pub fn peak_brain_pressure(&self) -> Pressure<f64> {
        Pressure::from_unit::<Pascal>(self.peak_brain_pressure_pa)
    }

    /// Peak brain intensity as a typed SI [`Intensity`].
    #[must_use]
    pub fn peak_brain_intensity(&self) -> Intensity<f64> {
        Intensity::from_unit::<WattPerSquareMeter>(self.peak_brain_intensity_w_m2)
    }

    /// Mechanical index at the brain focus as a typed [`Dimensionless`] value.
    #[must_use]
    pub fn mechanical_index_typed(&self) -> Dimensionless<f64> {
        Dimensionless::from_base(self.mechanical_index)
    }

    /// Maximum skull temperature rise magnitude in Kelvin.
    ///
    /// Note: `aequitas` 0.5.0 does not provide a separate temperature-interval
    /// quantity, so this wraps ΔT magnitude in [`ThermodynamicTemperature`].
    #[must_use]
    pub fn max_skull_delta_t(&self) -> ThermodynamicTemperature<f64> {
        ThermodynamicTemperature::from_unit::<Kelvin>(self.max_skull_delta_t_k)
    }

    /// CEM43 thermal dose converted from minutes to a typed SI [`Time`] (seconds).
    #[must_use]
    pub fn cem43(&self) -> Option<Time<f64>> {
        self.cem43_min
            .map(|minutes| Time::from_unit::<Second>(minutes * 60.0))
    }
}

/// Exposure metrics under all three bracket variants: every metric is a
/// default value with its bracket range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExposureBracketReport {
    /// Peak brain pressure, bracketed.
    pub peak_brain_pressure: BracketedMetric,
    /// Peak brain intensity, bracketed.
    pub peak_brain_intensity: BracketedMetric,
    /// Mechanical index, bracketed.
    pub mechanical_index: BracketedMetric,
    /// Maximum skull temperature rise, bracketed.
    pub max_skull_delta_t: BracketedMetric,
    /// CEM43, bracketed — present only when every variant run reported it.
    pub cem43: Option<BracketedMetric>,
}

/// Run `run` once per bracket variant and collect the exposure metrics.
///
/// The closure receives the variant, applies its property sets to the
/// simulation's media (see `kwavers_medium::bracketing`), runs, and
/// returns the run's metrics. Runs execute in Liberal, Default,
/// Conservative order.
pub fn run_property_bracket<F>(mut run: F) -> ExposureBracketReport
where
    F: FnMut(PropertyBracket) -> ExposureMetrics,
{
    let liberal = run(PropertyBracket::Liberal);
    let default = run(PropertyBracket::Default);
    let conservative = run(PropertyBracket::Conservative);

    let bracket = |pick: fn(&ExposureMetrics) -> f64| BracketedMetric {
        liberal: pick(&liberal),
        default: pick(&default),
        conservative: pick(&conservative),
    };
    let cem43 = match (liberal.cem43_min, default.cem43_min, conservative.cem43_min) {
        (Some(l), Some(d), Some(c)) => Some(BracketedMetric {
            liberal: l,
            default: d,
            conservative: c,
        }),
        _ => None,
    };

    ExposureBracketReport {
        peak_brain_pressure: bracket(|m| m.peak_brain_pressure_pa),
        peak_brain_intensity: bracket(|m| m.peak_brain_intensity_w_m2),
        mechanical_index: bracket(|m| m.mechanical_index),
        max_skull_delta_t: bracket(|m| m.max_skull_delta_t_k),
        cem43,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::acoustic_parameters::DB_TO_NP;
    use kwavers_core::constants::bracketing::PropertyBracket;

    /// Analytic attenuation-only slab: unit-intensity plane wave crossing a
    /// skull layer of the variant's properties at 500 kHz (y = 1). This is
    /// the cross-check under which the paper's "roughly threefold" headline
    /// reproduces from its own compiled range (REPORT.md of the
    /// skull-uncertainty investigation). The skull heating proxy is
    /// fraction·α/(ρ·Cp), the combination the paper names as the heating
    /// driver.
    fn analytic_slab(bracket: PropertyBracket) -> ExposureMetrics {
        let skull = bracket.skull();
        let freq_mhz: f64 = 0.5;
        let thickness_m: f64 = 5.0e-3;
        let alpha_db_cm = skull.attenuation * freq_mhz.powf(skull.attenuation_power);
        let alpha_np_m = alpha_db_cm * DB_TO_NP / 0.01;
        let intensity = (-2.0 * alpha_np_m * thickness_m).exp();
        let pressure = intensity.sqrt();
        ExposureMetrics {
            peak_brain_pressure_pa: pressure,
            peak_brain_intensity_w_m2: intensity,
            mechanical_index: pressure / freq_mhz.sqrt(),
            max_skull_delta_t_k: skull.absorption_fraction * skull.attenuation
                / (skull.density * skull.specific_heat),
            cem43_min: None,
        }
    }

    // Acceptance (kwavers #1728): layered water/skull/brain slab at
    // 500 kHz — the bracket reproduces the analytic attenuation-only
    // intensity ordering and the ≈2.7× liberal/conservative ratio at 5 mm.
    #[test]
    fn analytic_slab_bracket_matches_the_paper_headline() {
        let report = run_property_bracket(analytic_slab);
        let i = report.peak_brain_intensity;
        assert!(
            i.liberal > i.default && i.default > i.conservative,
            "intensity ordering must be liberal > default > conservative: {i:?}"
        );
        let ratio = i.liberal / i.conservative;
        assert!(
            (2.6..=2.9).contains(&ratio),
            "liberal/conservative intensity ratio {ratio} must be ≈2.7"
        );
        // Skull heating orders the other way.
        let dt = report.max_skull_delta_t;
        assert!(
            dt.conservative > dt.default && dt.default > dt.liberal,
            "skull ΔT ordering must be conservative > default > liberal: {dt:?}"
        );
        assert!(report.cem43.is_none());
    }

    // Acceptance (kwavers #1728): the report's default values are the
    // Default variant's own run, bit-for-bit — a bracketed report must not
    // perturb the default simulation it wraps.
    #[test]
    fn report_default_matches_a_direct_default_run_bit_for_bit() {
        let report = run_property_bracket(analytic_slab);
        let direct = analytic_slab(PropertyBracket::Default);
        assert_eq!(
            report.peak_brain_intensity.default.to_bits(),
            direct.peak_brain_intensity_w_m2.to_bits()
        );
        assert_eq!(
            report.peak_brain_pressure.default.to_bits(),
            direct.peak_brain_pressure_pa.to_bits()
        );
        assert_eq!(
            report.mechanical_index.default.to_bits(),
            direct.mechanical_index.to_bits()
        );
        assert_eq!(
            report.max_skull_delta_t.default.to_bits(),
            direct.max_skull_delta_t_k.to_bits()
        );
    }

    #[test]
    fn bracketed_metric_range_and_spread() {
        let m = BracketedMetric {
            liberal: 3.0,
            default: 2.0,
            conservative: 1.0,
        };
        assert_eq!(m.range(), (1.0, 3.0));
        assert_eq!(m.spread_ratio(), 3.0);
    }

    #[test]
    fn exposure_metrics_typed_accessors_convert_units() {
        let metrics = ExposureMetrics {
            peak_brain_pressure_pa: 6.5e5,
            peak_brain_intensity_w_m2: 1.2e4,
            mechanical_index: 0.92,
            max_skull_delta_t_k: 2.5,
            cem43_min: Some(1.5),
        };
        assert_eq!(metrics.peak_brain_pressure().into_base(), 6.5e5);
        assert_eq!(metrics.peak_brain_intensity().into_base(), 1.2e4);
        assert_eq!(metrics.mechanical_index_typed().into_base(), 0.92);
        assert_eq!(metrics.max_skull_delta_t().into_base(), 2.5);
        assert_eq!(metrics.cem43().map(Time::into_base), Some(90.0));

        let no_dose = ExposureMetrics {
            cem43_min: None,
            ..metrics
        };
        assert!(no_dose.cem43().is_none());
    }
}
