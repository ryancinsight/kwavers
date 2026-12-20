//! [`ResistorPackage`] — the SMD series-damping resistor footprint, rated for continuous
//! dissipation at 70 °C ambient, and its pure rate-to-margin converter.

/// Assumed continuous ratings at 70 °C for synthetic comparisons. Actual
/// limits depend on the selected component, pulse train and board temperature.
/// At 50 pF, 150 Vpp, 2 MHz and 56 Ω, the HV7355 pulse model gives
/// 0.857–0.985 W per resistor across frame duties 0.50–0.575. The 1 W
/// example has only about 15 mW nominal headroom at the highest duty.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResistorPackage {
    /// 1206 chip resistor, 250 mW.
    Smd1206,
    /// 2512 chip resistor, 1 W.
    Smd2512,
    /// Higher-power 2512 chip resistor, 1.5 W.
    Smd2512He,
    /// 4527 chip resistor, 2 W.
    Smd4527,
}

impl ResistorPackage {
    /// Maximum continuous power dissipation (W) at 70 °C ambient.
    #[must_use]
    pub fn max_power_w(self) -> f64 {
        match self {
            Self::Smd1206 => 0.250,
            Self::Smd2512 => 1.0,
            Self::Smd2512He => 1.5,
            Self::Smd4527 => 2.0,
        }
    }

    /// Per-footprint dissipation margin (W) under the IPC-7351 70 °C rating.
    /// SIGNED — positive ⇒ headroom above the dissipation (`max_w − actual`),
    /// zero ⇒ exactly at the package limit, negative ⇒ footprint under-rates
    /// by `|margin|` W. The kwavers-side
    /// [`crate::validate::validate_against_budget`] 4th [`crate::validate::Check`]
    /// against `KWVERS_MIN_RESISTOR_MARGIN_W` is the sole
    /// gatekeeper — the inline rejection gate has been lifted out of
    /// [`crate::manifest::DriverManifest::validate_v2_energy_budget`] so this method is the
    /// pure rate-to-margin converter with no `Result` to thread; the consumer
    /// reads the signed value verbatim to plan footprint bumps (`Smd2512 ⇒
    /// Smd4527`) and matching-cap tightening without losing over-rate
    /// information at the validator boundary.
    #[must_use]
    pub fn power_margin_w(self, dissipation_w: f64) -> f64 {
        self.max_power_w() - dissipation_w
    }

    /// Human-readable footprint name (e.g. `"1206"`).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Smd1206 => "1206",
            Self::Smd2512 => "2512",
            Self::Smd2512He => "2512-HE",
            Self::Smd4527 => "4527",
        }
    }
}
