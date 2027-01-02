//! T/R switch model for combined transmit/receive ultrasound front-ends.
//!
//! T/R switches protect the sensitive receive amplifier from the high-voltage
//! transmit pulses while passing the low-voltage echoes to the RX chain.
//! Modern ultrasound pulsers (e.g., MAX14815) integrate T/R switches on-chip,
//! eliminating external clamping diodes and reducing board area.
//!
//! # Evidence tier
//!
//! Closed-form circuit physics (clamp voltage, RC time constant, diode
//! conduction loss). The MAX14815 data sheet is under NDA; its profile's rating is the pulser
//! output range its EV kit user guide gives (HV rails ±5 to ±100 V), and its clamp, on-resistance
//! and capacitance are model values, as are both external profiles.
//!
//! # Voltage convention
//!
//! A switch's rating and the transmit drive it must withstand are both a [`VoltageRange`] (rails
//! referred to ground), so a unipolar `0 → +150 V` drive and a `±75 V` drive of the same 150 Vpp
//! are told apart (#1909).

use crate::driver::VoltageRange;
use aequitas_014::systems::si::quantities::{
    Capacitance, ElectricPotential, ElectricalImpedance, Frequency, Time,
};
use electra_circuit::ultrasound::{Decibel, TrSwitch, VoltageRange as Rails};

/// T/R switch configuration.
#[derive(Debug, Clone, Copy)]
pub struct TrSwitchConfig {
    /// Clamp voltage — RX input is protected above this level (V).
    pub clamp_v: f64,
    /// On-resistance of the T/R switch in receive mode (Ω).
    pub r_on_ohm: f64,
    /// Off-capacitance in transmit mode (pF).
    pub c_off_pf: f64,
    /// Transmit-node voltages the switch withstands, referred to ground.
    pub rating: VoltageRange,
    /// Whether the T/R switch is integrated on-chip with the pulser.
    pub integrated: bool,
}

impl TrSwitchConfig {
    fn from_switch<K>(tr: TrSwitch<K>) -> Self {
        Self {
            clamp_v: tr.clamp_voltage.into_base(),
            r_on_ohm: tr.r_on.into_base(),
            c_off_pf: tr.c_off.into_base() * 1e12,
            rating: VoltageRange::new(tr.rating.max, tr.rating.min)
                .expect("catalog rails include ground"),
            integrated: tr.integrated,
        }
    }

    // Only fields present in the historical API participate in these estimates.
    // Obtain the complete device from Electra before stamping a transient.
    fn estimate(self) -> TrSwitch {
        let mut tr = TrSwitch::max14815();
        tr.clamp_voltage = ElectricPotential::from_base(self.clamp_v);
        tr.r_on = ElectricalImpedance::from_base(self.r_on_ohm);
        tr.c_off = Capacitance::from_base(self.c_off_pf * 1e-12);
        tr.rating = Rails {
            min: self.rating.negative(),
            max: self.rating.positive(),
        };
        tr.integrated = self.integrated;
        tr
    }
}

/// Standard T/R switch profiles.
#[must_use]
pub fn tr_switch_profiles() -> [(&'static str, TrSwitchConfig); 3] {
    [
        (
            "MAX14815 (integrated)",
            TrSwitchConfig::from_switch(TrSwitch::max14815()),
        ),
        (
            "External diode clamp",
            TrSwitchConfig::from_switch(TrSwitch::external_diode_clamp()),
        ),
        (
            "HV7355 + external limiter",
            TrSwitchConfig::from_switch(TrSwitch::hv7355_external_limiter()),
        ),
    ]
}

/// Clamp power dissipation during receive mode (W) — the energy dissipated
/// when the transmit pulse leaks through and the clamp conducts. For a
/// well-designed T/R switch, this is negligible.
#[must_use]
pub fn tr_clamp_dissipation_w(
    tr: &TrSwitchConfig,
    tx_pulse_v: f64,
    prf_hz: f64,
    pulse_width_s: f64,
) -> f64 {
    tr.estimate()
        .clamp_dissipation(
            ElectricPotential::from_base(tx_pulse_v),
            Frequency::from_base(prf_hz),
            Time::from_base(pulse_width_s),
        )
        .into_base()
}

/// RX noise figure penalty from T/R switch on-resistance: `NF = 10·log₁₀(1 + R_on/50)`.
/// Thermal noise from the switch series resistance adds to the RX noise figure.
#[must_use]
pub fn tr_noise_figure_db(tr: &TrSwitchConfig) -> f64 {
    tr.estimate()
        .noise_figure_db(ElectricalImpedance::from_base(50.))
        .in_unit::<Decibel>()
}

/// Board area saved by integrating the T/R switch (per-channel mm²).
/// External diode clamps typically consume ~5 mm² per channel (two diodes + bypass).
#[must_use]
pub fn tr_area_saving_mm2(tr: &TrSwitchConfig) -> f64 {
    tr.estimate().area_saving_mm2()
}

/// Whether the T/R switch withstands a transmit drive whose node swings over `tx_excursion`
/// (e.g. [`VoltageRange::excursion`] of the pulser's output range for its scheme and `V_pp`).
#[must_use]
pub fn tr_adequate(tr: &TrSwitchConfig, tx_excursion: VoltageRange) -> bool {
    tr.estimate().is_adequate(Rails {
        min: tx_excursion.negative(),
        max: tx_excursion.positive(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integrated_tr_area_saving() {
        let int = tr_switch_profiles();
        let max15 = int.iter().find(|(n, _)| n.contains("MAX14815")).unwrap();
        assert!(tr_area_saving_mm2(&max15.1) > 0.0);
        let ext = int.iter().find(|(n, _)| n.contains("External")).unwrap();
        assert_eq!(tr_area_saving_mm2(&ext.1), 0.0);
    }

    #[test]
    fn tr_noise_figure_is_small() {
        for (name, cfg) in tr_switch_profiles() {
            let nf = tr_noise_figure_db(&cfg);
            assert!(
                nf < 3.0,
                "T/R switch {name} NF={nf:.1} dB — should be <3 dB for 50Ω RX chain"
            );
        }
    }

    #[test]
    fn clamp_dissipation_scales_with_overdrive() {
        let ext = tr_switch_profiles()[1].1;
        let p0 = tr_clamp_dissipation_w(&ext, 0.3, 1000.0, 1e-6); // below clamp (0.3V &lt; 0.7V)
        assert_eq!(p0, 0.0);
        let p1 = tr_clamp_dissipation_w(&ext, 50.0, 1000.0, 1e-6);
        assert!(p1 > 0.0, "overdrive should dissipate power");
    }

    /// #1909: adequacy compares the drive's excursion with the switch's rails. A ±100 V switch
    /// takes a 150 Vpp five-level drive (±75 V) but not HV7355's unipolar 150 Vpp (0 → +150 V),
    /// which the old `v_max_v (200) ≥ 150` check passed; HV7355's own limiter takes it.
    #[test]
    fn tr_adequacy_checks_voltage_rating() {
        use crate::{find_pulser, LevelChoice};
        let v = ElectricPotential::from_base;
        let profiles = tr_switch_profiles();
        let (max15, hv_limiter) = (profiles[0].1, profiles[2].1);
        let excursion = |pn: &str, vpp: f64| {
            let ic = find_pulser(pn).expect("catalogued");
            let scheme = ic
                .scheme_for(LevelChoice::LowestLoss, v(vpp))
                .expect("fits");
            ic.output_range.excursion(scheme, v(vpp)).expect("fits")
        };
        let hv7355 = excursion("HV7355K6-G", 150.0);
        assert_eq!((hv7355.negative(), hv7355.positive()), (v(0.0), v(150.0)));
        assert!(!tr_adequate(&max15, hv7355));
        assert!(tr_adequate(&hv_limiter, hv7355));
        let sthvup32 = excursion("STHVUP32", 150.0);
        assert_eq!(
            (sthvup32.negative(), sthvup32.positive()),
            (v(-75.0), v(75.0))
        );
        assert!(tr_adequate(&max15, sthvup32));
        assert!(
            !tr_adequate(&hv_limiter, sthvup32),
            "a unipolar limiter takes no −75 V"
        );
        assert!(tr_adequate(&max15, excursion("MAX14815", 200.0)));
        let over = VoltageRange::bipolar(v(125.0)).expect("finite, non-negative peak");
        assert!(!tr_adequate(&max15, over));
    }
}
