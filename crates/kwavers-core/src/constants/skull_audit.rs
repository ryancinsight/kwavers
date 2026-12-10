//! Audited skull property set (kwavers #1727).
//!
//! kwavers historically carried several independent skull property sets, and
//! which one a simulation received depended on which module's constants its
//! code path happened to read. Kosciessa et al. (2026), "Impact of acoustic
//! property uncertainty on transcranial ultrasound simulation"
//! (bioRxiv 10.64898/2026.10.30.763065), compile literature bounds for skull
//! properties and implement them in PRESTUS as default / liberal /
//! conservative sets:
//!
//! - sound speed **2257–2822 m/s** (default 2800),
//! - attenuation **6.9–24.4 dB/(cm·MHz)** (default 13.3, y = 1),
//! - density **1178–1908 kg/m³** (default 1850),
//! - specific heat **1313–2626 J/(kg·K)** (default 1793).
//!
//! This module is the audit ledger for every skull sound-speed and
//! attenuation constant in `kwavers-core`: each entry either lies inside the
//! acceptance band or carries an explicit justified exception with the
//! source that establishes the value. The tests at the bottom pin the
//! audited values so silent drift fails CI.
//!
//! Acceptance bands (kwavers #1727): skull sound speeds used by transcranial
//! paths in **[2200, 2900] m/s**; skull attenuation defaults in
//! **[6.9, 24.4] dB/(cm·MHz)** (the compiled range).

use super::acoustic_parameters::NP_TO_DB;
use super::bone_acoustics::{
    AttenuationSlope, BONE_ATTENUATION_SLOPE, BONE_SOUND_SPEED, SKULL_MARSAC_ATTENUATION_SLOPE,
    SOUND_SPEED_SKULL, SOUND_SPEED_SKULL_CORTICAL, SOUND_SPEED_SKULL_SUTURE,
    SOUND_SPEED_SKULL_TRABECULAR,
};
use super::numerical::{CM_TO_M, MHZ_TO_HZ};
use super::tissue_acoustics::{
    ACOUSTIC_ABSORPTION_CORTICAL_BONE, ACOUSTIC_ABSORPTION_SKULL_BULK,
    ACOUSTIC_ABSORPTION_SKULL_CORTICAL_MIN, ACOUSTIC_ABSORPTION_SKULL_DEFAULT,
    ACOUSTIC_ABSORPTION_SKULL_MIN, ACOUSTIC_ABSORPTION_SKULL_RANGE,
};

/// Lower bound of the skull sound-speed acceptance band [m/s].
pub const SKULL_SOUND_SPEED_ACCEPTANCE_MIN: f64 = 2200.0;
/// Upper bound of the skull sound-speed acceptance band [m/s].
pub const SKULL_SOUND_SPEED_ACCEPTANCE_MAX: f64 = 2900.0;
/// Lower bound of the compiled skull attenuation range [dB/(cm·MHz)].
pub const SKULL_ATTENUATION_COMPILED_MIN: f64 = 6.9;
/// Upper bound of the compiled skull attenuation range [dB/(cm·MHz)].
pub const SKULL_ATTENUATION_COMPILED_MAX: f64 = 24.4;

/// Disposition of one audited constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditDisposition {
    /// The value lies inside the acceptance band / compiled range.
    InRange,
    /// The value lies outside the band, with the justification and the
    /// source that establishes the value recorded here.
    JustifiedException(&'static str),
}

/// One audited skull constant: name, current value, disposition.
#[derive(Debug, Clone, Copy)]
pub struct SkullAuditEntry {
    /// Constant name as written in the source.
    pub name: &'static str,
    /// Current value (m/s for sound speeds, dB/(cm·MHz) for attenuation).
    pub value: f64,
    /// Whether the value is in range or a justified exception.
    pub disposition: AuditDisposition,
}

/// Convert a typed attenuation slope (SI base: (1/m)/Hz) to dB/(cm·MHz).
fn slope_to_db_cm_mhz(slope: AttenuationSlope) -> f64 {
    // base [s/m] × Hz-per-MHz = Np/(m·MHz); × dB-per-Np × m-per-cm = dB/(cm·MHz)
    slope.into_base() * MHZ_TO_HZ * NP_TO_DB * CM_TO_M
}

/// Every skull sound-speed constant in `kwavers-core`, audited.
pub fn skull_sound_speed_audit() -> Vec<SkullAuditEntry> {
    vec![
        SkullAuditEntry {
            name: "SOUND_SPEED_SKULL",
            value: *SOUND_SPEED_SKULL.as_base(),
            disposition: AuditDisposition::InRange,
        },
        SkullAuditEntry {
            name: "SOUND_SPEED_SKULL_TRABECULAR",
            value: *SOUND_SPEED_SKULL_TRABECULAR.as_base(),
            disposition: AuditDisposition::InRange,
        },
        SkullAuditEntry {
            name: "SOUND_SPEED_SKULL_CORTICAL",
            value: *SOUND_SPEED_SKULL_CORTICAL.as_base(),
            disposition: AuditDisposition::JustifiedException(
                "Pinton et al. (2012) dense cortical layer value in the 3-layer \
                 skull model; a layer property, not the homogeneous effective \
                 skull speed (the compiled range applies to the effective value)",
            ),
        },
        SkullAuditEntry {
            name: "SOUND_SPEED_SKULL_SUTURE",
            value: *SOUND_SPEED_SKULL_SUTURE.as_base(),
            disposition: AuditDisposition::JustifiedException(
                "cranial suture is fibrous connective tissue, not bone \
                 (Pinton et al. 2012; Marquet et al. 2009)",
            ),
        },
        SkullAuditEntry {
            name: "BONE_SOUND_SPEED",
            value: *BONE_SOUND_SPEED.as_base(),
            disposition: AuditDisposition::JustifiedException(
                "generic cortical/long-bone value (Hosokawa & Otani 1997, bovine \
                 cortical bone); not a skull default and not used by transcranial \
                 paths",
            ),
        },
    ]
}

/// Every skull attenuation default in `kwavers-core`, audited, in
/// dB/(cm·MHz).
pub fn skull_attenuation_audit() -> Vec<SkullAuditEntry> {
    vec![
        SkullAuditEntry {
            name: "ACOUSTIC_ABSORPTION_SKULL_DEFAULT",
            value: ACOUSTIC_ABSORPTION_SKULL_DEFAULT,
            disposition: AuditDisposition::InRange,
        },
        SkullAuditEntry {
            name: "ACOUSTIC_ABSORPTION_SKULL_MIN",
            value: ACOUSTIC_ABSORPTION_SKULL_MIN,
            disposition: AuditDisposition::InRange,
        },
        SkullAuditEntry {
            name: "ACOUSTIC_ABSORPTION_SKULL_MIN + ACOUSTIC_ABSORPTION_SKULL_RANGE",
            value: ACOUSTIC_ABSORPTION_SKULL_MIN + ACOUSTIC_ABSORPTION_SKULL_RANGE,
            disposition: AuditDisposition::InRange,
        },
        SkullAuditEntry {
            name: "ACOUSTIC_ABSORPTION_SKULL_CORTICAL_MIN",
            value: ACOUSTIC_ABSORPTION_SKULL_CORTICAL_MIN,
            disposition: AuditDisposition::InRange,
        },
        SkullAuditEntry {
            name: "BONE_ATTENUATION_SLOPE",
            value: slope_to_db_cm_mhz(BONE_ATTENUATION_SLOPE),
            disposition: AuditDisposition::InRange,
        },
        SkullAuditEntry {
            name: "SKULL_MARSAC_ATTENUATION_SLOPE",
            value: slope_to_db_cm_mhz(SKULL_MARSAC_ATTENUATION_SLOPE),
            disposition: AuditDisposition::InRange,
        },
        SkullAuditEntry {
            name: "ACOUSTIC_ABSORPTION_SKULL_BULK",
            value: ACOUSTIC_ABSORPTION_SKULL_BULK,
            disposition: AuditDisposition::JustifiedException(
                "Duck (1990) Table 4.1 literature datum retained for provenance; \
                 superseded as a planning default by the Kosciessa et al. (2026) \
                 compilation and no longer used by the audited SKULL preset",
            ),
        },
        SkullAuditEntry {
            name: "ACOUSTIC_ABSORPTION_CORTICAL_BONE",
            value: ACOUSTIC_ABSORPTION_CORTICAL_BONE,
            disposition: AuditDisposition::JustifiedException(
                "generic long-bone cortical value (Duck 1990 Table 4.1; \
                 Hosokawa & Otani 1997); not a skull default",
            ),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_band(entries: &[SkullAuditEntry], min: f64, max: f64, quantity: &str) {
        for entry in entries {
            match entry.disposition {
                AuditDisposition::InRange => assert!(
                    (min..=max).contains(&entry.value),
                    "{}: {} = {} is marked InRange but lies outside [{}, {}]",
                    quantity,
                    entry.name,
                    entry.value,
                    min,
                    max
                ),
                AuditDisposition::JustifiedException(why) => assert!(
                    !why.is_empty(),
                    "{}: {} carries an empty justified-exception marker",
                    quantity,
                    entry.name
                ),
            }
        }
    }

    #[test]
    fn skull_sound_speeds_in_acceptance_band_or_justified() {
        check_band(
            &skull_sound_speed_audit(),
            SKULL_SOUND_SPEED_ACCEPTANCE_MIN,
            SKULL_SOUND_SPEED_ACCEPTANCE_MAX,
            "sound speed",
        );
    }

    #[test]
    fn skull_attenuation_defaults_in_compiled_range_or_justified() {
        check_band(
            &skull_attenuation_audit(),
            SKULL_ATTENUATION_COMPILED_MIN,
            SKULL_ATTENUATION_COMPILED_MAX,
            "attenuation",
        );
    }

    /// Snapshot pin: the audited values themselves. Any deliberate change to
    /// an audited skull constant must update this table in the same commit,
    /// which forces the change through review.
    #[test]
    fn audited_skull_set_snapshot() {
        let speeds: Vec<(&str, f64)> = skull_sound_speed_audit()
            .iter()
            .map(|e| (e.name, e.value))
            .collect();
        assert_eq!(
            speeds,
            vec![
                ("SOUND_SPEED_SKULL", 2900.0),
                ("SOUND_SPEED_SKULL_TRABECULAR", 2400.0),
                ("SOUND_SPEED_SKULL_CORTICAL", 3100.0),
                ("SOUND_SPEED_SKULL_SUTURE", 1800.0),
                ("BONE_SOUND_SPEED", 3500.0),
            ]
        );

        // Typed-slope entries pass through unit conversions; pin them to
        // within 1e-9 relative of the audited dB values.
        let expected_attenuation: Vec<(&str, f64)> = vec![
            ("ACOUSTIC_ABSORPTION_SKULL_DEFAULT", 13.3),
            ("ACOUSTIC_ABSORPTION_SKULL_MIN", 8.0),
            (
                "ACOUSTIC_ABSORPTION_SKULL_MIN + ACOUSTIC_ABSORPTION_SKULL_RANGE",
                20.0,
            ),
            ("ACOUSTIC_ABSORPTION_SKULL_CORTICAL_MIN", 13.0),
            ("BONE_ATTENUATION_SLOPE", 20.0),
            ("SKULL_MARSAC_ATTENUATION_SLOPE", 13.3),
            ("ACOUSTIC_ABSORPTION_SKULL_BULK", 3.0),
            ("ACOUSTIC_ABSORPTION_CORTICAL_BONE", 4.0),
        ];
        let attenuation = skull_attenuation_audit();
        assert_eq!(attenuation.len(), expected_attenuation.len());
        for (entry, (name, expected)) in attenuation.iter().zip(expected_attenuation) {
            assert_eq!(entry.name, name);
            assert!(
                (entry.value - expected).abs() <= 1e-9 * expected,
                "{}: audited value {} != snapshot {}",
                entry.name,
                entry.value,
                expected
            );
        }
    }
}
