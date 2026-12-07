use super::demographics::PatientId;
use crate::civil_time::{expiration, iso8601_now};
use horae_civil_time::UtcTimestamp;

/// Consent type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsentType {
    /// General treatment consent
    GeneralTreatment,
    /// Imaging consent
    Imaging,
    /// Procedure-specific consent
    Procedure,
    /// Research participation
    Research,
    /// HIPAA authorization
    HipaaAuthorization,
    /// Data sharing consent
    DataSharing,
}

impl ConsentType {
    /// Get string representation
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::GeneralTreatment => "General Treatment",
            Self::Imaging => "Imaging",
            Self::Procedure => "Procedure",
            Self::Research => "Research",
            Self::HipaaAuthorization => "HIPAA Authorization",
            Self::DataSharing => "Data Sharing",
        }
    }
}

/// Consent record
#[derive(Debug, Clone)]
pub struct ConsentRecord {
    /// Consent ID
    pub consent_id: String,
    /// Patient ID
    pub patient_id: PatientId,
    /// Type of consent
    pub consent_type: ConsentType,
    /// Consent date (ISO 8601)
    pub date: String,
    /// Expiration date if applicable
    ///
    /// Date-only values expire at the start of the indicated UTC day.
    /// Date-times require a UTC offset or `Z`. Leap-second values are invalid
    /// because the `SystemTime` clock used for validation cannot represent them.
    pub expiration_date: Option<String>,
    /// Clinician who obtained consent
    pub clinician: String,
    /// Status: active, expired, revoked
    pub status: String,
    /// Consent document reference/hash
    pub document_reference: String,
}

impl ConsentRecord {
    /// Create a new consent record
    pub fn new(
        patient_id: PatientId,
        consent_type: ConsentType,
        clinician: impl Into<String>,
    ) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);

        Self {
            consent_id: format!("CONSENT_{:08}", id),
            patient_id,
            consent_type,
            date: iso8601_now(),
            expiration_date: None,
            clinician: clinician.into(),
            status: "active".to_owned(),
            document_reference: format!("consent_{:08}", id),
        }
    }

    /// Check if consent is currently valid
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.is_valid_at(UtcTimestamp::now().ok())
    }

    fn is_valid_at(&self, now: Option<UtcTimestamp>) -> bool {
        if self.status != "active" {
            return false;
        }

        match self.expiration_date.as_deref() {
            None => true,
            Some(text) => expiration(text)
                .zip(now)
                .is_some_and(|(expiry, instant)| expiry > instant),
        }
    }

    /// Revoke consent
    pub fn revoke(&mut self) {
        self.status = "revoked".to_owned();
    }
}

#[cfg(test)]
mod expiry_contract {
    use super::*;

    const NOW: &str = "2026-12-04T23:30:00Z";

    fn now() -> Option<UtcTimestamp> {
        Some(NOW.parse().unwrap())
    }

    fn fixture(expiry: Option<&str>) -> ConsentRecord {
        let mut record = ConsentRecord::new(
            PatientId::new("synthetic-time-test"),
            ConsentType::GeneralTreatment,
            "Test",
        );
        record.expiration_date = expiry.map(str::to_owned);
        record
    }

    #[test]
    fn equivalent_offset_at_expiry_is_not_active() {
        assert!(!fixture(Some("2026-12-05T01:30:00+02:00")).is_valid_at(now()));
    }

    #[test]
    fn malformed_is_not_missing_expiry() {
        assert!(!fixture(Some("2099-13-01T00:00:00Z")).is_valid_at(now()));
        assert!(fixture(None).is_valid_at(now()));
    }

    #[test]
    fn leap_second_expiry_fails_closed_on_the_system_clock() {
        let ordinary = fixture(Some("2026-12-04T23:30:59.5Z"));
        assert!(ordinary.is_valid_at(now()));
        for expiry in ["2026-12-04T23:30:60.5Z", "2026-12-05T01:30:60.5+02:00"] {
            assert!(!fixture(Some(expiry)).is_valid_at(now()), "{expiry}");
        }
    }

    #[test]
    fn utc_same_day_expiry_has_an_exclusive_boundary() {
        assert!(fixture(Some("2026-12-04T23:30:00.000000001Z")).is_valid_at(now()));
        assert!(!fixture(Some(NOW)).is_valid_at(now()));
        assert!(!fixture(Some("2026-12-04T10:00:00Z")).is_valid_at(now()));
    }

    #[test]
    fn date_only_limits_end_at_utc_midnight() {
        assert!(!fixture(Some("2026-12-04")).is_valid_at(now()));
        assert!(fixture(Some("2026-12-05")).is_valid_at(now()));
        assert!(!fixture(Some("2026-12-05")).is_valid_at(None));
        assert!(fixture(None).is_valid_at(None));
    }

    #[test]
    fn revoked_consent_is_inactive() {
        let mut record = fixture(None);
        record.revoke();
        assert!(!record.is_valid_at(now()));
    }
}
