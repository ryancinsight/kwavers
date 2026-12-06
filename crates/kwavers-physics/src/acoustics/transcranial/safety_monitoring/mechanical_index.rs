//! Mechanical index calculation per AIUM/NEMA UD 3-2004

use super::monitor::TranscranialSafetyMonitor;
use crate::acoustics::analysis::calculate_mechanical_index;
use kwavers_core::constants::numerical::MPA_TO_PA;

impl TranscranialSafetyMonitor {
    /// Update mechanical index
    ///
    /// MI = p_r(MPa) / √f(MHz), where `p_r` is the **peak rarefactional
    /// (negative) pressure** `−min(p)` — the quantity MI is defined on
    /// (AIUM/NEMA UD 3-2004). Feeding `max |p|` instead, as this update
    /// previously did, inflates MI by the field's p+/p− asymmetry ratio
    /// (1.5–3× in shocked fields) and reports phantom violations.
    ///
    /// Fail-closed behavior:
    /// - Any non-finite pressure sample maps MI to `INFINITY` and the
    ///   safety margin to 0, so the limit check rejects the field.
    /// - If the field contains **no negative sample**, no rarefaction
    ///   was observed: MI is 0 and the margin is `INFINITY`, but this is
    ///   never silent — [`MechanicalIndex::rarefaction_observed`] is set
    ///   to `false` so report consumers can distinguish "no rarefaction
    ///   measured" from a measured small MI. A field that is identically
    ///   zero (no insonation) takes the same path.
    ///
    /// [`MechanicalIndex::rarefaction_observed`]: super::types::MechanicalIndex::rarefaction_observed
    /// Reference: AIUM/NEMA UD 3-2004
    pub(crate) fn update_mechanical_index(&mut self) {
        let pressure_domain_valid = self.pressure.iter().all(|pressure| pressure.is_finite());

        // Peak rarefactional pressure magnitude: −min(p) over the
        // negative samples, 0 when there are none.
        let (peak_rarefactional, rarefaction_observed) = if pressure_domain_valid {
            let min_pressure = self
                .pressure
                .iter()
                .fold(f64::INFINITY, |acc, &p| acc.min(p));
            if min_pressure < 0.0 {
                (-min_pressure, true)
            } else {
                (0.0, false)
            }
        } else {
            (f64::INFINITY, false)
        };

        self.mechanical_index.peak_pressure = peak_rarefactional / MPA_TO_PA; // Convert to MPa
        self.mechanical_index.rarefaction_observed = rarefaction_observed;

        let mi = if pressure_domain_valid && self.frequency.is_finite() && self.frequency > 0.0 {
            calculate_mechanical_index(peak_rarefactional, self.frequency)
        } else {
            f64::INFINITY
        };

        self.mechanical_index.current_mi = mi;
        self.mechanical_index.safety_margin = if mi == 0.0 {
            f64::INFINITY
        } else if mi.is_finite() {
            self.thresholds.max_mechanical_index / mi
        } else {
            0.0
        };
    }
}
