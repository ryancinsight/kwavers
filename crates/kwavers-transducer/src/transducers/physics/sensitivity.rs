//! Transducer Sensitivity Module
//!
//! Models transmit and receive sensitivity characteristics.

use kwavers_core::constants::fundamental::SOUND_SPEED_TISSUE;
use kwavers_core::constants::numerical::MHZ_TO_HZ;

/// Transducer sensitivity parameters
///
/// Based on IEC 61102 standard for ultrasound transducers
#[derive(Debug, Clone)]
pub struct TransducerSensitivity {
    /// Transmit sensitivity (Pa/V at 1m)
    pub transmit_sensitivity: f64,
    /// Receive sensitivity (V/Pa)
    pub receive_sensitivity: f64,
    /// Round-trip sensitivity (V/V)
    pub round_trip_sensitivity: f64,
    /// Conversion efficiency (%)
    pub efficiency: f64,
    /// Maximum acoustic pressure (`MPa`)
    pub max_pressure: f64,
}

impl TransducerSensitivity {
    /// Calculate sensitivity from transducer parameters
    #[must_use]
    pub fn from_parameters(coupling: f64, area: f64, impedance: f64, _frequency: f64) -> Self {
        // Transmit sensitivity: pressure per volt at 1 meter
        // S_t = k * sqrt(2 * Z * P_elec / A) / r
        let electrical_power = 1.0; // 1W reference
        let distance = 1.0; // 1m reference

        let transmit_sensitivity =
            coupling * (2.0 * impedance * electrical_power / area).sqrt() / distance;

        // Receive sensitivity: voltage per pascal
        // S_r = k * A / (Z * c)
        let sound_speed = SOUND_SPEED_TISSUE;
        let receive_sensitivity = coupling * area / (impedance * sound_speed);

        // Round-trip sensitivity
        let round_trip_sensitivity = transmit_sensitivity * receive_sensitivity;

        // Electromechanical efficiency: η = k²ₘ × 100%
        // Where kₘ is electromechanical coupling coefficient
        // Per IEEE Std 176: "Standard on Piezoelectricity"
        let efficiency = coupling.powi(2) * 100.0;

        // Maximum pressure (typical limit for medical transducers)
        let max_pressure = 10.0; // MPa

        Self {
            transmit_sensitivity,
            receive_sensitivity,
            round_trip_sensitivity,
            efficiency,
            max_pressure,
        }
    }

    /// Calculate sensitivity from typed SI [`aequitas`] transducer parameters.
    ///
    /// Eliminates the Rayl vs MRayl ambiguity at compile time (`impedance` is SI Rayl).
    #[must_use]
    pub fn from_parameters_typed(
        coupling: f64,
        area: aequitas::systems::si::quantities::Area<f64>,
        impedance: aequitas::systems::si::quantities::AcousticImpedance<f64>,
        frequency: aequitas::systems::si::quantities::Frequency<f64>,
    ) -> Self {
        Self::from_parameters(
            coupling,
            area.into_base(),
            impedance.into_base(),
            frequency.into_base(),
        )
    }

    /// Maximum acoustic pressure as a typed SI [`aequitas::systems::si::quantities::Pressure`] (Pa).
    #[must_use]
    pub fn max_pressure_typed(&self) -> aequitas::systems::si::quantities::Pressure<f64> {
        aequitas::systems::si::quantities::Pressure::from_base(self.max_pressure * 1.0e6)
    }

    /// Calculate SNR using typed SI [`aequitas::systems::si::quantities::Length`] and
    /// [`aequitas::systems::si::quantities::Frequency`].
    #[must_use]
    pub fn calculate_snr_typed(
        &self,
        target_distance: aequitas::systems::si::quantities::Length<f64>,
        reflection_coeff: f64,
        attenuation_db_per_cm_mhz: f64,
        frequency: aequitas::systems::si::quantities::Frequency<f64>,
    ) -> f64 {
        self.calculate_snr(
            target_distance.into_base(),
            reflection_coeff,
            attenuation_db_per_cm_mhz,
            frequency.into_base(),
        )
    }

    /// Calculate pressure at a given distance and voltage
    #[must_use]
    pub fn pressure_at_distance(&self, voltage: f64, distance: f64) -> f64 {
        self.transmit_sensitivity * voltage / distance
    }

    /// Calculate received voltage for given pressure
    #[must_use]
    pub fn voltage_from_pressure(&self, pressure: f64) -> f64 {
        self.receive_sensitivity * pressure
    }

    /// Calculate SNR for given target
    ///
    /// # Arguments
    /// * `target_distance` - Distance to target (m)
    /// * `reflection_coeff` - Target reflection coefficient
    /// * `attenuation` - Tissue attenuation (dB/cm/MHz)
    /// * `frequency` - Operating frequency (Hz)
    #[must_use]
    pub fn calculate_snr(
        &self,
        target_distance: f64,
        reflection_coeff: f64,
        attenuation: f64,
        frequency: f64,
    ) -> f64 {
        // Two-way attenuation
        let freq_mhz = frequency / MHZ_TO_HZ;
        let distance_cm = target_distance * 100.0;
        let total_attenuation_db = 2.0 * attenuation * distance_cm * freq_mhz;
        let attenuation_factor = 10.0_f64.powf(-total_attenuation_db / 20.0);

        // Geometric spreading (1/r² for round trip)
        let geometric_factor = 1.0 / (target_distance * target_distance);

        // Signal level
        let signal =
            self.round_trip_sensitivity * reflection_coeff * attenuation_factor * geometric_factor;

        // Noise level (thermal noise model)
        let noise = 1e-6; // Typical noise floor in V

        20.0 * (signal / noise).log10()
    }

    /// Check if sensitivity meets requirements
    #[must_use]
    pub fn validate_sensitivity(&self, min_snr_db: f64) -> bool {
        // Check at typical imaging depth (10 cm)
        let typical_snr = self.calculate_snr(
            0.1,  // 10 cm
            0.01, // 1% reflection
            0.5,  // 0.5 dB/cm/MHz
            3e6,  // 3 MHz
        );

        typical_snr >= min_snr_db
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::quantities::{AcousticImpedance, Area, Frequency, Length};

    #[test]
    fn typed_sensitivity_wrappers_match_raw_si_rayl_parameters() {
        let coupling = 0.7;
        let area = 1.0e-4;
        let z_rayl = 1.5e6;
        let freq = 2.0e6;

        let raw = TransducerSensitivity::from_parameters(coupling, area, z_rayl, freq);
        let typed = TransducerSensitivity::from_parameters_typed(
            coupling,
            Area::from_base(area),
            AcousticImpedance::from_base(z_rayl),
            Frequency::from_base(freq),
        );

        assert!((typed.transmit_sensitivity - raw.transmit_sensitivity).abs() < 1e-12);
        assert!((typed.receive_sensitivity - raw.receive_sensitivity).abs() < 1e-18);
        assert!((typed.max_pressure_typed().into_base() - raw.max_pressure * 1.0e6).abs() < 1e-6);

        let snr_raw = raw.calculate_snr(0.05, 0.1, 0.5, freq);
        let snr_typed = typed.calculate_snr_typed(
            Length::from_base(0.05),
            0.1,
            0.5,
            Frequency::from_base(freq),
        );
        assert!((snr_typed - snr_raw).abs() < 1e-12);
    }
}
