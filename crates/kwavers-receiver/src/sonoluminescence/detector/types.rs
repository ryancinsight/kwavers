//! Data types for sonoluminescence detection.

use super::constants;

/// Sonoluminescence event data
#[derive(Debug, Clone)]
pub struct SonoluminescenceEvent {
    /// Time of event (s)
    pub time: f64,
    /// Position indices (i, j, k)
    pub position: (usize, usize, usize),
    /// Physical position (x, y, z) in meters
    pub physical_position: (f64, f64, f64),
    /// Peak temperature (K)
    pub peak_temperature: f64,
    /// Peak pressure (Pa)
    pub peak_pressure: f64,
    /// Radius compression ratio (`R₀/R`, ≥ 1 under compression).
    ///
    /// Note: distinct from `BubbleStateFields::compression_ratio`, which is `V/V₀ = (R/R₀)³`.
    pub compression_ratio: f64,
    /// Total photon count
    pub photon_count: f64,
    /// Peak wavelength (m)
    pub peak_wavelength: f64,
    /// Event duration (s)
    pub duration: f64,
    /// Energy released (J)
    pub energy: f64,
}

impl SonoluminescenceEvent {
    /// Event timestamp as a typed SI [`aequitas::systems::si::quantities::Time`].
    #[must_use]
    pub fn time_typed(&self) -> aequitas::systems::si::quantities::Time<f64> {
        aequitas::systems::si::quantities::Time::from_base(self.time)
    }

    /// Physical event position as typed SI [`aequitas::systems::si::quantities::Length`] coordinates.
    #[must_use]
    pub fn physical_position_typed(&self) -> [aequitas::systems::si::quantities::Length<f64>; 3] {
        [
            aequitas::systems::si::quantities::Length::from_base(self.physical_position.0),
            aequitas::systems::si::quantities::Length::from_base(self.physical_position.1),
            aequitas::systems::si::quantities::Length::from_base(self.physical_position.2),
        ]
    }

    /// Peak bubble temperature as a typed SI [`aequitas::systems::si::quantities::ThermodynamicTemperature`].
    #[must_use]
    pub fn peak_temperature_typed(
        &self,
    ) -> aequitas::systems::si::quantities::ThermodynamicTemperature<f64> {
        aequitas::systems::si::quantities::ThermodynamicTemperature::from_base(
            self.peak_temperature,
        )
    }

    /// Peak bubble pressure as a typed SI [`aequitas::systems::si::quantities::Pressure`].
    #[must_use]
    pub fn peak_pressure_typed(&self) -> aequitas::systems::si::quantities::Pressure<f64> {
        aequitas::systems::si::quantities::Pressure::from_base(self.peak_pressure)
    }

    /// Peak emission wavelength as a typed SI [`aequitas::systems::si::quantities::Length`].
    #[must_use]
    pub fn peak_wavelength_typed(&self) -> aequitas::systems::si::quantities::Length<f64> {
        aequitas::systems::si::quantities::Length::from_base(self.peak_wavelength)
    }

    /// Event duration as a typed SI [`aequitas::systems::si::quantities::Time`].
    #[must_use]
    pub fn duration_typed(&self) -> aequitas::systems::si::quantities::Time<f64> {
        aequitas::systems::si::quantities::Time::from_base(self.duration)
    }

    /// Radiated energy as a typed SI [`aequitas::systems::si::quantities::Energy`].
    #[must_use]
    pub fn energy_typed(&self) -> aequitas::systems::si::quantities::Energy<f64> {
        aequitas::systems::si::quantities::Energy::from_base(self.energy)
    }
}

/// Sonoluminescence detector configuration
#[derive(Debug, Clone)]
pub struct DetectorConfig {
    /// Enable spectral analysis
    pub spectral_analysis: bool,
    /// Enable time-resolved detection
    pub time_resolved: bool,
    /// Temperature threshold (K)
    pub temperature_threshold: f64,
    /// Pressure threshold (Pa)
    pub pressure_threshold: f64,
    /// Minimum radius compression ratio (`R₀/R`) threshold.
    pub compression_threshold: f64,
    /// Spatial resolution for clustering (m)
    pub spatial_resolution: f64,
    /// Time resolution for clustering (s)
    pub time_resolution: f64,
}

impl Default for DetectorConfig {
    fn default() -> Self {
        Self {
            spectral_analysis: true,
            time_resolved: true,
            temperature_threshold: constants::MIN_TEMPERATURE_SL,
            pressure_threshold: constants::MIN_PRESSURE_SL,
            compression_threshold: constants::MIN_RADIUS_COMPRESSION_SL,
            spatial_resolution: 1e-6, // 1 μm
            time_resolution: 1e-10,   // 100 ps
        }
    }
}

/// Statistics about sonoluminescence events
#[derive(Debug, Default, Clone)]
pub struct SonoluminescenceStatistics {
    /// Total number of events detected
    pub total_events: usize,
    /// Total photon count
    pub total_photons: f64,
    /// Total energy released (J)
    pub total_energy: f64,
    /// Maximum temperature observed (K)
    pub max_temperature: f64,
    /// Average temperature of events (K)
    pub avg_temperature: f64,
    /// Event rate (events/s)
    pub event_rate: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detector_config_uses_min_radius_compression_constant() {
        let cfg = DetectorConfig::default();
        assert!((cfg.compression_threshold - constants::MIN_RADIUS_COMPRESSION_SL).abs() < 1e-12);
    }

    #[test]
    fn sonoluminescence_event_typed_accessors_preserve_si_values() {
        let ev = SonoluminescenceEvent {
            time: 1.5e-6,
            position: (1, 2, 3),
            physical_position: (0.01, 0.02, 0.03),
            peak_temperature: 8000.0,
            peak_pressure: 5.0e8,
            compression_ratio: 12.0,
            photon_count: 1.0e5,
            peak_wavelength: 362.0e-9,
            duration: 1.0e-10,
            energy: 2.5e-14,
        };

        assert!((ev.time_typed().into_base() - ev.time).abs() < 1e-18);
        let pos = ev.physical_position_typed();
        assert!((pos[0].into_base() - 0.01).abs() < 1e-15);
        assert!((pos[1].into_base() - 0.02).abs() < 1e-15);
        assert!((pos[2].into_base() - 0.03).abs() < 1e-15);
        assert!((ev.peak_temperature_typed().into_base() - 8000.0).abs() < 1e-12);
        assert!((ev.peak_pressure_typed().into_base() - 5.0e8).abs() < 1e-6);
        assert!((ev.peak_wavelength_typed().into_base() - 362.0e-9).abs() < 1e-18);
        assert!((ev.duration_typed().into_base() - 1.0e-10).abs() < 1e-20);
        assert!((ev.energy_typed().into_base() - 2.5e-14).abs() < 1e-24);
    }
}
