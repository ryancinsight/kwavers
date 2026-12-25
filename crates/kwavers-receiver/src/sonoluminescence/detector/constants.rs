//! Physical constants for sonoluminescence detection.

/// Minimum temperature for sonoluminescence (K)
/// Based on Brenner et al. (2002)
pub const MIN_TEMPERATURE_SL: f64 = 5000.0;

/// Minimum radius compression ratio (`R₀/R`) for sonoluminescence detection.
///
/// Note: this is a **minimum** threshold on `R₀/R` (> 1 under compression),
/// distinct from `BubbleStateFields::compression_ratio` (`V/V₀ = (R/R₀)³`).
/// Based on Yasui (1997).
pub const MIN_RADIUS_COMPRESSION_SL: f64 = 10.0;

/// Legacy alias for [`MIN_RADIUS_COMPRESSION_SL`].
///
/// Deprecated because the name implies a maximum even though the detector uses
/// it as a minimum threshold on `R₀/R`.
#[deprecated(note = "use MIN_RADIUS_COMPRESSION_SL (used as a minimum threshold on R0/R)")]
pub const MAX_COMPRESSION_RATIO: f64 = MIN_RADIUS_COMPRESSION_SL;

/// Minimum acoustic pressure threshold for sonoluminescence onset (Pa).
///
/// Value: 1.0 MPa (= 1.0e6 Pa).
/// Reference: Brenner, Hilgenfeldt & Lohse (2002), Rev. Mod. Phys. 74, 425.
pub const MIN_PRESSURE_SL: f64 = 1.0e6;

/// Time window for event detection (s)
pub const EVENT_TIME_WINDOW: f64 = 1e-9;

/// Minimum photon count for detection
pub const MIN_PHOTON_COUNT: f64 = 1e3;
