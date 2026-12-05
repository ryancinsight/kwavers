//! Water properties and attenuation models
//!
//! Implements water property calculations based on:
//! - Marczak (1997): Sound speed model (k-wave compatible)
//! - Jones & Harris (1992): Density model (k-wave compatible)
//! - Beyer (1960): Nonlinear parameter B/A (k-wave compatible)
//! - Francois & Garrison (1982): Absorption model
//! - Pinkerton (1949): Simplified absorption model

mod if97;

pub use if97::{if97_liquid_sound_speed, if97_saturation_pressure};

use super::acoustic_parameters::DB_TO_NP;

/// Water properties and attenuation models
#[derive(Debug)]
pub struct WaterProperties;

impl WaterProperties {
    // Sound speed polynomial coefficients — Marczak (1997)
    // Reference: R. Marczak (1997). "The sound velocity in water as a function of
    // temperature". Journal of Research of NIST, 102(6), 561-567.
    // Valid range: 0–95 °C.  Matches k-wave-python `water_sound_speed`.
    const SOUND_SPEED_C0: f64 = 1.402385e3;
    const SOUND_SPEED_C1: f64 = 5.038813;
    const SOUND_SPEED_C2: f64 = -5.779136e-2;
    const SOUND_SPEED_C3: f64 = 3.287156e-4;
    const SOUND_SPEED_C4: f64 = -1.398845e-6;
    const SOUND_SPEED_C5: f64 = 2.787860e-9;

    // Water density polynomial coefficients — Jones & Harris (1992)
    // Reference: F. E. Jones and G. L. Harris (1992) "ITS-90 Density of Water
    // Formulation for Volumetric Standards Calibration," Journal of Research of
    // NIST, 97(3), 335-340.
    // Valid range: 5–40 °C.  Matches k-wave-python `water_density`.
    const JONES_A: f64 = 999.84847;
    const JONES_B: f64 = 6.337563e-2;
    const JONES_C: f64 = -8.523829e-3;
    const JONES_D: f64 = 6.943248e-5;
    const JONES_E: f64 = -3.821216e-7;

    // Nonlinear parameter B/A polynomial coefficients — Beyer (1960)
    // Reference: R. T. Beyer (1960) "Parameter of nonlinearity in fluids,"
    // J. Acoust. Soc. Am., 32(6), 719-721.
    // Valid range: 0–100 °C.  Matches k-wave-python `water_non_linearity`.
    const BEYER_BA_C0: f64 = 4.186533937275504;
    const BEYER_BA_C1: f64 = 5.380874771364909e-2;
    const BEYER_BA_C2: f64 = -9.355518377254833e-4;
    const BEYER_BA_C3: f64 = 1.047843302423604e-5;
    const BEYER_BA_C4: f64 = -4.587913769504693e-8;

    /// Calculate water density as function of temperature.
    ///
    /// Uses Jones & Harris (1992) 4th-order polynomial for air-saturated water.
    /// Valid range: 5–40 °C.
    ///
    /// # Arguments
    /// * `temperature` — Temperature in degrees Celsius
    ///
    /// # Returns
    /// Density in kg/m³
    #[must_use]
    pub fn density(temperature: f64) -> f64 {
        let t = temperature;
        Self::JONES_E.mul_add(
            t.powi(4),
            Self::JONES_D.mul_add(
                t.powi(3),
                Self::JONES_C.mul_add(t.powi(2), Self::JONES_B.mul_add(t, Self::JONES_A)),
            ),
        )
    }

    /// Calculate water sound speed as function of temperature.
    ///
    /// Uses Marczak (1997) 5th-order polynomial.
    /// Valid range: 0–95 °C.
    ///
    /// # Arguments
    /// * `temperature` — Temperature in degrees Celsius
    ///
    /// # Returns
    /// Sound speed in m/s
    #[must_use]
    pub fn sound_speed(temperature: f64) -> f64 {
        let t = temperature;
        Self::SOUND_SPEED_C5.mul_add(
            t.powi(5),
            Self::SOUND_SPEED_C4.mul_add(
                t.powi(4),
                Self::SOUND_SPEED_C3.mul_add(
                    t.powi(3),
                    Self::SOUND_SPEED_C2.mul_add(
                        t.powi(2),
                        Self::SOUND_SPEED_C1.mul_add(t, Self::SOUND_SPEED_C0),
                    ),
                ),
            ),
        )
    }

    /// Calculate water nonlinear parameter B/A as function of temperature.
    ///
    /// Uses Beyer (1960) 4th-order polynomial fit.
    /// Valid range: 0–100 °C.
    ///
    /// # Arguments
    /// * `temperature` — Temperature in degrees Celsius
    ///
    /// # Returns
    /// Dimensionless B/A parameter
    #[must_use]
    pub fn nonlinear_parameter(temperature: f64) -> f64 {
        let t = temperature;
        Self::BEYER_BA_C4.mul_add(
            t.powi(4),
            Self::BEYER_BA_C3.mul_add(
                t.powi(3),
                Self::BEYER_BA_C2
                    .mul_add(t.powi(2), Self::BEYER_BA_C1.mul_add(t, Self::BEYER_BA_C0)),
            ),
        )
    }

    /// Calculate ultrasonic absorption in distilled water.
    ///
    /// Uses Pinkerton (1949) model: 7th-order polynomial in temperature,
    /// quadratic in frequency.  Matches k-wave-python `water_absorption`.
    ///
    /// # Arguments
    /// * `frequency_mhz` — Frequency in MHz
    /// * `temperature`   — Temperature in degrees Celsius (0–60 °C)
    ///
    /// # Returns
    /// Absorption in dB/cm
    ///
    /// # References
    /// J. M. M. Pinkerton (1949) "The Absorption of Ultrasonic Waves in
    /// Liquids and its Relation to Molecular Constitution," Proceedings of
    /// the Physical Society. Section B, 2, 129-141.
    #[must_use]
    pub fn absorption_pinkerton(frequency_mhz: f64, temperature: f64) -> f64 {
        const NEPER2DB: f64 = crate::constants::acoustic_parameters::NP_TO_DB;
        const A: [f64; 8] = [
            56.723_531_840_522_71,
            -2.899633796917384,
            0.099253401567561,
            -0.002067402501557,
            2.189417428917596e-05,
            -6.210860973978427e-08,
            -6.402634551821596e-10,
            3.869387679459408e-12,
        ];

        let t = temperature;
        let a_on_fsqr = A[7].mul_add(
            t.powi(7),
            A[6].mul_add(
                t.powi(6),
                A[5].mul_add(
                    t.powi(5),
                    A[4].mul_add(
                        t.powi(4),
                        A[3].mul_add(t.powi(3), A[2].mul_add(t.powi(2), A[1].mul_add(t, A[0]))),
                    ),
                ),
            ),
        ) * 1e-17;

        NEPER2DB * 1e12 * frequency_mhz * frequency_mhz * a_on_fsqr
    }

    /// Calculate seawater absorption with the Francois & Garrison (1982) model.
    ///
    /// Sums the boric-acid and magnesium-sulfate relaxations and the
    /// pure-water viscous term, each with its pressure (depth) correction.
    /// Depth enters every correction in metres, as in the published fit.
    ///
    /// # Arguments
    /// * `frequency` — Frequency in Hz
    /// * `temperature` — Temperature in degrees Celsius
    /// * `depth` — Depth in metres
    /// * `salinity` — Salinity in parts per thousand
    /// * `ph` — pH
    ///
    /// # Returns
    /// Absorption in Np/m
    ///
    /// # References
    /// R. E. Francois and G. R. Garrison (1982) "Sound absorption based on
    /// ocean measurements. Part II: Boric acid contribution and equation for
    /// total absorption," J. Acoust. Soc. Am. 72(6), 1879-1890.
    #[must_use]
    pub fn absorption_coefficient(
        frequency: f64,   // Hz
        temperature: f64, // Celsius
        depth: f64,       // meters
        salinity: f64,    // parts per thousand
        ph: f64,          // pH value
    ) -> f64 {
        let f = frequency / 1e3; // Convert to kHz
        let t = temperature;
        let s = salinity;
        let d = depth; // metres in every pressure correction
        let theta = 273.0 + t;
        // The fit's own sound speed, with salinity and depth terms.
        let c = 0.0167f64.mul_add(d, 1.19f64.mul_add(s, 3.21f64.mul_add(t, 1412.0)));

        // Boric acid contribution
        let f1 = 2.8 * (s / 35.0).sqrt() * 10.0_f64.powf(4.0 - 1245.0 / theta);
        let a1 = 8.86 / c * 10.0_f64.powf(0.78f64.mul_add(ph, -5.0));
        let p1 = 1.0;
        let boric = a1 * p1 * f1 * f * f / (f1 * f1 + f * f);

        // Magnesium sulfate contribution
        let f2 = 8.17 * 10.0_f64.powf(8.0 - 1990.0 / theta) / 0.0018f64.mul_add(s - 35.0, 1.0);
        let a2 = 21.44 * s / c * 0.025f64.mul_add(t, 1.0);
        let p2 = (6.2e-9 * d).mul_add(d, 1.37e-4f64.mul_add(-d, 1.0));
        let magnesium = a2 * p2 * f2 * f * f / (f2 * f2 + f * f);

        // Pure water contribution
        let a3 = if t <= 20.0 {
            (1.50e-8 * t * t).mul_add(
                -t,
                (9.11e-7 * t).mul_add(t, 2.59e-5f64.mul_add(-t, 4.937e-4)),
            )
        } else {
            (6.5e-10 * t * t).mul_add(
                -t,
                (1.45e-7 * t).mul_add(t, 1.146e-5f64.mul_add(-t, 3.964e-4)),
            )
        };
        let p3 = (4.9e-10 * d).mul_add(d, 3.83e-5f64.mul_add(-d, 1.0));
        let water = a3 * p3 * f * f;

        // Total absorption in dB/km, convert to Np/m with the exact
        // dB -> Np factor (DB_TO_NP); the 0.1151 truncation deviates
        // by up to 0.033%.
        let alpha_db_per_km = boric + magnesium + water;
        alpha_db_per_km * DB_TO_NP / 1e3
    }
}

#[cfg(test)]
mod tests {
    use super::WaterProperties;

    /// Francois-Garrison absorption is positive, finite, and strictly
    /// increasing with frequency across the 10 kHz–1 MHz ocean band at
    /// standard conditions (all three relaxation/pure-water terms grow
    /// with `f` there). Factor exactness holds by construction: this is
    /// the only remaining `0.1151` site and it now uses `DB_TO_NP`,
    /// whose bits are pinned by `test_db_to_np_exact_value`.
    #[test]
    fn francois_garrison_positive_monotone_in_frequency() {
        // Standard ocean: 20 C, 35 ppt, 1000 m depth, pH 8.
        let (t, d, s, ph) = (20.0, 1000.0, 35.0, 8.0);
        let mut prev = 0.0;
        for f in [10e3, 50e3, 100e3, 500e3, 1e6] {
            let a = WaterProperties::absorption_coefficient(f, t, d, s, ph);
            assert!(a.is_finite() && a > prev, "non-monotone at {f} Hz: {a}");
            prev = a;
        }
    }

    /// Fresh water keeps only the pure-water term, A3 P3 f^2 dB/km. At
    /// 10 C, A3 = 4.937e-4 - 2.59e-5 T + 9.11e-7 T^2 - 1.50e-8 T^3
    /// = 3.108e-4 dB/(km kHz^2), and at 1000 m the pressure correction is
    /// P3 = 1 - 3.83e-5 D + 4.9e-10 D^2 = 0.96219 with D in metres.
    #[test]
    fn francois_garrison_pure_water_depth_correction_uses_metres() {
        use crate::constants::acoustic_parameters::DB_TO_NP;
        let surface = WaterProperties::absorption_coefficient(100e3, 10.0, 0.0, 0.0, 7.0);
        let deep = WaterProperties::absorption_coefficient(100e3, 10.0, 1000.0, 0.0, 7.0);
        let expected_surface = 3.108e-4 * 1e4 * DB_TO_NP / 1e3;
        assert!(
            (surface - expected_surface).abs() < 1e-12,
            "surface {surface}"
        );
        assert!(
            (deep / surface - 0.96219).abs() < 1e-12,
            "P3 {}",
            deep / surface
        );
    }

    /// The magnesium-sulfate relaxation dominates near 100 kHz in seawater,
    /// so its depth correction P2 = 1 - 1.37e-4 D + 6.2e-9 D^2 (D in metres)
    /// must reduce absorption at 4 km by roughly 40-50%, not by the 0.05% a
    /// kilometre-scaled depth would give.
    #[test]
    fn francois_garrison_seawater_depth_reduces_relaxation_absorption() {
        let surface = WaterProperties::absorption_coefficient(100e3, 4.0, 0.0, 35.0, 8.0);
        let deep = WaterProperties::absorption_coefficient(100e3, 4.0, 4000.0, 35.0, 8.0);
        let ratio = deep / surface;
        assert!((0.5..0.65).contains(&ratio), "depth ratio {ratio}");
    }
}
