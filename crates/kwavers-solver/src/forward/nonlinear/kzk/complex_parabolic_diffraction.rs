//! Complex-valued parabolic diffraction for the KZK equation.
//!
//! ## Transfer function
//!
//! ```text
//! H(k_T) = exp(−i k_T² Δz / (2k₀)),   k₀ = ω₀/c₀
//! ```
//!
//! It solves `∂P̂/∂z = −i k_T²/(2k₀) P̂` exactly. The sign is negative: the
//! opposite one applies the conjugate propagator and reverses the curvature of
//! every wavefront. Keeping the complex field, not its real part, conserves the
//! energy of the beam.
//!
//! ## References
//!
//! - Lee Y-S, Hamilton MF (1995). J. Acoust. Soc. Am. 97(2), 906–917, eq. (4).
//! - Aanonsen SI et al. (1984). J. Acoust. Soc. Am. 75(3), 749–768, §3.

use kwavers_math::fft::Complex64;

use super::transverse_diffraction::{TransverseDiffraction, TransverseScheme};

/// Paraxial propagator, valid for beam half-angles below about 17°.
#[derive(Debug)]
pub struct Parabolic;

impl TransverseScheme for Parabolic {
    fn transfer(kt2: f64, k0: f64, step_size: f64) -> Complex64 {
        let phase = kt2 * step_size / (2.0 * k0);
        Complex64::from_polar(1.0, -phase)
    }
}

/// Parabolic diffraction of the complex KZK field.
pub type ParabolicDiffractionOperator = TransverseDiffraction<Parabolic>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::nonlinear::kzk::constants::{
        DEFAULT_BEAM_WAIST, DEFAULT_FREQUENCY, DEFAULT_GRID_SIZE, DEFAULT_WAVELENGTH,
    };
    use crate::forward::nonlinear::kzk::KZKConfig;
    use crate::test_support::test_info;
    use crate::validation::measure_beam_radius;
    use eunomia::assert_relative_eq;
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
    use leto::Array2;
    use std::f64::consts::PI;

    #[test]
    fn test_complex_energy_conservation() {
        let config = KZKConfig {
            nx: 64,
            ny: 64,
            dx: DEFAULT_WAVELENGTH / 8.0,
            frequency: DEFAULT_FREQUENCY,
            c0: SOUND_SPEED_WATER_SIM,
            ..Default::default()
        };

        let mut op = ParabolicDiffractionOperator::new(&config);

        // Create complex Gaussian beam
        let beam_waist = DEFAULT_BEAM_WAIST;
        let mut field =
            Array2::<Complex64>::from_elem([config.nx, config.ny], Complex64::default());

        for i in 0..config.nx {
            for j in 0..config.ny {
                let x = (i as f64 - config.nx as f64 / 2.0) * config.dx;
                let y = (j as f64 - config.ny as f64 / 2.0) * config.dx;
                let r2 = x * x + y * y;
                field[[i, j]] = Complex64::new((-r2 / (beam_waist * beam_waist)).exp(), 0.0);
            }
        }

        let initial_energy: f64 = field.iter().map(|c| c.norm_sqr()).sum();

        // Propagate
        let dz = DEFAULT_WAVELENGTH;
        let mut field_view = field.view_mut();
        op.apply_complex(&mut field_view, dz);

        let final_energy: f64 = field.iter().map(|c| c.norm_sqr()).sum();

        test_info!("Complex field energy conservation:");
        test_info!("Initial energy: {:.6}", initial_energy);
        test_info!("Final energy: {:.6}", final_energy);
        test_info!("Energy ratio: {:.6}", final_energy / initial_energy);

        // Energy should be conserved
        assert!((final_energy / initial_energy - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_complex_gaussian_beam_propagation() {
        let config = KZKConfig {
            nx: DEFAULT_GRID_SIZE,
            ny: DEFAULT_GRID_SIZE,
            dx: DEFAULT_WAVELENGTH / 6.0,
            frequency: DEFAULT_FREQUENCY,
            c0: SOUND_SPEED_WATER_SIM,
            ..Default::default()
        };

        let mut op = ParabolicDiffractionOperator::new(&config);

        // Create complex Gaussian beam
        let beam_waist = DEFAULT_BEAM_WAIST;
        let mut field =
            Array2::<Complex64>::from_elem([config.nx, config.ny], Complex64::default());

        for i in 0..config.nx {
            for j in 0..config.ny {
                let x = (i as f64 - config.nx as f64 / 2.0) * config.dx;
                let y = (j as f64 - config.ny as f64 / 2.0) * config.dx;
                let r2 = x * x + y * y;
                field[[i, j]] = Complex64::new((-r2 / (beam_waist * beam_waist)).exp(), 0.0);
            }
        }

        // Propagate to Rayleigh distance
        let wavelength = config.c0 / config.frequency;
        let z_r = PI * beam_waist * beam_waist / wavelength;
        let steps = 50;
        let dz = z_r / steps as f64;

        for _ in 0..steps {
            let mut field_view = field.view_mut();
            op.apply_complex(&mut field_view, dz);
        }

        // Measure beam radius from intensity
        let intensity = field.mapv(|c| c.norm_sqr());
        let measured = measure_beam_radius(&intensity, config.dx);
        let expected = beam_waist * 2.0_f64.sqrt();

        test_info!("Complex field Gaussian beam test:");
        test_info!("Measured radius: {:.3}mm", measured * 1000.0);
        test_info!("Expected radius: {:.3}mm", expected * 1000.0);
        test_info!(
            "Error: {:.1}%",
            (measured - expected).abs() / expected * 100.0
        );

        // Should match within 5% with proper complex field handling
        assert_relative_eq!(measured, expected, epsilon = 0.05 * expected);
    }
}
