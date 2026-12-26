//! Scattered acoustic field calculation from bubble clouds
//!
//! ## Mathematical Foundation
//!
//! Linear monopole scattered pressure from a spherical gas bubble in liquid
//! (Commander & Prosperetti 1989; Leighton 1994 §4.1) driven by an incident
//! plane wave `p_inc(x, t) = p₀ cos(k_inc · x − ωt + φ)` evaluated at `t = 0`:
//! ```text
//! p_s(x) = p₀ · (f_s / r) · cos(k_inc · x_b + k·r + φ)        [Pa]
//! ```
//! where `p₀` [Pa] is the incident acoustic pressure amplitude, `k = 2πf / c`
//! [rad/m] is the scattered wavenumber, `k_inc = (2πf_inc / c) · d` [rad/m] is
//! the incident wavevector, `x_b` [m] is the bubble center, `r = |x − x_b|` [m]
//! is the distance from the bubble center, `φ` [rad] is the incident phase
//! offset, and `f_s` [m] is the damped monopole scattering length:
//! ```text
//! f_s = R · (ω/ω₀)² / √((1 − (ω/ω₀)²)² + (δ · ω/ω₀)²)
//! ```
//! consistent with the scattering cross-section `σ = 4π|f_s|²` used in
//! `MicrobubblePopulation::effective_scattering`.
//!
//! The cloud scattered field is the linear superposition over all active
//! bubbles (`Σ_j p_{s,j}`), evaluated on `self._grid` (honoring both spacing
//! and origin) when provided, or on a default 64³ grid with 0.1 mm spacing
//! centered on the origin.

use super::config::CloudBubble;
use super::simulator::CloudDynamics;
use kwavers_core::constants::cavitation::VISCOSITY_WATER;
use kwavers_core::constants::fundamental::{
    ATMOSPHERIC_PRESSURE, DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM,
};
use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use leto::Array3;
use std::collections::HashMap;

const DEFAULT_GRID_DIM: usize = 64;
const DEFAULT_GRID_SPACING_M: f64 = 1e-4;
const MIN_DISTANCE_FLOOR_M: f64 = 1e-6;

/// Scattered acoustic field from bubble cloud
#[derive(Debug)]
pub struct ScatteredField {
    /// Fundamental frequency scattered pressure (Pa)
    pub fundamental: Array3<f64>,
    /// Harmonic components (frequency -> pressure field, Pa)
    pub harmonics: HashMap<usize, Array3<f64>>,
    /// Center frequency (Hz)
    pub frequency: f64,
}

/// Damped linear monopole scattering length `f_s` (m) for a microbubble.
///
/// Consistent with `σ = 4π|f_s|²` in `MicrobubblePopulation::effective_scattering`.
fn monopole_scattering_length(
    bubble: &CloudBubble,
    frequency: f64,
    ambient_pressure: f64,
    liquid_density: f64,
    sound_speed: f64,
    liquid_viscosity: f64,
) -> f64 {
    let r = bubble.current_radius;
    if !r.is_finite() || r <= 0.0 {
        return 0.0;
    }

    let f0 = bubble
        .properties
        .resonance_frequency(ambient_pressure, liquid_density);
    if !f0.is_finite() || f0 <= 0.0 {
        return 0.0;
    }

    let omega = TWO_PI * frequency;
    let omega0 = TWO_PI * f0;

    let effective_viscosity = liquid_viscosity
        + (bubble.properties.shell_thickness / r) * bubble.properties.shell_viscosity;
    let delta_visc = 4.0 * effective_viscosity / (omega0 * liquid_density * r * r);
    let delta_rad = omega0 * r / sound_speed;
    let delta = delta_visc + delta_rad;

    let big_omega = omega / omega0;
    let omega2 = big_omega * big_omega;
    let denom = (delta * big_omega).hypot(1.0 - omega2);
    if !denom.is_finite() || denom <= 0.0 {
        return 0.0;
    }

    r * omega2 / denom
}

impl CloudDynamics {
    /// Calculate scattered acoustic pressure field (Pa) from bubble cloud.
    ///
    /// Returns an all-zero field when there are no active bubbles, no incident
    /// field has been set, or the incident pressure amplitude is zero.
    ///
    /// # Errors
    /// - Returns [`KwaversError::Validation`] if `frequency` is not finite and positive.
    ///
    pub fn calculate_scattered_field(&self, frequency: f64) -> KwaversResult<ScatteredField> {
        if !frequency.is_finite() || frequency <= 0.0 {
            return Err(KwaversError::Validation(ValidationError::InvalidValue {
                parameter: "frequency".to_owned(),
                value: frequency,
                reason: "must be positive and finite".to_owned(),
            }));
        }

        let (nx, ny, nz, dx, dy, dz, ox, oy, oz) = if let Some(grid) = &self._grid {
            let (nx, ny, nz) = grid.dimensions();
            let (dx, dy, dz) = grid.spacing();
            (
                nx,
                ny,
                nz,
                dx,
                dy,
                dz,
                grid.x(0),
                grid.y(0),
                grid.z(0),
            )
        } else {
            let half = DEFAULT_GRID_DIM as f64 / 2.0;
            (
                DEFAULT_GRID_DIM,
                DEFAULT_GRID_DIM,
                DEFAULT_GRID_DIM,
                DEFAULT_GRID_SPACING_M,
                DEFAULT_GRID_SPACING_M,
                DEFAULT_GRID_SPACING_M,
                -half * DEFAULT_GRID_SPACING_M,
                -half * DEFAULT_GRID_SPACING_M,
                -half * DEFAULT_GRID_SPACING_M,
            )
        };

        let mut scattered_pressure = Array3::<f64>::zeros([nx, ny, nz]);
        let harmonics = HashMap::new();

        let Some(field) = &self.incident_field else {
            return Ok(ScatteredField {
                fundamental: scattered_pressure,
                harmonics,
                frequency,
            });
        };

        let p_inc = field.pressure_amplitude;
        if !p_inc.is_finite() || p_inc == 0.0 || self.bubbles.is_empty() {
            return Ok(ScatteredField {
                fundamental: scattered_pressure,
                harmonics,
                frequency,
            });
        }

        let sound_speed = if field.sound_speed.is_finite() && field.sound_speed > 0.0 {
            field.sound_speed
        } else {
            SOUND_SPEED_WATER_SIM
        };
        let k: f64 = TWO_PI * frequency / sound_speed;
        let k_inc: f64 = if field.frequency.is_finite() && field.frequency > 0.0 {
            TWO_PI * field.frequency / sound_speed
        } else {
            k
        };

        for bubble in &self.bubbles {
            if !bubble.active {
                continue;
            }

            let scattering_length = monopole_scattering_length(
                bubble,
                frequency,
                ATMOSPHERIC_PRESSURE,
                DENSITY_WATER_NOMINAL,
                sound_speed,
                VISCOSITY_WATER,
            );
            if scattering_length == 0.0 {
                continue;
            }

            let min_distance = bubble.current_radius.max(MIN_DISTANCE_FLOOR_M);
            let bubble_pos = &bubble.position;
            let incident_phase = k_inc
                * bubble_pos[2].mul_add(
                    field.direction[2],
                    bubble_pos[0].mul_add(field.direction[0], bubble_pos[1] * field.direction[1]),
                )
                + field.phase_offset;

            for i in 0..nx {
                let x = (i as f64).mul_add(dx, ox);
                let dx_pos = x - bubble_pos[0];
                let dx2 = dx_pos * dx_pos;
                for j in 0..ny {
                    let y = (j as f64).mul_add(dy, oy);
                    let dy_pos = y - bubble_pos[1];
                    let dx2_dy2 = dx2 + dy_pos * dy_pos;
                    for kz in 0..nz {
                        let z = (kz as f64).mul_add(dz, oz);
                        let dz_pos = z - bubble_pos[2];
                        let distance = (dx2_dy2 + dz_pos * dz_pos).sqrt();

                        if distance > min_distance {
                            let phase = k.mul_add(distance, incident_phase);
                            let contribution = p_inc * (scattering_length / distance) * phase.cos();
                            scattered_pressure[[i, j, kz]] += contribution;
                        }
                    }
                }
            }
        }

        Ok(ScatteredField {
            fundamental: scattered_pressure,
            harmonics,
            frequency,
        })
    }
}
