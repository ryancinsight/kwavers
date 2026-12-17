//! Array delay laws.
//!
//! # Sign conventions (load-bearing)
//!
//! - **Firing delays** (`*_firing_delays`, seconds) are transmit time delays:
//!   element `i` is driven by `s(t − τ_i)`. They are non-negative with
//!   `min_i τ_i = 0`, so a causal drive starts at `t = 0`.
//! - [`focus_phase_delays`] (radians) is the same law at one frequency,
//!   `φ_i = ω τ_i`; it is a delay, applied as `s(t − φ_i/ω)`.
//! - [`plane_wave_phase_delays`] and [`spherical_steering_phase_delays`]
//!   (radians) are narrowband steering-vector phases `φ_i = −k n̂·r_i`, the
//!   phase of `exp(−j k n̂·r_i)`. That is `−ω` times the plane-wave arrival
//!   time, so these are *not* transmit delays. To launch a plane wave along
//!   `n̂`, fire with [`plane_wave_firing_delays`].
//!
//! The laws take element positions as any `P: Copy + Into<[f64; 3]>`, so
//! `[f64; 3]` arrays and `(f64, f64, f64)` tuples are read in place without a
//! converted copy.
//!
//! # References
//!
//! - Szabo, T. L. (2014). *Diagnostic Ultrasound Imaging: Inside Out*, 2nd ed.,
//!   §7.3 (electronic focusing and steering delays).
//! - Montaldo, G., Tanter, M., Bercoff, J., Benech, N. & Fink, M. (2009).
//!   "Coherent plane-wave compounding for very high frame rate
//!   ultrasonography and transient elastography." IEEE TUFFC 56(3), 489–506,
//!   §II (transmit and receive delays of the compounding beamformer).

use kwavers_core::constants::numerical::TWO_PI;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array1;

/// Transmit firing delays \[s\] that focus an array at `focal_point`.
///
/// `τ_i = (max_j d_j − d_i)/c` with `d_i = |focal_point − r_i|`. The farthest
/// element fires first (`τ = 0`) and every wavefront reaches the focus at
/// `max_j d_j / c` (Szabo 2014, §7.3).
///
/// # Errors
/// - Returns `KwaversError::InvalidInput` if `element_positions` is empty, a
///   position or `focal_point` is non-finite, `sound_speed` is not positive and
///   finite, or every element sits on the focus.
pub fn focus_firing_delays<P: Copy + Into<[f64; 3]>>(
    element_positions: &[P],
    focal_point: [f64; 3],
    sound_speed: f64,
) -> KwaversResult<Array1<f64>> {
    validate_positive("Sound speed", sound_speed)?;
    let distances = focal_distances(element_positions, focal_point)?;
    let max_distance = distances.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_distance.is_finite() || max_distance <= 0.0 {
        return Err(KwaversError::InvalidInput(
            "Maximum distance is non-positive or non-finite".into(),
        ));
    }
    let mut delays = Array1::<f64>::zeros([distances.len()]);
    for (delay, &distance) in delays.iter_mut().zip(&distances) {
        *delay = (max_distance - distance) / sound_speed;
    }
    Ok(delays)
}

/// Transmit phase delays \[rad\] that focus at `focal_point`: `φ_i = ω τ_i`
/// with `τ_i` from [`focus_firing_delays`], applied as `s(t − φ_i/ω)`.
///
/// # Errors
/// - Returns `KwaversError::InvalidInput` if `frequency` is not positive and
///   finite, or for any input [`focus_firing_delays`] rejects.
pub fn focus_phase_delays<P: Copy + Into<[f64; 3]>>(
    element_positions: &[P],
    focal_point: [f64; 3],
    frequency: f64,
    sound_speed: f64,
) -> KwaversResult<Array1<f64>> {
    validate_positive("Frequency", frequency)?;
    firing_to_phase_delays(
        focus_firing_delays(element_positions, focal_point, sound_speed)?,
        frequency,
    )
}

/// Transmit phase delays \[rad\] `φ_i = ω τ_i` at `frequency` from firing
/// delays `τ_i` \[s\]: the same delay, applied as `s(t − φ_i/ω)`.
///
/// # Errors
/// - Returns `KwaversError::InvalidInput` if `frequency` is not positive and
///   finite.
pub fn firing_to_phase_delays(
    mut firing_delays: Array1<f64>,
    frequency: f64,
) -> KwaversResult<Array1<f64>> {
    validate_positive("Frequency", frequency)?;
    let omega = TWO_PI * frequency;
    for delay in firing_delays.iter_mut() {
        *delay *= omega;
    }
    Ok(firing_delays)
}

/// Transmit firing delays \[s\] that launch a plane wave along unit `direction`.
///
/// `τ_i = (n̂·r_i − min_j n̂·r_j)/c`: an element farther along `n̂` fires later,
/// by the time the wavefront takes to reach it (Szabo 2014, §7.3).
///
/// # Errors
/// - Returns `KwaversError::InvalidInput` if `element_positions` is empty or
///   non-finite, `direction` is not a unit vector, or `sound_speed` is not
///   positive and finite.
pub fn plane_wave_firing_delays<P: Copy + Into<[f64; 3]>>(
    element_positions: &[P],
    direction: [f64; 3],
    sound_speed: f64,
) -> KwaversResult<Array1<f64>> {
    validate_positive("Sound speed", sound_speed)?;
    let projections = projections(element_positions, direction)?;
    let min_projection = projections.iter().copied().fold(f64::INFINITY, f64::min);
    let mut delays = Array1::<f64>::zeros([projections.len()]);
    for (delay, &projection) in delays.iter_mut().zip(&projections) {
        *delay = (projection - min_projection) / sound_speed;
    }
    Ok(delays)
}

/// Narrowband plane-wave steering-vector phases \[rad\]: `φ_i = −k n̂·r_i`.
///
/// This is the phase of `exp(−j k n̂·r_i)` (see the module sign conventions);
/// it is not a transmit delay.
///
/// # Errors
/// - Returns `KwaversError::InvalidInput` if `element_positions` is empty or
///   non-finite, `direction` is not a unit vector, or `frequency` or
///   `sound_speed` is not positive and finite.
pub fn plane_wave_phase_delays<P: Copy + Into<[f64; 3]>>(
    element_positions: &[P],
    direction: [f64; 3],
    frequency: f64,
    sound_speed: f64,
) -> KwaversResult<Array1<f64>> {
    validate_positive("Frequency", frequency)?;
    validate_positive("Sound speed", sound_speed)?;
    let wavenumber = TWO_PI * frequency / sound_speed;
    let projections = projections(element_positions, direction)?;
    let mut phases = Array1::<f64>::zeros([projections.len()]);
    for (phase, &projection) in phases.iter_mut().zip(&projections) {
        *phase = -wavenumber * projection;
    }
    Ok(phases)
}

/// Narrowband steering-vector phases \[rad\] toward polar angle `theta` and
/// azimuth `phi`; [`plane_wave_phase_delays`] along [`spherical_direction`].
///
/// # Errors
/// - Returns `KwaversError::InvalidInput` if the angles are non-finite, or for
///   any input [`plane_wave_phase_delays`] rejects.
pub fn spherical_steering_phase_delays<P: Copy + Into<[f64; 3]>>(
    element_positions: &[P],
    theta: f64,
    phi: f64,
    frequency: f64,
    sound_speed: f64,
) -> KwaversResult<Array1<f64>> {
    let direction = spherical_direction(theta, phi)?;
    plane_wave_phase_delays(element_positions, direction, frequency, sound_speed)
}

/// Transmit firing delays \[s\] that steer toward polar angle `theta` and
/// azimuth `phi`; [`plane_wave_firing_delays`] along [`spherical_direction`].
///
/// # Errors
/// - Returns `KwaversError::InvalidInput` if the angles are non-finite, or for
///   any input [`plane_wave_firing_delays`] rejects.
pub fn spherical_steering_firing_delays<P: Copy + Into<[f64; 3]>>(
    element_positions: &[P],
    theta: f64,
    phi: f64,
    sound_speed: f64,
) -> KwaversResult<Array1<f64>> {
    let direction = spherical_direction(theta, phi)?;
    plane_wave_firing_delays(element_positions, direction, sound_speed)
}

/// Unit direction `(sin θ cos φ, sin θ sin φ, cos θ)` for polar angle `theta`
/// from +z and azimuth `phi` in the xy-plane.
///
/// # Errors
/// - Returns `KwaversError::InvalidInput` if either angle is non-finite.
pub fn spherical_direction(theta: f64, phi: f64) -> KwaversResult<[f64; 3]> {
    if !theta.is_finite() || !phi.is_finite() {
        return Err(KwaversError::InvalidInput(
            "Steering angles must be finite".into(),
        ));
    }
    Ok([
        theta.sin() * phi.cos(),
        theta.sin() * phi.sin(),
        theta.cos(),
    ])
}

/// Transmit leg \[s\] of coherent plane-wave compounding: the time at which a
/// plane wave tilted by `tilt_angle` from +z, launched through the origin at
/// `t = 0`, reaches pixel `(x, z)`: `(x sin θ + z cos θ)/c` (Montaldo et al.
/// 2009, §II).
#[must_use]
pub fn plane_wave_transmit_delay(
    pixel_x: f64,
    pixel_z: f64,
    tilt_angle: f64,
    sound_speed: f64,
) -> f64 {
    pixel_x.mul_add(tilt_angle.sin(), pixel_z * tilt_angle.cos()) / sound_speed
}

/// Receive leg \[s\] from pixel `(x, z)` back to an element at `(x_e, 0)`:
/// `√((x − x_e)² + z²)/c` (Montaldo et al. 2009, §II).
#[must_use]
pub fn receive_delay(pixel_x: f64, pixel_z: f64, element_x: f64, sound_speed: f64) -> f64 {
    (pixel_x - element_x).hypot(pixel_z) / sound_speed
}

/// Round-trip delay \[s\] of coherent plane-wave compounding for an element at
/// `(x_e, 0)` and pixel `(x, z)`:
/// `τ = (x sin θ + z cos θ + √((x − x_e)² + z²))/c` (Montaldo et al. 2009, §II),
/// the sum of [`plane_wave_transmit_delay`] and [`receive_delay`].
#[must_use]
pub fn plane_wave_compounding_delay(
    pixel_x: f64,
    pixel_z: f64,
    element_x: f64,
    tilt_angle: f64,
    sound_speed: f64,
) -> f64 {
    plane_wave_transmit_delay(pixel_x, pixel_z, tilt_angle, sound_speed)
        + receive_delay(pixel_x, pixel_z, element_x, sound_speed)
}

fn validate_positive(name: &str, value: f64) -> KwaversResult<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(KwaversError::InvalidInput(format!(
            "{name} must be positive and finite, got {value}"
        )))
    }
}

fn validate_positions<P: Copy + Into<[f64; 3]>>(element_positions: &[P]) -> KwaversResult<()> {
    if element_positions.is_empty() {
        return Err(KwaversError::InvalidInput(
            "Element positions array is empty".into(),
        ));
    }
    match element_positions
        .iter()
        .position(|&pos| !pos.into().iter().all(|x| x.is_finite()))
    {
        Some(i) => Err(KwaversError::InvalidInput(format!(
            "Element position {i} contains non-finite values"
        ))),
        None => Ok(()),
    }
}

fn focal_distances<P: Copy + Into<[f64; 3]>>(
    element_positions: &[P],
    focal_point: [f64; 3],
) -> KwaversResult<Vec<f64>> {
    validate_positions(element_positions)?;
    if !focal_point.iter().all(|x| x.is_finite()) {
        return Err(KwaversError::InvalidInput(
            "Focal point contains non-finite values".into(),
        ));
    }
    Ok(element_positions
        .iter()
        .map(|&pos| super::distance3(focal_point, pos.into()))
        .collect())
}

fn projections<P: Copy + Into<[f64; 3]>>(
    element_positions: &[P],
    direction: [f64; 3],
) -> KwaversResult<Vec<f64>> {
    validate_positions(element_positions)?;
    let dir_norm_sq = direction[2].mul_add(
        direction[2],
        direction[1].mul_add(direction[1], direction[0].powi(2)),
    );
    if !dir_norm_sq.is_finite() {
        return Err(KwaversError::InvalidInput(
            "Direction vector contains non-finite values".into(),
        ));
    }
    if (dir_norm_sq - 1.0).abs() > 1e-6 {
        return Err(KwaversError::InvalidInput(format!(
            "Direction must be unit vector, got norm² = {} (norm = {})",
            dir_norm_sq,
            dir_norm_sq.sqrt()
        )));
    }
    Ok(element_positions
        .iter()
        .map(|&pos| {
            let pos: [f64; 3] = pos.into();
            pos[2].mul_add(
                direction[2],
                pos[0].mul_add(direction[0], pos[1] * direction[1]),
            )
        })
        .collect())
}

/// Calculate beam width.
/// # Errors
/// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
///
pub fn calculate_beam_width(
    aperture_size: f64,
    frequency: f64,
    sound_speed: f64,
) -> KwaversResult<f64> {
    if !aperture_size.is_finite() || aperture_size <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "Aperture size must be positive and finite, got {}",
            aperture_size
        )));
    }

    if !frequency.is_finite() || frequency <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "Frequency must be positive and finite, got {}",
            frequency
        )));
    }

    if !sound_speed.is_finite() || sound_speed <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "Sound speed must be positive and finite, got {}",
            sound_speed
        )));
    }

    let wavelength = sound_speed / frequency;
    Ok(1.22 * wavelength / aperture_size)
}
/// Calculate focal zone.
/// # Errors
/// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
///
pub fn calculate_focal_zone(
    aperture_size: f64,
    focal_distance: f64,
    frequency: f64,
    sound_speed: f64,
) -> KwaversResult<f64> {
    if !aperture_size.is_finite() || aperture_size <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "Aperture size must be positive and finite, got {}",
            aperture_size
        )));
    }

    if !focal_distance.is_finite() || focal_distance <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "Focal distance must be positive and finite, got {}",
            focal_distance
        )));
    }

    if !frequency.is_finite() || frequency <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "Frequency must be positive and finite, got {}",
            frequency
        )));
    }

    if !sound_speed.is_finite() || sound_speed <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "Sound speed must be positive and finite, got {}",
            sound_speed
        )));
    }

    let wavelength = sound_speed / frequency;
    let f_number = focal_distance / aperture_size;
    Ok(7.0 * wavelength * f_number.powi(2))
}

#[cfg(test)]
mod tests;
