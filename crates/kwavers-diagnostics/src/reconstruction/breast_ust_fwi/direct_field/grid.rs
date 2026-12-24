use super::super::sampling::BreastUstGrid;
use aequitas::systems::si::units::Meter;
use kwavers_core::constants::numerical::FOUR_PI;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::fft::Complex64;
use kwavers_transducer::transducers::ElementPosition;
use leto::Array3;
use std::f64::consts::TAU;

pub(super) fn validate_sampling(
    sound_speed_m_s: f64,
    spacing_m: f64,
    time_step_s: f64,
) -> KwaversResult<()> {
    if !sound_speed_m_s.is_finite() || sound_speed_m_s <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "sound_speed_m_s must be positive and finite, got {sound_speed_m_s}"
        )));
    }
    if !spacing_m.is_finite() || spacing_m <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "spacing_m must be positive and finite, got {spacing_m}"
        )));
    }
    if !time_step_s.is_finite() || time_step_s <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "time_step_s must be positive and finite, got {time_step_s}"
        )));
    }
    Ok(())
}

pub(super) fn source_mask(
    grid: &BreastUstGrid,
    source_indices: &[(usize, usize, usize)],
) -> KwaversResult<Array3<Complex64>> {
    if source_indices.is_empty() {
        return Err(KwaversError::InvalidInput(
            "at least one source index is required".into(),
        ));
    }
    let [nx, ny, nz] = grid.shape();
    let mut mask = Array3::<Complex64>::zeros([nx, ny, nz]);
    for &(ix, iy, iz) in source_indices {
        if ix >= nx || iy >= ny || iz >= nz {
            return Err(KwaversError::InvalidInput(format!(
                "source index {:?} lies outside grid {:?}",
                (ix, iy, iz),
                grid.shape()
            )));
        }
        mask[[ix, iy, iz]] += Complex64::new(1.0, 0.0);
    }
    Ok(mask)
}

#[inline]
pub(super) fn angular_mode(index: usize, count: usize, spacing_m: f64) -> f64 {
    let signed_index = if index <= count / 2 {
        index as f64
    } else {
        index as f64 - count as f64
    };
    TAU * signed_index / (count as f64 * spacing_m)
}

#[inline]
pub(super) fn wavenumber_magnitude(grid: &BreastUstGrid, ix: usize, iy: usize, iz: usize) -> f64 {
    let [nx, ny, nz] = grid.shape();
    let [dx, dy, dz] = grid.spacing().map(|spacing| spacing.in_unit::<Meter>());
    let kx = angular_mode(ix, nx, dx);
    let ky = angular_mode(iy, ny, dy);
    let kz = angular_mode(iz, nz, dz);
    (kx * kx + ky * ky + kz * kz).sqrt()
}

/// Free-space outgoing Helmholtz Green's function `e^{-ikr} / (4πr)` matching
/// the `e^{-iωt}` DFT demodulation convention used by PSTD frequency bins.
#[inline]
pub(super) fn outgoing_green(
    source: ElementPosition,
    receiver: ElementPosition,
    wavenumber_rad_per_m: f64,
    min_distance_m: f64,
) -> Complex64 {
    let distance = distance_m(source, receiver).max(min_distance_m);
    let phase = -wavenumber_rad_per_m * distance;
    Complex64::new(phase.cos(), phase.sin()) / (FOUR_PI * distance)
}

#[inline]
pub(super) fn distance_m(a: ElementPosition, b: ElementPosition) -> f64 {
    let dx = a.x.in_unit::<Meter>() - b.x.in_unit::<Meter>();
    let dy = a.y.in_unit::<Meter>() - b.y.in_unit::<Meter>();
    let dz = a.z.in_unit::<Meter>() - b.z.in_unit::<Meter>();
    (dx * dx + dy * dy + dz * dz).sqrt()
}
