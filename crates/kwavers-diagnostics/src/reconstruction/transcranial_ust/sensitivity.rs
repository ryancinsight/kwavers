//! Finite-frequency source/receiver sensitivity assembly.

use std::f64::consts::TAU;

use super::{
    born::ActiveVoxel, config::SOUND_SPEED_TISSUE, medium::AcousticSlice,
    transducer::TranscranialBowlGeometry,
};
use aequitas::systems::si::{quantities::Length, units::Meter};
use gaia_cartesian::centered_sample_index;
use kwavers_core::constants::numerical::MPA_TO_PA;
use kwavers_core::constants::tissue_acoustics::DENSITY_BRAIN;
use kwavers_solver::inverse::linear_born_inversion::LinearBornInversionConfig;
use kwavers_transducer::transducers::TransducerGeometry;
use moirai_parallel::{for_each_chunk_mut_enumerated_with, Adaptive};

/// Build the row-normalized Born sensitivity matrix.
///
/// Rows are source-major, receiver-offset-major, frequency-major, and
/// harmonic-major.
/// The parallel chunk traversal preserves that deterministic row contract while
/// assigning independent rows to the Atlas Moirai provider.
pub(super) fn build_sensitivity_matrix(
    medium: &AcousticSlice,
    config: &LinearBornInversionConfig,
    geometry: &TranscranialBowlGeometry,
    active: &[ActiveVoxel],
    aberration_model: bool,
) -> Vec<f64> {
    let offset_count = config.receiver_offsets.len();
    let frequency_count = config.frequencies_hz.len();
    let harmonic_count = config.harmonic_count();
    let nrows = config.measurement_count(geometry.len());
    let ncols = active.len();
    let mut matrix = vec![0.0; nrows * ncols];
    let pixel_area = medium.spacing_m * medium.spacing_m;
    let receiver_indices = geometry.receiver_indices(&config.receiver_offsets);
    let attenuation_integrals = config
        .attenuation_model
        .then(|| build_element_voxel_attenuation_integrals(medium, geometry, active));
    // Skull-aberration phase: per-element→voxel travel-time τ = ∫dl/c(x) through
    // the CT-derived sound-speed map. When disabled the kernel falls back to a
    // constant reference-tissue phase k·(ds+dr). Precomputed per element-voxel pair
    // (mirrors the attenuation integrals) so each row reuses both legs.
    let traveltime_integrals = aberration_model
        .then(|| build_element_voxel_traveltime_integrals(medium, geometry, active));

    for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(&mut matrix, ncols, |row, row_values| {
        let source_idx = row / (offset_count * frequency_count * harmonic_count);
        let offset_idx = (row / (frequency_count * harmonic_count)) % offset_count;
        let frequency_idx = (row / harmonic_count) % frequency_count;
        let harmonic_idx = row % harmonic_count;
        let source = geometry.elements[source_idx];
        let receiver_idx = receiver_indices[source_idx * offset_count + offset_idx];
        let receiver = geometry.elements[receiver_idx];
        let frequency_hz = config.frequencies_hz[frequency_idx];
        let harmonic_order = harmonic_idx + 1;
        let channel_frequency_hz = harmonic_order as f64 * frequency_hz;
        let frequency_mhz = channel_frequency_hz * 1.0e-6;
        let k = TAU * channel_frequency_hz / SOUND_SPEED_TISSUE;
        let omega = TAU * channel_frequency_hz;
        let mut norm2 = 0.0;

        for (col, voxel) in active.iter().enumerate() {
            let source_x = source.x.in_unit::<Meter>();
            let source_y = source.y.in_unit::<Meter>();
            let source_z = source.z.in_unit::<Meter>();
            let receiver_x = receiver.x.in_unit::<Meter>();
            let receiver_y = receiver.y.in_unit::<Meter>();
            let receiver_z = receiver.z.in_unit::<Meter>();
            let ds = distance(
                source_x, source_y, source_z, voxel.x_m, voxel.y_m, voxel.z_m,
            );
            let dr = distance(
                receiver_x, receiver_y, receiver_z, voxel.x_m, voxel.y_m, voxel.z_m,
            );
            let spreading = (ds * dr).sqrt().max(1.0e-6);
            let attenuation = attenuation_integrals.as_ref().map_or(1.0, |integrals| {
                let source_path = integrals[source_idx * ncols + col];
                let receiver_path = integrals[receiver_idx * ncols + col];
                (-(source_path + receiver_path) * frequency_mhz).exp()
            });
            let harmonic = if harmonic_order == 1 {
                1.0
            } else {
                second_harmonic_factor(config, frequency_hz, ds + dr)
            };
            // Phase: CT-derived skull travel-time ω·(τ_s+τ_r) when the
            // aberration model is active, else the constant-tissue phase
            // k·(ds+dr). The two coincide for a homogeneous c = SOUND_SPEED_TISSUE
            // medium since τ = (ds+dr)/SOUND_SPEED_TISSUE there.
            let phase = traveltime_integrals.as_ref().map_or_else(
                || k * (ds + dr),
                |integrals| {
                    omega
                        * (integrals[source_idx * ncols + col]
                            + integrals[receiver_idx * ncols + col])
                },
            );
            let value = pixel_area * attenuation * harmonic * phase.cos() / spreading;
            row_values[col] = value;
            norm2 += value * value;
        }

        let norm = norm2.sqrt();
        if norm > 0.0 {
            for value in row_values {
                *value /= norm;
            }
        }
    });
    matrix
}

fn second_harmonic_factor(
    config: &LinearBornInversionConfig,
    frequency_hz: f64,
    path_m: f64,
) -> f64 {
    let source_pressure_pa = config.source_pressure_mpa * MPA_TO_PA;
    let omega = TAU * frequency_hz;
    let shock_distance_m = DENSITY_BRAIN * SOUND_SPEED_TISSUE.powi(3)
        / (config.nonlinear_beta * omega * source_pressure_pa);
    0.25 * (path_m / shock_distance_m).max(0.0)
}

fn build_element_voxel_attenuation_integrals(
    medium: &AcousticSlice,
    geometry: &TranscranialBowlGeometry,
    active: &[ActiveVoxel],
) -> Vec<f64> {
    let ncols = active.len();
    let mut integrals = vec![0.0; geometry.len() * ncols];
    for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(
        &mut integrals,
        ncols,
        |element_idx, row| {
            let element = geometry.elements[element_idx];
            for (col, voxel) in active.iter().enumerate() {
                row[col] = attenuation_line_integral(
                    medium,
                    element.x.in_unit::<Meter>(),
                    element.y.in_unit::<Meter>(),
                    element.z.in_unit::<Meter>(),
                    voxel.x_m,
                    voxel.y_m,
                    voxel.z_m,
                );
            }
        },
    );
    integrals
}

fn attenuation_line_integral(
    medium: &AcousticSlice,
    ax: f64,
    ay: f64,
    az: f64,
    bx: f64,
    by: f64,
    bz: f64,
) -> f64 {
    let length = distance(ax, ay, az, bx, by, bz);
    if length == 0.0 {
        return 0.0;
    }
    let steps = (length / medium.spacing_m).ceil().max(1.0) as usize;
    let ds = length / steps as f64;
    let mut integral = 0.0;
    for step in 0..steps {
        let t = (step as f64 + 0.5) / steps as f64;
        let x = ax + t * (bx - ax);
        let y = ay + t * (by - ay);
        integral += attenuation_at(medium, x, y) * ds;
    }
    integral
}

/// Per-element→active-voxel acoustic travel time `τ = ∫ dl / c(x)` `s` along the
/// straight ray, integrating the CT-derived sound-speed map. Layout matches the
/// attenuation integrals: `integrals[element_idx * ncols + col]`.
fn build_element_voxel_traveltime_integrals(
    medium: &AcousticSlice,
    geometry: &TranscranialBowlGeometry,
    active: &[ActiveVoxel],
) -> Vec<f64> {
    let ncols = active.len();
    let mut integrals = vec![0.0; geometry.len() * ncols];
    for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(
        &mut integrals,
        ncols,
        |element_idx, row| {
            let element = geometry.elements[element_idx];
            for (col, voxel) in active.iter().enumerate() {
                row[col] = slowness_line_integral(
                    medium,
                    element.x.in_unit::<Meter>(),
                    element.y.in_unit::<Meter>(),
                    element.z.in_unit::<Meter>(),
                    voxel.x_m,
                    voxel.y_m,
                    voxel.z_m,
                );
            }
        },
    );
    integrals
}

/// Acoustic travel time `τ = ∫ dl / c(x)` `s` along the straight segment A→B,
/// midpoint-sampling the CT-derived sound-speed map. For a homogeneous map this
/// reduces exactly to `|A−B| / c`.
pub(super) fn slowness_line_integral(
    medium: &AcousticSlice,
    ax: f64,
    ay: f64,
    az: f64,
    bx: f64,
    by: f64,
    bz: f64,
) -> f64 {
    let length = distance(ax, ay, az, bx, by, bz);
    if length == 0.0 {
        return 0.0;
    }
    let steps = (length / medium.spacing_m).ceil().max(1.0) as usize;
    let ds = length / steps as f64;
    let mut integral = 0.0;
    for step in 0..steps {
        let t = (step as f64 + 0.5) / steps as f64;
        let x = ax + t * (bx - ax);
        let y = ay + t * (by - ay);
        integral += ds / sound_speed_at(medium, x, y);
    }
    integral
}

fn attenuation_at(medium: &AcousticSlice, x_m: f64, y_m: f64) -> f64 {
    let [nx, ny] = medium.attenuation_np_per_m_mhz.shape();
    let spacing = Length::from_base(medium.spacing_m);
    let ix = centered_sample_index(
        nx,
        gaia_cartesian::WorldPosition::from_length(Length::from_base(x_m)),
        gaia_cartesian::AxisSpacing::from_length(spacing),
    );
    let iy = centered_sample_index(
        ny,
        gaia_cartesian::WorldPosition::from_length(Length::from_base(y_m)),
        gaia_cartesian::AxisSpacing::from_length(spacing),
    );
    if ix < 0.0 || iy < 0.0 || ix > (nx - 1) as f64 || iy > (ny - 1) as f64 {
        return 0.0;
    }
    let x0 = ix.floor() as usize;
    let y0 = iy.floor() as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let tx = ix - x0 as f64;
    let ty = iy - y0 as f64;
    let a00 = medium.attenuation_np_per_m_mhz[[x0, y0]];
    let a10 = medium.attenuation_np_per_m_mhz[[x1, y0]];
    let a01 = medium.attenuation_np_per_m_mhz[[x0, y1]];
    let a11 = medium.attenuation_np_per_m_mhz[[x1, y1]];
    (1.0 - tx) * (1.0 - ty) * a00 + tx * (1.0 - ty) * a10 + (1.0 - tx) * ty * a01 + tx * ty * a11
}

/// Bilinearly sample the CT-derived sound-speed map [m/s] at physical (x, y).
/// Out-of-domain samples clamp to the nearest edge speed so a ray leg outside the
/// reconstruction grid still carries a finite, physical travel time (never zero,
/// which would make τ singular).
fn sound_speed_at(medium: &AcousticSlice, x_m: f64, y_m: f64) -> f64 {
    let [nx, ny] = medium.sound_speed_m_s.shape();
    let spacing = Length::from_base(medium.spacing_m);
    let ix = centered_sample_index(
        nx,
        gaia_cartesian::WorldPosition::from_length(Length::from_base(x_m)),
        gaia_cartesian::AxisSpacing::from_length(spacing),
    )
    .clamp(0.0, (nx - 1) as f64);
    let iy = centered_sample_index(
        ny,
        gaia_cartesian::WorldPosition::from_length(Length::from_base(y_m)),
        gaia_cartesian::AxisSpacing::from_length(spacing),
    )
    .clamp(0.0, (ny - 1) as f64);
    let x0 = ix.floor() as usize;
    let y0 = iy.floor() as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let tx = ix - x0 as f64;
    let ty = iy - y0 as f64;
    let c00 = medium.sound_speed_m_s[[x0, y0]];
    let c10 = medium.sound_speed_m_s[[x1, y0]];
    let c01 = medium.sound_speed_m_s[[x0, y1]];
    let c11 = medium.sound_speed_m_s[[x1, y1]];
    (1.0 - tx) * (1.0 - ty) * c00 + tx * (1.0 - ty) * c10 + (1.0 - tx) * ty * c01 + tx * ty * c11
}

fn distance(ax: f64, ay: f64, az: f64, bx: f64, by: f64, bz: f64) -> f64 {
    ((ax - bx).powi(2) + (ay - by).powi(2) + (az - bz).powi(2)).sqrt()
}
