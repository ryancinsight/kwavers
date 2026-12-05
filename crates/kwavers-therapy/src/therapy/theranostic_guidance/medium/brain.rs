//! Brain CT preprocessing for theranostic inverse.
//!
//! Converts a 2-D axial CT slice (HU) to the acoustic property maps and
//! anatomical masks required by the transcranial FWI and standing-wave
//! suppression pipelines.
//!
//! # HU-to-property mapping (skull bone)
//!
//! ```text
//! φ  = HU / 1000   (porosity proxy, clamped to [0, 1])
//! c  = 1500(1−φ) + 2900φ   [m/s]
//! α  = α_soft(1−φ) + 70φ   [Np/m/MHz]
//! ```
//!
//! The sound-speed mapping above is this implementation's linear CT
//! mixture; it is not the model of Marsac et al. (2017), which uses
//! different HU bounds, a CT-to-density step, and c_max = 4000 m/s.
//!
//! Soft tissue: `c ≈ 1510 + 55·HU_norm` (empirical, HU in [−20, 120]).
//! Attenuation: 0.5 dB/cm/MHz → `α_soft = 0.5 × 100 × ln10/20 Np/m/MHz`.

use kwavers_core::constants::bone_acoustics::{
    marsac_skull_attenuation_slope, marsac_skull_sound_speed, MARSAC_REFERENCE_FREQUENCY,
    MARSAC_SOFT_TISSUE_ATTENUATION_SLOPE,
};
use kwavers_core::constants::ct_acoustics::HU_BONE_THRESHOLD;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array2;

use super::super::scene::target_index_from_mask_fraction_2d;
use super::{validate_masks, AnatomyKind, PreparedTheranosticSlice};

#[derive(Clone, Copy, Debug)]
pub enum BrainTargetSelection {
    OrganCentroid,
    SliceFraction([f64; 2]),
    ResampledIndex([f64; 2]),
}

/// Prepare a brain CT slice and acoustic fields for theranostic inversion.
///
/// # Errors
///
/// Returns an error when the CT slice, spacing, source index, or target
/// selection cannot produce a valid prepared slice.
pub fn prepare_brain_slice(
    ct_hu: Array2<f64>,
    spacing_m: f64,
    source_slice_index: usize,
    target_selection: BrainTargetSelection,
) -> KwaversResult<PreparedTheranosticSlice> {
    let [nx, ny] = ct_hu.shape();
    let mut label = Array2::<i16>::zeros((nx, ny));
    let mut sound_speed = Array2::<f64>::from_elem((nx, ny), SOUND_SPEED_WATER);
    let mut attenuation = Array2::<f64>::from_elem((nx, ny), soft_attenuation());
    let mut body = Array2::<bool>::from_elem((nx, ny), false);
    let mut organ = Array2::<bool>::from_elem((nx, ny), false);
    let centroid = head_centroid(&ct_hu);
    let radius = 0.34 * nx.min(ny) as f64;
    for ix in 0..nx {
        for iy in 0..ny {
            let hu = ct_hu[[ix, iy]];
            let in_body = hu > -300.0;
            body[[ix, iy]] = in_body;
            if hu >= HU_BONE_THRESHOLD {
                let phi = (hu / 1000.0).clamp(0.0, 1.0);
                sound_speed[[ix, iy]] = marsac_skull_sound_speed(phi).into_base();
                attenuation[[ix, iy]] =
                    (marsac_skull_attenuation_slope(phi) * MARSAC_REFERENCE_FREQUENCY).into_base();
                label[[ix, iy]] = 4;
            } else if in_body {
                sound_speed[[ix, iy]] = brain_speed(hu);
                label[[ix, iy]] = 1;
            }
            let dx = ix as f64 - centroid.0;
            let dy = iy as f64 - centroid.1;
            let central = (dx * dx + dy * dy).sqrt() <= radius;
            organ[[ix, iy]] = central && (-40.0..=140.0).contains(&hu);
        }
    }
    let target = synthetic_deep_target(&organ, spacing_m, target_selection)?;
    validate_masks(&body, &target)?;
    Ok(PreparedTheranosticSlice {
        anatomy: AnatomyKind::Brain,
        ct_hu,
        label,
        sound_speed_m_s: sound_speed,
        attenuation_np_per_m_mhz: attenuation,
        body_mask: body,
        organ_mask: organ,
        target_mask: target,
        spacing_m,
        source_slice_index,
        source_dimensions: [nx, ny],
        source_spacing_m: [spacing_m, spacing_m],
        crop_bounds_index: [0, nx - 1, 0, ny - 1],
    })
}

// ── Private helpers ───────────────────────────────────────────────────────────

/// Weighted centroid of all grid positions produced by `positions`.
///
/// Returns the geometric centre of the grid `(nx, ny)` when no positions are
/// active, avoiding a degenerate output for empty masks.
fn centroid_from_active(
    positions: impl Iterator<Item = (usize, usize)>,
    [nx, ny]: [usize; 2],
) -> (f64, f64) {
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut n = 0.0_f64;
    for (ix, iy) in positions {
        sx += ix as f64;
        sy += iy as f64;
        n += 1.0;
    }
    if n > 0.0 {
        (sx / n, sy / n)
    } else {
        ((nx - 1) as f64 * 0.5, (ny - 1) as f64 * 0.5)
    }
}

fn head_centroid(ct_hu: &Array2<f64>) -> (f64, f64) {
    centroid_from_active(
        ct_hu
            .indexed_iter()
            .filter_map(|([ix, iy], &hu)| (hu > -300.0).then_some((ix, iy))),
        ct_hu.shape(),
    )
}

fn head_centroid_bool(mask: &Array2<bool>) -> (f64, f64) {
    centroid_from_active(
        mask.indexed_iter()
            .filter_map(|([ix, iy], &active)| active.then_some((ix, iy))),
        mask.shape(),
    )
}

/// Synthetic ellipsoidal deep target within the organ region.
///
/// Semi-axes: rx = 6 mm, ry = 8 mm (physical), centred on the organ centroid.
/// Used when a real segmentation is unavailable.
fn synthetic_deep_target(
    organ: &Array2<bool>,
    spacing_m: f64,
    target_selection: BrainTargetSelection,
) -> KwaversResult<Array2<bool>> {
    let [nx, ny] = organ.shape();
    let center = match target_selection {
        BrainTargetSelection::OrganCentroid => head_centroid_bool(organ),
        BrainTargetSelection::SliceFraction(fraction) => {
            let (ix, iy) = target_index_from_mask_fraction_2d(organ, fraction)?;
            (ix as f64, iy as f64)
        }
        BrainTargetSelection::ResampledIndex(index) => {
            validate_target_center(index, nx, ny)?;
            (index[0], index[1])
        }
    };
    let rx = 6.0e-3 / spacing_m;
    let ry = 8.0e-3 / spacing_m;
    Ok(Array2::from_shape_fn((nx, ny), |[ix, iy]| {
        organ[[ix, iy]]
            && ((ix as f64 - center.0) / rx).powi(2) + ((iy as f64 - center.1) / ry).powi(2) <= 1.0
    }))
}

fn validate_target_center(center: [f64; 2], nx: usize, ny: usize) -> KwaversResult<()> {
    if center
        .iter()
        .any(|coordinate| !coordinate.is_finite() || *coordinate < 0.0)
        || center[0] > (nx - 1) as f64
        || center[1] > (ny - 1) as f64
    {
        return Err(KwaversError::InvalidInput(format!(
            "brain target center {:?} lies outside resampled slice dimensions {nx}x{ny}",
            center
        )));
    }
    Ok(())
}

/// Sound speed at the low end of the brain tissue HU range [m/s].
///
/// CSF speed at HU = −20, from the linear HU-to-speed model derived from
/// Mast (2000) and Kremkau et al. (1981).
const BRAIN_SPEED_CSF_M_S: f64 = 1510.0;

/// Sound speed at the high end of the brain tissue HU range [m/s].
///
/// White-matter speed at HU = 120, from the same empirical linear model.
/// Range span: 1565 − 1510 = 55 m/s over 140 HU.
const BRAIN_SPEED_WHITE_MATTER_M_S: f64 = 1565.0;

/// HU range over which `brain_speed` interpolates from CSF to white matter [HU].
///
/// Spans from HU = −20 (CSF) to HU = 120 (white matter): 120 − (−20) = 140 HU.
const BRAIN_HU_RANGE: f64 = 140.0;

/// HU lower bound for the brain tissue speed model [HU].
///
/// At HU = −20 the model returns `BRAIN_SPEED_CSF_M_S`; the offset shifts the
/// interpolation variable to [0, 1] over [−20, 120] HU.
const BRAIN_HU_LOW: f64 = -20.0;

/// Linear HU-to-sound-speed for brain soft tissue.
///
/// Empirical: `BRAIN_SPEED_CSF_M_S` (1510 m/s) at HU = −20 (CSF),
/// `BRAIN_SPEED_WHITE_MATTER_M_S` (1565 m/s) at HU = 120 (white matter).
///
/// References: Mast (2000) Biophysical Journal 79:1580–1589;
/// Kremkau et al. (1981) J. Acoust. Soc. Am. 70(2):597–601.
fn brain_speed(hu: f64) -> f64 {
    let speed_range = BRAIN_SPEED_WHITE_MATTER_M_S - BRAIN_SPEED_CSF_M_S;
    BRAIN_SPEED_CSF_M_S + speed_range * ((hu - BRAIN_HU_LOW) / BRAIN_HU_RANGE).clamp(0.0, 1.0)
}

/// Soft-tissue attenuation in Np/(m·MHz).
/// The scalar CT array stores amplitude loss per megahertz.
fn soft_attenuation() -> f64 {
    (MARSAC_SOFT_TISSUE_ATTENUATION_SLOPE * MARSAC_REFERENCE_FREQUENCY).into_base()
}
