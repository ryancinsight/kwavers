//! Kwavers’ linear CT mixtures for soft tissue and skull.
//!
//! The public identifiers retain the historical Marsac name. The mixture
//! and attenuation endpoints are implementation parameters.

use aequitas::systems::si::quantities::{Frequency, Velocity};

use crate::constants::acoustic_parameters::DB_TO_NP;
use crate::constants::fundamental::{ACOUSTIC_ABSORPTION_TISSUE, SOUND_SPEED_WATER_SIM};
use crate::constants::numerical::{CM_TO_M, MHZ_TO_HZ};

use super::reference::{AttenuationSlope, SOUND_SPEED_SKULL};

/// Kwavers’ skull-bone attenuation endpoint for the linear CT mixture.
///
/// The implementation interpolates between soft tissue and this value:
/// ```text
/// α(φ) = α_soft·(1 − φ) + α_bone·φ
/// ```
/// At φ = 1 (fully bone), α = 13.3 dB/(cm·MHz) ≈ 153.1 Np/(m·MHz).
///
/// Audit (kwavers #1727): the endpoint is the default skull attenuation of
/// the property set compiled by Kosciessa et al. (2026), "Impact of acoustic
/// property uncertainty on transcranial ultrasound simulation"
/// (bioRxiv 10.64898/2026.10.30.763065), whose compiled literature range is
/// 6.9–24.4 dB/(cm·MHz) (`ACOUSTIC_ABSORPTION_SKULL_DEFAULT`).
///
/// The previous endpoint, 70 Np/(m·MHz) ≈ 6.08 dB/(cm·MHz), sat *below* the
/// compiled minimum and was not established by any source as a frequency
/// slope: [White et al. (2006), Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC1560344/#T3)
/// reports 70 ± 28 Np/m for longitudinal propagation at a single frequency
/// (0.840 MHz), and a single attenuation measurement does not establish a
/// frequency slope. Background on transcranial adaptive focusing:
/// Marsac L et al. (2012),
/// [*Medical Physics* 39(2), 1141–1149](https://doi.org/10.1118/1.3678988)
/// does not establish the endpoint value either.
///
/// The slope is the total amplitude attenuation coefficient: it is the only
/// loss term applied to the propagating wave (e.g. `exp(−α·L·f)` in the
/// inversion kernels) and is not decomposed into absorption and scattering
/// parts (that split is kwavers #1726).
pub const SKULL_MARSAC_ATTENUATION_SLOPE: AttenuationSlope =
    AttenuationSlope::from_base(13.3 * DB_TO_NP / CM_TO_M / MHZ_TO_HZ);

/// Reference frequency used by the linear skull/soft-tissue CT model.
pub const MARSAC_REFERENCE_FREQUENCY: Frequency = Frequency::from_base(MHZ_TO_HZ);

/// Linear soft-tissue amplitude loss slope for this CT mixture.
pub const MARSAC_SOFT_TISSUE_ATTENUATION_SLOPE: AttenuationSlope =
    AttenuationSlope::from_base(ACOUSTIC_ABSORPTION_TISSUE * DB_TO_NP / CM_TO_M / MHZ_TO_HZ);

/// Linear mixture of water and skull reference velocities. The caller supplies
/// the bone fraction in `[0, 1]` from CT calibration.
#[inline]
#[must_use]
pub fn marsac_skull_sound_speed(bone_fraction: f64) -> Velocity {
    Velocity::from_base(SOUND_SPEED_WATER_SIM) * (1.0 - bone_fraction)
        + SOUND_SPEED_SKULL * bone_fraction
}

/// Linear mixture of the two amplitude loss slopes for a bone fraction in
/// `[0, 1]`. Multiply by frequency to obtain reciprocal length.
#[inline]
#[must_use]
pub fn marsac_skull_attenuation_slope(bone_fraction: f64) -> AttenuationSlope {
    MARSAC_SOFT_TISSUE_ATTENUATION_SLOPE * (1.0 - bone_fraction)
        + SKULL_MARSAC_ATTENUATION_SLOPE * bone_fraction
}
