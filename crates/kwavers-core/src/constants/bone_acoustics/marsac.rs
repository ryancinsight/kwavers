//! Kwavers’ linear CT mixtures for soft tissue and skull.
//!
//! The public identifiers retain the historical Marsac name. The mixture
//! and attenuation endpoints are implementation parameters.

use aequitas::systems::si::quantities::{Frequency, Velocity};

use crate::constants::acoustic_parameters::DB_TO_NP;
use crate::constants::fundamental::{ACOUSTIC_ABSORPTION_TISSUE, SOUND_SPEED_WATER_SIM};
use crate::constants::numerical::{CM_TO_M, MHZ_TO_HZ};

use super::reference::{AttenuationSlope, SOUND_SPEED_SKULL};

/// Kwavers’ skull-bone attenuation endpoint for the linear CT mixture [Np/(m·MHz)].
///
/// The implementation interpolates between soft tissue and this value:
/// ```text
/// α(φ) = α_soft·(1 − φ) + 70·φ   [Np/(m·MHz)]
/// ```
/// At φ = 1 (fully cortical bone), α = 70 Np/(m·MHz) ≈ 6.1 dB/(cm·MHz).
///
/// Conversion: α[dB/(cm·MHz)] = 70 × `NP_TO_DB` / 100 ≈ 6.08.
///
/// Background on transcranial adaptive focusing: Marsac L et al. (2012),
/// [*Medical Physics* 39(2), 1141–1149](https://doi.org/10.1118/1.3678988).
/// The 70 Np/(m·MHz) endpoint is the current implementation parameter;
/// this reference does not establish that numerical value.
///
/// Provenance of the 70 Np/(m·MHz) endpoint: the slope is a modelling
/// choice. [White et al. (2006), Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC1560344/#T3)
/// reports 70 ± 28 Np/m for longitudinal propagation at 0.840 MHz.
/// The model gives 58.8 Np/m at that frequency. A single attenuation
/// measurement does not establish a frequency slope. The slope is the total
/// amplitude attenuation coefficient: it is the only loss term applied to
/// the propagating wave (e.g. `exp(−α·L·f)` in the inversion kernels) and
/// is not decomposed into absorption and scattering parts.
pub const SKULL_MARSAC_ATTENUATION_SLOPE: AttenuationSlope =
    AttenuationSlope::from_base(70.0 / MHZ_TO_HZ);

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
