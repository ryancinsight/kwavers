//! Typed reference properties for bone layers.

use aequitas::systems::si::quantities::{Frequency, MassDensity, ReciprocalLength, Velocity};
use std::ops::Div;

use crate::constants::acoustic_parameters::DB_TO_NP;
use crate::constants::numerical::{CM_TO_M, MHZ_TO_HZ};

/// Pressure-amplitude attenuation per unit distance per unit frequency.
/// A power law with exponent other than one requires a reference loss and an exponent.
pub type AttenuationSlope = <ReciprocalLength as Div<Frequency>>::Output;

/// Sound speed in dense cortical bone (m/s)
///
/// Value: 3500 m/s — compressional wave speed in bovine cortical bone.
///
/// Audit (kwavers #1727): JUSTIFIED EXCEPTION — a generic cortical/long-bone
/// value, not a skull default; the Kosciessa et al. (2026) compiled skull
/// range (2257–2822 m/s) does not apply to it, and transcranial paths do not
/// read this constant.
///
/// Reference: Hosokawa & Otani (1997). "Ultrasonic wave propagation in bovine cancellous bone."
/// J. Acoust. Soc. Am. 101(1), 558–562. DOI: 10.1121/1.418118.
pub const BONE_SOUND_SPEED: Velocity = Velocity::from_base(3500.0);

/// Sound speed in human skull bone (m/s)
///
/// Value: 2900 m/s — effective longitudinal wave speed in the human skull,
/// which has a layered diploe structure (inner cortex + cancellous diploe +
/// outer cortex) that produces a lower effective speed than dense cortical bone.
///
/// Used in transcranial ultrasound propagation models where skull bone is the
/// primary acoustic barrier. Distinct from `BONE_SOUND_SPEED` (3500 m/s for
/// dense cortical), which applies to long bones with minimal cancellous content.
///
/// Audit (kwavers #1727): at the top of the [2200, 2900] m/s acceptance band
/// for skull sound speeds on transcranial paths, and 78 m/s above the
/// 2257–2822 m/s range compiled by Kosciessa et al. (2026), whose compiled
/// default is 2800 m/s (`SOUND_SPEED_SKULL_DEFAULT` in `tissue_acoustics`,
/// used by the homogeneous `SKULL` preset). This constant is the
/// Fry & Barger / Marsac effective value used by the CT mixture model.
///
/// Background references for skull acoustics and transcranial focusing:
/// - Fry & Barger (1978). "Acoustical properties of the human skull."
///   J. Acoust. Soc. Am. 63(5), 1576–1590. DOI: 10.1121/1.381852.
/// - Marsac et al. (2012). "MR-guided adaptive focusing of therapeutic
///   ultrasound beams in the human head." Med. Phys. 39(2), 1141–1149.
///   DOI: 10.1118/1.3678988.
pub const SOUND_SPEED_SKULL: Velocity = Velocity::from_base(2900.0);

/// Bone density (kg/m³)
/// Value: 1900 kg/m³
/// Reference: Duck, F. A. (1990). "Physical properties of tissue"
pub const BONE_DENSITY: MassDensity = MassDensity::from_base(1900.0);

/// Skull (cortical bone) density (kg/m³).
///
/// Cortical bone of the human skull is slightly denser than the generic bone
/// value (BONE_DENSITY = 1900 kg/m³) due to its compact lamellar structure.
/// Value: 1920 kg/m³.
/// Reference: Duck (1990) Table 3.3.
pub const DENSITY_SKULL: MassDensity = MassDensity::from_base(1920.0);

/// Skull cortical bone longitudinal sound speed [m/s] — Pinton et al. (2012) model.
///
/// Value: 3100 m/s — measured longitudinal wave speed for dense cortical skull bone
/// at body temperature. Used in the 3-layer skull model (cortical/trabecular/cortical)
/// for transcranial focused ultrasound.
///
/// Distinct from `SOUND_SPEED_SKULL = 2900 m/s` (mean across porosity range).
///
/// Audit (kwavers #1727): JUSTIFIED EXCEPTION — a dense-cortical *layer*
/// property in the 3-layer model, established by the Pinton et al. (2012)
/// reference below; the compiled skull range (2257–2822 m/s) applies to the
/// homogeneous effective speed, not to layer values.
///
/// Reference: Pinton G et al. (2012). "Attenuation, scattering, and absorption of
/// ultrasound in the skull bone." *Med. Phys.* 39(1):299–307. DOI: 10.1118/1.3668316.
pub const SOUND_SPEED_SKULL_CORTICAL: Velocity = Velocity::from_base(3100.0);

/// Skull cortical bone shear wave speed [m/s].
///
/// Value: 1600 m/s — measured shear wave speed in cortical skull bone.
/// Range reported in the literature: 1400–1800 m/s depending on orientation and
/// bone quality.
///
/// Reference: Pinton G et al. (2012). *Med. Phys.* 39(1):299–307.
pub const SHEAR_SPEED_SKULL_CORTICAL: Velocity = Velocity::from_base(1600.0);

/// Skull trabecular bone longitudinal sound speed [m/s].
///
/// Value: 2400 m/s — longitudinal speed in the porous trabecular (diploe) layer of
/// the skull, which is slower than compact cortical bone due to the higher porosity.
///
/// Reference: Pinton G et al. (2012). *Med. Phys.* 39(1):299–307.
pub const SOUND_SPEED_SKULL_TRABECULAR: Velocity = Velocity::from_base(2400.0);

/// Skull trabecular bone density [kg/m³].
///
/// Value: 1600 kg/m³ — lower than cortical skull (1920 kg/m³) due to trabecular
/// porosity. Used in the 3-layer skull transmission model.
///
/// Reference: Pinton G et al. (2012). *Med. Phys.* 39(1):299–307.
pub const DENSITY_SKULL_TRABECULAR: MassDensity = MassDensity::from_base(1600.0);

/// Skull trabecular bone shear wave speed [m/s].
///
/// Value: 1200 m/s — lower than cortical shear speed due to trabecular porosity.
///
/// Reference: Pinton G et al. (2012). *Med. Phys.* 39(1):299–307.
pub const SHEAR_SPEED_SKULL_TRABECULAR: Velocity = Velocity::from_base(1200.0);

/// Skull suture (fibrous joint) longitudinal sound speed [m/s].
///
/// Cranial sutures are connective tissue joints between skull bones; their acoustic
/// speed is intermediate between soft tissue (~1540 m/s) and trabecular bone (~2400 m/s).
///
/// Audit (kwavers #1727): JUSTIFIED EXCEPTION — suture is fibrous connective
/// tissue, not bone, so the skull-bone acceptance band does not apply to it.
///
/// Reference: Pinton G et al. (2012). *Med. Phys.* 39(1):299–307;
/// Marquet F et al. (2009). *Phys. Med. Biol.* 54(9):2895–2916.
pub const SOUND_SPEED_SKULL_SUTURE: Velocity = Velocity::from_base(1800.0);

/// Skull suture (fibrous joint) density [kg/m³].
///
/// Suture tissue is predominantly fibrous connective tissue; density is close to
/// soft tissue (~1040–1100 kg/m³) but elevated by mineralisation at suture margins.
///
/// Reference: Pinton G et al. (2012). *Med. Phys.* 39(1):299–307.
pub const DENSITY_SKULL_SUTURE: MassDensity = MassDensity::from_base(1200.0);

/// Bone nonlinearity parameter (B/A)
/// Value: 8.0
/// Reference: Estimated from tissue properties
pub const BONE_NONLINEARITY: f64 = 8.0;

/// Bone attenuation coefficient [dB/(MHz·cm)]
/// Value: 20.0
///
/// Audit (kwavers #1727): inside the 6.9–24.4 dB/(cm·MHz) skull range
/// compiled by Kosciessa et al. (2026), near its conservative end; a generic
/// bone slope (Wear 2000), also the full-bone endpoint of the Aubry
/// HU-mapping range (8 + 12).
///
/// Reference: Wear, K. A. (2000). "Measurements of phase velocity and group velocity in bone"
pub const BONE_ATTENUATION_SLOPE: AttenuationSlope =
    AttenuationSlope::from_base(20.0 * DB_TO_NP / CM_TO_M / MHZ_TO_HZ);
