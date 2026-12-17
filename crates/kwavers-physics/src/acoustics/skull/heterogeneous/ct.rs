use crate::acoustics::skull::AcousticSkullProperties;
use aequitas::systems::si::quantities::ReciprocalLength;
use kwavers_core::constants::hu_mapping::CranialHuProfile;
use kwavers_core::error::KwaversResult;
use leto::Array3;

use super::constants::ALPHA_WATER;
use super::model::HeterogeneousSkull;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_core::error::KwaversError;

impl HeterogeneousSkull {
    /// Map standard HU using the shared bounded calibration, with the
    /// supplied cortical properties and the water reference loss.
    /// # Errors
    /// Rejects empty or nonfinite CT volumes and invalid calibration.
    pub fn from_ct(ct_data: &Array3<f64>, props: &AcousticSkullProperties) -> KwaversResult<Self> {
        validate_ct_volume(ct_data)?;
        let mut points = *CranialHuProfile::default().points();
        points[2].properties.reference_loss = ReciprocalLength::from_base(ALPHA_WATER);
        points[3].properties.density = props.density();
        points[3].properties.sound_speed = props.sound_speed();
        points[3].properties.reference_loss = props.attenuation_at_one_megahertz();
        let model = CranialHuProfile::new(points)?;
        let shape = ct_data.shape();
        let mut sound_speed = Array3::zeros(shape);
        let mut density = Array3::zeros(shape);
        let mut attenuation = Array3::zeros(shape);
        for ([i, j, k], &hu) in ct_data.indexed_iter() {
            let p = model.properties_from_hu(hu)?;
            sound_speed[[i, j, k]] = p.sound_speed.into_base();
            density[[i, j, k]] = p.density.into_base();
            attenuation[[i, j, k]] = p.reference_loss.into_base();
        }
        Ok(Self {
            sound_speed,
            density,
            attenuation,
        })
    }

    /// Create heterogeneous skull from CT data using the Hill-averaged BVF
    /// mixing model. Negative HU uses the canonical cranial gas/soft-tissue
    /// reference; the positive-HU Hill mixture keeps its existing cortical
    /// endpoint convention and is not an interchangeable scanner fit.
    ///
    /// ## Algorithm
    /// 1. Compute BVF φ(HU).
    /// 2. Compute Voigt density: ρ_eff = φ·ρ_bone + (1−φ)·ρ_water.
    /// 3. Compute Hill modulus: K_H = (K_V + K_R) / 2.
    /// 4. Effective speed: c_eff = sqrt(K_H / ρ_eff).
    /// 5. Attenuation at 1 MHz: α_eff = φ·α_bone + (1−φ)·α_water.
    /// # Errors
    /// - Returns [`Err`] when the CT volume is empty or contains a non-finite
    ///   Hounsfield-unit value.
    ///
    pub fn from_ct_hill(
        ct_data: &Array3<f64>,
        bone: &AcousticSkullProperties,
    ) -> KwaversResult<Self> {
        validate_ct_volume(ct_data)?;

        let mut points = *CranialHuProfile::default().points();
        points[2].properties.reference_loss = ReciprocalLength::from_base(ALPHA_WATER);
        let low_hu = CranialHuProfile::new(points)?;
        let c_bone = bone.sound_speed().into_base();
        let rho_bone = bone.density().into_base();
        let alpha_bone = bone.attenuation_at_one_megahertz().into_base();
        let k_bone = rho_bone * c_bone * c_bone;
        let k_water = DENSITY_WATER_NOMINAL * SOUND_SPEED_WATER_SIM * SOUND_SPEED_WATER_SIM;

        let sound_speed = ct_data.mapv(|hu| {
            if hu < 0.0 {
                return low_hu.sound_speed(hu);
            }
            let phi = Self::bone_volume_fraction(hu);
            if phi <= 0.0 {
                return SOUND_SPEED_WATER_SIM;
            }
            if phi >= 1.0 {
                return c_bone;
            }
            let rho_eff = phi.mul_add(rho_bone, (1.0 - phi) * DENSITY_WATER_NOMINAL);
            let k_voigt = phi.mul_add(k_bone, (1.0 - phi) * k_water);
            let k_reuss = 1.0 / (phi / k_bone + (1.0 - phi) / k_water);
            let k_hill = 0.5 * (k_voigt + k_reuss);
            (k_hill / rho_eff).sqrt()
        });

        let density = ct_data.mapv(|hu| {
            if hu < 0.0 {
                return low_hu.density(hu);
            }
            let phi = Self::bone_volume_fraction(hu);
            phi.mul_add(rho_bone, (1.0 - phi) * DENSITY_WATER_NOMINAL)
        });

        let attenuation = ct_data.mapv(|hu| {
            if hu < 0.0 {
                return low_hu
                    .properties_from_hu(hu)
                    .map_or(f64::NAN, |p| p.reference_loss.into_base());
            }
            let phi = Self::bone_volume_fraction(hu);
            phi.mul_add(alpha_bone, (1.0 - phi) * ALPHA_WATER)
        });

        Ok(Self {
            sound_speed,
            density,
            attenuation,
        })
    }
}

fn validate_ct_volume(ct_data: &Array3<f64>) -> KwaversResult<()> {
    if ct_data.is_empty() {
        return Err(KwaversError::InvalidInput(
            "CT volume must contain at least one voxel".to_owned(),
        ));
    }
    if let Some((index, hu)) = ct_data
        .iter()
        .copied()
        .enumerate()
        .find(|(_, hu)| !hu.is_finite())
    {
        return Err(KwaversError::InvalidInput(format!(
            "CT Hounsfield units must be finite; voxel {index} contains {hu}"
        )));
    }
    Ok(())
}
