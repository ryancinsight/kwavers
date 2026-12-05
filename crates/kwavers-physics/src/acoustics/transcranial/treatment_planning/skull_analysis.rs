//! Skull property characterization using the same calibration as phase correction.

use super::planner::TreatmentPlanner;
use super::types::TranscranialSkullProperties;
use kwavers_core::constants::hu_mapping::reference_loss_to_decibels_per_centimetre;
use kwavers_core::error::KwaversResult;
use leto::Array3;

impl TreatmentPlanner {
    /// Analyze skull acoustic properties from CT data.
    ///
    /// # Errors
    /// Rejects invalid HU coordinates.
    pub(crate) fn analyze_skull_properties(&self) -> KwaversResult<TranscranialSkullProperties> {
        let [nx, ny, nz] = self.skull_ct.shape();
        let mut speed_map = Array3::zeros([nx, ny, nz]);
        let mut density_map = Array3::zeros([nx, ny, nz]);
        let mut attenuation_map = Array3::zeros([nx, ny, nz]);

        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let index = [i, j, k];
                    let p = self.calibration.properties_from_hu(self.skull_ct[index])?;
                    speed_map[index] = p.sound_speed.into_base();
                    density_map[index] = p.density.into_base();
                    // Existing map wire convention: dB/cm at 1 MHz.
                    attenuation_map[index] = reference_loss_to_decibels_per_centimetre(p.reference_loss);
                }
            }
        }

        Ok(TranscranialSkullProperties {
            sound_speed: speed_map,
            density: density_map,
            attenuation: attenuation_map,
        })
    }
}
