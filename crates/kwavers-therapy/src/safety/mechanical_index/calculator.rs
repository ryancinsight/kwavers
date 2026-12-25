//! MechanicalIndexCalculator implementation.

use aequitas::systems::si::quantities::Length;
use kwavers_core::constants::numerical::{CM_TO_M, MPA_TO_PA};
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;

use super::types::{MechanicalIndexResult, MechanicalIndexSafetyStatus, MechanicalIndexTissueType};

/// Mechanical Index calculator for ultrasound safety assessment.
#[derive(Debug, Clone)]
pub struct MechanicalIndexCalculator {
    /// Center frequency in MHz
    center_frequency_mhz: f64,
    /// Attenuation coefficient in dB/cm/MHz
    attenuation_coeff: f64,
    /// Tissue type for safety limit selection
    tissue_type: MechanicalIndexTissueType,
}

impl MechanicalIndexCalculator {
    fn invalid_value(parameter: &str, value: f64, reason: &str) -> KwaversError {
        KwaversError::Validation(kwavers_core::error::ValidationError::InvalidValue {
            parameter: parameter.to_owned(),
            value,
            reason: reason.to_owned(),
        })
    }

    fn validate_calculation_domain(&self, focal_distance_cm: f64) -> KwaversResult<()> {
        if !self.center_frequency_mhz.is_finite() || self.center_frequency_mhz <= 0.0 {
            return Err(Self::invalid_value(
                "center_frequency_mhz",
                self.center_frequency_mhz,
                "Mechanical index denominator sqrt(f_c) requires finite positive MHz frequency",
            ));
        }

        if !self.attenuation_coeff.is_finite() || self.attenuation_coeff < 0.0 {
            return Err(Self::invalid_value(
                "attenuation_coeff",
                self.attenuation_coeff,
                "Attenuation coefficient must be finite and nonnegative in dB/cm/MHz",
            ));
        }

        if !focal_distance_cm.is_finite() || focal_distance_cm < 0.0 {
            return Err(Self::invalid_value(
                "focal_distance_cm",
                focal_distance_cm,
                "Focal distance must be finite and nonnegative in centimeters",
            ));
        }

        Ok(())
    }

    /// Create a new mechanical index calculator
    ///
    /// # Arguments
    ///
    /// * `center_frequency_mhz` - Center frequency in MHz
    /// * `attenuation_coeff` - Attenuation coefficient in dB/cm/MHz (typical: 0.3-0.6)
    /// * `tissue_type` - Type of tissue for safety limit selection
    ///
    /// # Example
    ///
    /// ```
    /// use kwavers_therapy::safety::mechanical_index::{MechanicalIndexCalculator, MechanicalIndexTissueType};
    ///
    /// let mi_calc = MechanicalIndexCalculator::new(5.0, 0.5, MechanicalIndexTissueType::SoftTissue);
    /// ```
    #[must_use]
    pub fn new(
        center_frequency_mhz: f64,
        attenuation_coeff: f64,
        tissue_type: MechanicalIndexTissueType,
    ) -> Self {
        Self {
            center_frequency_mhz,
            attenuation_coeff,
            tissue_type,
        }
    }

    /// Calculate mechanical index from pressure field
    ///
    /// This entry point folds the **entire** field to a single global
    /// rarefactional peak and derates that one peak at
    /// `focal_distance_cm`. It is therefore correct only under a caller
    /// guarantee: **the field's global rarefactional peak lies at
    /// `focal_distance_cm`**. Without that guarantee the result derates
    /// the peak at the wrong depth — for a deep focus it overstates the
    /// in-situ MI by the attenuation between the surface and the focus.
    /// When the peak location is not known a priori, use
    /// [`Self::calculate_max_mi`], which derates each
    /// depth plane's own peak at that plane's own depth.
    ///
    /// # Arguments
    ///
    /// * `pressure_field` - 3D pressure field in Pascals
    /// * `focal_distance_cm` - Distance from transducer in cm
    ///
    /// # Returns
    ///
    /// MI calculation result with safety assessment
    ///
    /// # Example
    ///
    /// ```
    /// use kwavers_therapy::safety::mechanical_index::{MechanicalIndexCalculator, MechanicalIndexTissueType};
    /// use leto::Array3;
    ///
    /// let mi_calc = MechanicalIndexCalculator::new(5.0, 0.5, MechanicalIndexTissueType::SoftTissue);
    /// let pressure = Array3::from_elem((10, 10, 10), -1e5);
    /// let result = mi_calc.calculate(&pressure, 5.0).unwrap();
    /// assert!(result.mi > 0.0);
    /// ```
    /// # Errors
    /// - Returns [`KwaversError::Validation`] if the precondition for a Validation-class constraint is violated.
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn calculate(
        &self,
        pressure_field: &Array3<f64>,
        focal_distance_cm: f64,
    ) -> KwaversResult<MechanicalIndexResult> {
        self.validate_calculation_domain(focal_distance_cm)?;

        if pressure_field.iter().any(|p| !p.is_finite()) {
            return Err(KwaversError::InvalidInput(
                "Mechanical index pressure field must be finite".to_owned(),
            ));
        }

        // Find peak negative (rarefactional) pressure
        let peak_rarefactional_pa = pressure_field
            .iter()
            .filter(|&&p| p < 0.0)
            .map(|&p| p.abs())
            .fold(0.0, f64::max);

        if peak_rarefactional_pa == 0.0 {
            return Err(KwaversError::Validation(
                kwavers_core::error::ValidationError::InvalidValue {
                    parameter: "pressure_field".to_owned(),
                    value: 0.0,
                    reason: "No negative pressure found in field".to_owned(),
                },
            ));
        }

        Ok(self.result_from_peak(peak_rarefactional_pa, focal_distance_cm))
    }

    /// Build the MI result for one rarefactional peak (Pa) derated at
    /// one depth (cm): `MI = P_r · 10^(−α f z / 20) / √f_c`, with the
    /// tissue safety classification applied.
    fn result_from_peak(
        &self,
        peak_rarefactional_pa: f64,
        focal_distance_cm: f64,
    ) -> MechanicalIndexResult {
        // Convert to MPa (1 MPa = MPA_TO_PA Pa)
        let peak_rarefactional_mpa = peak_rarefactional_pa / MPA_TO_PA;

        // Apply attenuation for in-situ pressure
        // P_in_situ = P_measured × 10^(-α × f × z / 20)
        let attenuation_factor = 10.0_f64
            .powf(-(self.attenuation_coeff * self.center_frequency_mhz * focal_distance_cm) / 20.0);
        let peak_rarefactional_in_situ = peak_rarefactional_mpa * attenuation_factor;

        // Calculate MI: MI = P_r / √f_c
        let mi = peak_rarefactional_in_situ / self.center_frequency_mhz.sqrt();

        // Assess safety
        let safety_limit = self.tissue_type.safety_limit();
        let cavitation_threshold = self.tissue_type.cavitation_threshold();

        let safety_status = if mi > safety_limit {
            MechanicalIndexSafetyStatus::Unsafe
        } else if mi >= cavitation_threshold {
            MechanicalIndexSafetyStatus::CavitationRisk
        } else if mi > safety_limit * 0.8 {
            MechanicalIndexSafetyStatus::Caution
        } else {
            MechanicalIndexSafetyStatus::Safe
        };

        MechanicalIndexResult {
            mi,
            peak_rarefactional_pressure_mpa: peak_rarefactional_in_situ,
            center_frequency_mhz: self.center_frequency_mhz,
            safety_status,
            focal_distance_cm,
            safety_limit,
        }
    }

    /// Calculate mechanical index on each actual depth plane.
    ///
    /// Input pressure is the signed rarefactional envelope in Pa (or a
    /// field whose negative extrema represent the desired observation).
    /// It must be un-derated for the selected attenuation law. Depths
    /// correspond one-to-one with planes along the specified field axis;
    /// they can be nonuniform and need not start at the transducer.
    /// The result for a plane without rarefaction is zero.
    ///
    /// # Errors
    /// Rejects invalid axes, depth geometry, nonfinite pressure, or
    /// unrepresentable results.
    pub fn calculate_depth_profile(
        &self,
        pressure_field: &Array3<f64>,
        depth_axis: usize,
        plane_depths: &[Length<f64>],
    ) -> KwaversResult<Vec<MechanicalIndexResult>> {
        self.validate_calculation_domain(0.0)?;
        if depth_axis > 2 {
            return Err(Self::invalid_value(
                "depth_axis",
                depth_axis as f64,
                "Depth axis must be 0, 1, or 2 for a 3D pressure field",
            ));
        }
        let [nx, ny, nz] = pressure_field.shape();
        let num_planes = [nx, ny, nz][depth_axis];
        if pressure_field.is_empty() || plane_depths.len() != num_planes {
            return Err(KwaversError::InvalidInput(
                "Mechanical index requires one physical depth per nonempty field plane".to_owned(),
            ));
        }
        let depths_cm: Vec<_> = plane_depths
            .iter()
            .map(|depth| depth.into_base() / CM_TO_M)
            .collect();
        if depths_cm
            .iter()
            .any(|depth| !depth.is_finite() || *depth < 0.0)
            || depths_cm.windows(2).any(|pair| pair[1] <= pair[0])
        {
            return Err(KwaversError::InvalidInput(
                "Mechanical index plane depths must be finite, nonnegative and strictly increasing"
                    .to_owned(),
            ));
        }
        let mut peaks = vec![0.0_f64; num_planes];
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let p = pressure_field[[i, j, k]];
                    if !p.is_finite() {
                        return Err(KwaversError::InvalidInput(
                            "Mechanical index pressure field must be finite".to_owned(),
                        ));
                    }
                    let plane = [i, j, k][depth_axis];
                    peaks[plane] = peaks[plane].max(-p);
                }
            }
        }
        let results: Vec<_> = peaks
            .into_iter()
            .zip(depths_cm)
            .map(|(peak, depth)| self.result_from_peak(peak, depth))
            .collect();
        if results.iter().any(|result| !result.mi.is_finite()) {
            return Err(KwaversError::InvalidInput(
                "Mechanical index is not representable".to_owned(),
            ));
        }
        Ok(results)
    }

    /// Return the maximum derated MI of the actual depth-resolved profile.
    /// Equal values select the first (shallowest) plane.
    ///
    /// # Errors
    /// Propagates invalid input from the depth-resolved calculation.
    pub fn calculate_max_mi(
        &self,
        pressure_field: &Array3<f64>,
        depth_axis: usize,
        plane_depths: &[Length<f64>],
    ) -> KwaversResult<MechanicalIndexResult> {
        let mut results = self
            .calculate_depth_profile(pressure_field, depth_axis, plane_depths)?
            .into_iter();
        let Some(first) = results.next() else {
            return Err(KwaversError::InvalidInput(
                "Mechanical index depth profile is empty".to_owned(),
            ));
        };
        Ok(results.fold(first, |best, candidate| {
            if candidate.mi > best.mi {
                candidate
            } else {
                best
            }
        }))
    }
}
