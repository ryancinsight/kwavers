//! MechanicalIndexCalculator implementation.

use kwavers_core::constants::numerical::MPA_TO_PA;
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
    /// [`Self::calculate_max_mi_depth_resolved`], which derates each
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

    /// Calculate the maximum MI over depth, resolving the field plane
    /// by plane along the beam axis.
    ///
    /// Unlike [`Self::calculate`] and [`Self::calculate_max_mi`] — which
    /// fold the whole field to one global peak and derate that single
    /// peak at caller-supplied distances — this entry point computes
    /// each depth plane's own rarefactional peak `p_r(z)`, derates it at
    /// that plane's own depth (the standard MI derating,
    /// `α = 0.3 dB/cm/MHz` for the conventional calculator
    /// configuration), and returns the largest resulting MI together
    /// with the depth at which it occurs. A deep focus is therefore
    /// assessed at its derated in-situ pressure instead of inheriting
    /// the un-derated surface value.
    ///
    /// # Arguments
    ///
    /// * `pressure_field` - 3D pressure field in Pascals
    /// * `depth_axis` - Field axis (0, 1, or 2) along which depth
    ///   increases away from the transducer
    /// * `plane_spacing_cm` - Physical spacing between adjacent planes
    ///   along `depth_axis`, in cm; plane `n` lies at depth
    ///   `n · plane_spacing_cm`
    ///
    /// # Errors
    /// - Returns [`KwaversError::Validation`] if `depth_axis` exceeds 2,
    ///   if `plane_spacing_cm` is not finite and positive, if the
    ///   calculator's frequency/attenuation domain is invalid, or if the
    ///   field contains no negative pressure at all.
    ///
    pub fn calculate_max_mi_depth_resolved(
        &self,
        pressure_field: &Array3<f64>,
        depth_axis: usize,
        plane_spacing_cm: f64,
    ) -> KwaversResult<MechanicalIndexResult> {
        self.validate_calculation_domain(0.0)?;

        if depth_axis > 2 {
            return Err(Self::invalid_value(
                "depth_axis",
                depth_axis as f64,
                "Depth axis must be 0, 1, or 2 for a 3D pressure field",
            ));
        }

        if !plane_spacing_cm.is_finite() || plane_spacing_cm <= 0.0 {
            return Err(Self::invalid_value(
                "plane_spacing_cm",
                plane_spacing_cm,
                "Plane spacing must be finite and positive in centimeters",
            ));
        }

        let shape = pressure_field.shape();
        let (nx, ny, nz) = (shape[0], shape[1], shape[2]);
        let num_planes = shape[depth_axis];

        // Per-plane rarefactional peaks p_r(z).
        let mut plane_peaks_pa = vec![0.0_f64; num_planes];
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let p = pressure_field[[i, j, k]];
                    if p < 0.0 {
                        let plane = [i, j, k][depth_axis];
                        let magnitude = p.abs();
                        if magnitude > plane_peaks_pa[plane] {
                            plane_peaks_pa[plane] = magnitude;
                        }
                    }
                }
            }
        }

        let mut best: Option<MechanicalIndexResult> = None;
        for (plane, &peak_pa) in plane_peaks_pa.iter().enumerate() {
            if peak_pa == 0.0 {
                // No rarefaction in this plane: its MI is 0 and cannot
                // be the maximum unless every plane is empty (handled
                // by the no-negative-pressure error below).
                continue;
            }
            let depth_cm = plane as f64 * plane_spacing_cm;
            let result = self.result_from_peak(peak_pa, depth_cm);
            if best.as_ref().is_none_or(|current| {
                result.mi.total_cmp(&current.mi) == std::cmp::Ordering::Greater
            }) {
                best = Some(result);
            }
        }

        best.ok_or_else(|| {
            KwaversError::Validation(kwavers_core::error::ValidationError::InvalidValue {
                parameter: "pressure_field".to_owned(),
                value: 0.0,
                reason: "No negative pressure found in field".to_owned(),
            })
        })
    }

    /// Calculate MI at multiple focal depths
    ///
    /// Useful for assessing safety along the entire beam path.
    ///
    /// Note: every entry derates the **same** whole-field global peak
    /// (see the caller guarantee on [`Self::calculate`]); this is a
    /// derating curve for one known peak, not a spatial scan of the
    /// field. For a spatial assessment use
    /// [`Self::calculate_max_mi_depth_resolved`].
    ///
    /// # Arguments
    ///
    /// * `pressure_field` - 3D pressure field in Pascals
    /// * `focal_distances_cm` - Array of distances from transducer in cm
    ///
    /// # Returns
    ///
    /// Vector of MI results at each focal distance
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn calculate_depth_profile(
        &self,
        pressure_field: &Array3<f64>,
        focal_distances_cm: &[f64],
    ) -> KwaversResult<Vec<MechanicalIndexResult>> {
        focal_distances_cm
            .iter()
            .map(|&distance| self.calculate(pressure_field, distance))
            .collect()
    }

    /// Calculate maximum MI along beam axis
    ///
    /// Returns the worst-case MI value for safety assessment.
    ///
    /// Note: this evaluates the derating curve of the whole-field
    /// global peak (see [`Self::calculate_depth_profile`]), whose
    /// maximum is always the un-derated value at depth 0 — it does not
    /// localize the peak in the field and must not be used as the
    /// worst-case MI of a spatially extended field. Use
    /// [`Self::calculate_max_mi_depth_resolved`] for that.
    /// # Errors
    /// - Propagates any `KwaversError` returned by called functions.
    ///
    pub fn calculate_max_mi(
        &self,
        pressure_field: &Array3<f64>,
        max_depth_cm: f64,
        num_points: usize,
    ) -> KwaversResult<MechanicalIndexResult> {
        if num_points < 2 {
            return Err(Self::invalid_value(
                "num_points",
                num_points as f64,
                "At least two depth samples are required to define a closed [0, max_depth] profile",
            ));
        }

        if !max_depth_cm.is_finite() || max_depth_cm < 0.0 {
            return Err(Self::invalid_value(
                "max_depth_cm",
                max_depth_cm,
                "Maximum depth must be finite and nonnegative in centimeters",
            ));
        }

        let depths: Vec<f64> = (0..num_points)
            .map(|i| (i as f64) * max_depth_cm / (num_points as f64 - 1.0))
            .collect();

        let results = self.calculate_depth_profile(pressure_field, &depths)?;

        results
            .into_iter()
            // NaN-safe: treat NaN as equal so the comparison never panics.
            .max_by(|a, b| a.mi.total_cmp(&b.mi))
            .ok_or_else(|| {
                KwaversError::System(kwavers_core::error::SystemError::InvalidOperation {
                    operation: "calculate_max_mi".to_owned(),
                    reason: "No valid MI values computed".to_owned(),
                })
            })
    }
}
