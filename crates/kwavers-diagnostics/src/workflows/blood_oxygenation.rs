use aequitas::systems::si::{
    quantities::{Length, MolarConcentration, ReciprocalLength},
    units::{MolePerLiter, Nanometer, PerCentimeter, PerMeter},
};
use anyhow::{Context, Result};
use hyperion::coefficient::{
    hemoglobin_absorption, ExtinctionSpectrum, HemoglobinConcentrations, DEOXYHEMOGLOBIN,
    OXYHEMOGLOBIN,
};
use kwavers_analysis::signal_processing::spectroscopy::{SpectralUnmixer, SpectralUnmixingConfig};
use leto::{Array2, Array3};

/// Blood oxygenation map result
#[derive(Debug, Clone)]
pub struct OxygenationMap {
    /// Oxygen saturation map (0-1 range, fraction not percentage)
    pub so2_map: Array3<f64>,
    /// Oxyhemoglobin concentration map (M)
    pub hbo2_concentration: Array3<f64>,
    /// Deoxyhemoglobin concentration map (M)
    pub hb_concentration: Array3<f64>,
    /// Total hemoglobin concentration map (M)
    pub total_hb_concentration: Array3<f64>,
    /// Residual error map (relative)
    pub residual_map: Array3<f64>,
    /// Wavelengths used (nm)
    pub wavelengths: Vec<f64>,
}

/// Blood oxygenation estimation configuration
#[derive(Debug, Clone)]
pub struct OxygenationConfig {
    /// Wavelengths for spectral imaging (nm)
    pub wavelengths: Vec<f64>,
    /// Spectral unmixing configuration
    pub unmixing_config: SpectralUnmixingConfig,
    /// Minimum total hemoglobin for valid sO₂ (M)
    pub min_total_hb: f64,
}

impl Default for OxygenationConfig {
    fn default() -> Self {
        Self {
            // Optimal wavelength selection for hemoglobin spectroscopy
            wavelengths: vec![
                532.0, // Green (strong Hb absorption)
                700.0, // Red (deoxy-dominant)
                800.0, // NIR window (near crossover)
                850.0, // NIR window (oxy-dominant)
            ],
            unmixing_config: SpectralUnmixingConfig::default(),
            min_total_hb: 1e-5, // 10 μM minimum (background threshold)
        }
    }
}

/// Estimate blood oxygenation from multi-wavelength absorption maps
///
/// # Arguments
///
/// - `absorption_maps`: Absorption coefficient maps at each wavelength (m⁻¹)
/// - `config`: Oxygenation estimation configuration
///
/// # Returns
///
/// Spatial maps of oxygen saturation and hemoglobin concentrations
/// # Errors
/// - Propagates any `KwaversError` returned by called functions.
///
pub fn estimate_oxygenation(
    absorption_maps: &[Array3<f64>],
    config: &OxygenationConfig,
) -> Result<OxygenationMap> {
    // Validate inputs
    if absorption_maps.len() != config.wavelengths.len() {
        anyhow::bail!(
            "Number of absorption maps ({}) does not match wavelength count ({})",
            absorption_maps.len(),
            config.wavelengths.len()
        );
    }

    if config.wavelengths.len() < 2 {
        anyhow::bail!("At least 2 wavelengths required for oxygenation estimation");
    }

    // Get spatial dimensions
    let [nx, ny, nz] = absorption_maps[0].shape();

    // Build extinction matrix for these wavelengths
    let n_wavelengths = config.wavelengths.len();
    let mut extinction_matrix = Array2::zeros((n_wavelengths, 2)); // 2 chromophores: HbO₂, Hb

    for (i, &wavelength) in config.wavelengths.iter().enumerate() {
        // Use the same natural absorption law as the forward model, at 1 M.
        // Diagnostics accepts Hyperion's full range, including 532 nm.
        for (column, species) in [OXYHEMOGLOBIN, DEOXYHEMOGLOBIN].iter().enumerate() {
            extinction_matrix[[i, column]] = absorption_at_one_molar(*species, wavelength)
                .with_context(|| format!("no tabulated absorption at {wavelength} nm"))?
                .in_unit::<PerMeter>();
        }
    }

    // Create spectral unmixer
    let chromophore_names = vec!["HbO₂".to_owned(), "Hb".to_owned()];
    let unmixer = SpectralUnmixer::new(
        extinction_matrix,
        config.wavelengths.clone(),
        chromophore_names,
        config.unmixing_config.clone(),
    )?;

    // Perform volumetric unmixing
    let unmixing_result = unmixer.unmix_volumetric(absorption_maps)?;

    // Extract concentration maps
    let hbo2_concentration = unmixing_result.concentration_maps[0].clone();
    let hb_concentration = unmixing_result.concentration_maps[1].clone();

    // Compute total hemoglobin and oxygen saturation
    let mut so2_map = Array3::zeros((nx, ny, nz));
    let mut total_hb_concentration = Array3::zeros((nx, ny, nz));

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let hbo2 = hbo2_concentration[[i, j, k]];
                let hb = hb_concentration[[i, j, k]];
                let total = hbo2 + hb;

                total_hb_concentration[[i, j, k]] = total;

                // Compute sO₂ only where total Hb is above threshold
                if total >= config.min_total_hb {
                    so2_map[[i, j, k]] = hbo2 / total;
                } else {
                    // Mark as invalid (NaN or 0)
                    so2_map[[i, j, k]] = 0.0;
                }
            }
        }
    }

    Ok(OxygenationMap {
        so2_map,
        hbo2_concentration,
        hb_concentration,
        total_hb_concentration,
        residual_map: unmixing_result.residual_map,
        wavelengths: config.wavelengths.clone(),
    })
}

/// Create arterial blood reference oxygenation (for validation)
///
/// Returns typical arterial blood properties at specified wavelengths
/// # Errors
/// - Returns [`Err`] if an internal constraint is violated.
///
pub fn arterial_blood_reference(wavelengths: &[f64]) -> Result<Vec<f64>> {
    wavelengths
        .iter()
        .map(|&wl| blood_absorption(wl, ARTERIAL_OXYGEN_SATURATION))
        .collect()
}

/// Create venous blood reference oxygenation (for validation)
///
/// Returns typical venous blood properties at specified wavelengths
/// # Errors
/// - Returns [`Err`] if an internal constraint is violated.
///
pub fn venous_blood_reference(wavelengths: &[f64]) -> Result<Vec<f64>> {
    wavelengths
        .iter()
        .map(|&wl| blood_absorption(wl, VENOUS_OXYGEN_SATURATION))
        .collect()
}

/// Whole-blood hemoglobin, about 150 g/L, expressed as tetramer molarity.
const BLOOD_HEMOGLOBIN_MOLAR: f64 = 2.3e-3;
/// Representative arterial oxygen saturation.
const ARTERIAL_OXYGEN_SATURATION: f64 = 0.98;
/// Representative venous oxygen saturation.
const VENOUS_OXYGEN_SATURATION: f64 = 0.75;

/// Blood absorption at one wavelength and saturation, in m⁻¹.
///
/// These physiological reference values stay here rather than moving with the
/// spectra: Hyperion owns optical coefficients, not human haematology defaults.
fn blood_absorption(wavelength_nm: f64, so2: f64) -> Result<f64> {
    let oxy = BLOOD_HEMOGLOBIN_MOLAR * so2;
    let deoxy = BLOOD_HEMOGLOBIN_MOLAR * (1.0 - so2);
    let coefficient = hemoglobin_absorption::<f64>(
        Length::from_unit::<Nanometer>(wavelength_nm),
        HemoglobinConcentrations {
            oxy: MolarConcentration::from_unit::<MolePerLiter>(oxy),
            deoxy: MolarConcentration::from_unit::<MolePerLiter>(deoxy),
        },
    )
    .map_err(|error| anyhow::anyhow!("{error}"))
    .with_context(|| format!("blood absorption at {wavelength_nm} nm"))?;
    Ok(coefficient.in_unit::<PerMeter>())
}

/// Natural absorption coefficient at 1 M, recomposed from the tabulated
/// decadic molar extinction exactly as hyperion-transport 0.3's retired
/// `ExtinctionSpectrum::absorption_at_one_molar` defined it.
fn absorption_at_one_molar(
    spectrum: ExtinctionSpectrum,
    wavelength_nm: f64,
) -> Option<ReciprocalLength<f64>> {
    spectrum
        .molar_extinction::<f64>(Length::from_unit::<Nanometer>(wavelength_nm))
        .ok()
        .map(|decadic| {
            ReciprocalLength::from_unit::<PerCentimeter>(decadic * std::f64::consts::LN_10)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oxygenation_recovers_absolute_tetramer_molarities() {
        // Independent OMLC Beer–Lambert values for 1.4 mM HbO₂ and 0.6 mM Hb.
        let maps = [
            402.840_025_121_419_9,
            368.282_828_045_765_25,
            436.568_291_563_596_7,
        ]
        .map(|mu| Array3::from_elem((1, 1, 1), mu));
        let config = OxygenationConfig {
            wavelengths: vec![760.0, 800.0, 850.0],
            ..OxygenationConfig::default()
        };
        let result = estimate_oxygenation(&maps, &config).expect("synthetic fit");
        let v = [0, 0, 0];
        assert!((result.hbo2_concentration[v] - 0.0014).abs() < 1e-12);
        assert!((result.hb_concentration[v] - 0.0006).abs() < 1e-12);
        assert!((result.total_hb_concentration[v] - 0.002).abs() < 1e-12);
        assert!((result.so2_map[v] - 0.7).abs() < 1e-10);
    }
}
