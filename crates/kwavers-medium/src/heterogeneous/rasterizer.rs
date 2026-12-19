//! Height-map rasterizer: from a surface height map to medium fields.
//!
//! Devices in the phase-plate / acoustic-lens class are specified by a
//! surface height map `h(x, y)` over a base layer. This module turns that
//! specification into per-cell medium fields by staircasing: each column is
//! quantized to a whole number of cells (round to nearest), and the
//! realized-vs-nominal surface error is reported (max and RMS, in length
//! and in phase at the stated frequency). Staircasing with an honest error
//! report is sufficient; sub-cell weighting is a welcome extension, not a
//! requirement (ryancinsight/kwavers#1701).
//!
//! # Coordinate convention
//!
//! Cells are cubes of side `dx`. Column `(i, j)` holds the nominal surface
//! at absolute height `base + h[i][j]`; cells `k < n` with
//! `n = round((base + h[i][j]) / dx)` are filled with the layer material,
//! the rest with the background material. The realized surface is `n*dx`.
//!
//! # Error convention
//!
//! Length error per column is realized minus nominal height. Phase error is
//! the extra layer traversal replacing background traversal over that
//! thickness: `dphi = 2*pi*f*dz*(1/c_layer - 1/c_bg)`. Max is the largest
//! absolute column error; RMS is over all columns.

use eunomia::FloatElement;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array2, Array3};

use crate::material_fields::MaterialFields;

/// Acoustic layer material, SI units.
///
/// Absorption follows the [`MaterialFields`] convention: `alpha0` is the
/// power-law prefactor in Np·m⁻¹ at the 1 MHz reference, `alpha_power` the
/// dimensionless exponent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterLayer {
    /// Sound speed `c` \[m·s⁻¹].
    pub sound_speed: f64,
    /// Density `rho` \[kg·m⁻³].
    pub density: f64,
    /// Absorption prefactor `alpha0` (Np·m⁻¹ at 1 MHz).
    pub alpha0: f64,
    /// Absorption exponent `y` (dimensionless).
    pub alpha_power: f64,
    /// Nonlinearity parameter `B/A` (dimensionless).
    pub nonlinearity: f64,
}

/// Rasterizer inputs: the plate layer, what surrounds it, and the frequency
/// the phase error is stated at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterMaterial {
    /// Plate (layer) material.
    pub layer: RasterLayer,
    /// Background material filling cells outside the plate.
    pub background: RasterLayer,
    /// Frequency the phase error is stated at \[Hz].
    pub frequency_hz: f64,
}

/// Realized-vs-nominal surface error over all columns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterErrorReport {
    /// Largest absolute length error \[m].
    pub max_length: f64,
    /// RMS length error \[m].
    pub rms_length: f64,
    /// Largest absolute phase error \[rad].
    pub max_phase: f64,
    /// RMS phase error \[rad].
    pub rms_phase: f64,
}

/// Rasterizer output: filled fields, the plate mask, and the error report.
#[derive(Debug, Clone)]
pub struct RasterizedPlate {
    /// Per-cell `c0`/`rho0`/absorption/`B/A` fields for the solver.
    pub fields: MaterialFields,
    /// `true` where the cell holds layer material.
    pub mask: Array3<bool>,
    /// Realized-vs-nominal surface error.
    pub error: RasterErrorReport,
}

/// Validate one layer's material parameters are physical.
///
/// # Errors
///
/// Returns [`KwaversError::InvalidInput`] for a non-positive or
/// non-finite sound speed or density, or a negative or non-finite
/// `alpha0`, `alpha_power`, or `nonlinearity`.
fn check_layer(name: &str, layer: &RasterLayer) -> KwaversResult<()> {
    for (label, v) in [
        ("sound speed", layer.sound_speed),
        ("density", layer.density),
    ] {
        if !v.is_finite() || v <= 0.0 {
            return Err(KwaversError::InvalidInput(format!(
                "rasterize_height_map: {name} {label} must be positive and finite, got {v}"
            )));
        }
    }
    for (label, v) in [
        ("alpha0", layer.alpha0),
        ("alpha_power", layer.alpha_power),
        ("nonlinearity", layer.nonlinearity),
    ] {
        if !v.is_finite() || v < 0.0 {
            return Err(KwaversError::InvalidInput(format!(
                "rasterize_height_map: {name} {label} must be finite and non-negative, got {v}"
            )));
        }
    }
    Ok(())
}

/// Rasterize a height map into medium fields by staircasing.
///
/// `h[i][j]` is the nominal plate height above `base` at column `(i, j)`
/// \[m]; `dx` is the isotropic cell size \[m]; `nz` is the vertical cell
/// count. Each column is filled to `min(round((base + h[i][j]) / dx), nz)`
/// cells; nominal heights above `nz * dx` clamp to `nz` cells and the
/// resulting deficit is recorded in [`RasterErrorReport`].
///
/// # Errors
///
/// Returns [`KwaversError::InvalidInput`] for a non-positive or
/// non-finite `dx`, zero `nz`, an empty height map (`nx == 0 || ny == 0`),
/// a negative or non-finite `base`, height, or `base + h[i][j]` sum, a
/// non-positive or non-finite layer/background sound speed or density, a
/// negative or non-finite layer/background `alpha0`, `alpha_power`, or
/// `nonlinearity`, or a non-positive or non-finite `frequency_hz`.
pub fn rasterize_height_map(
    h: &Array2<f64>,
    dx: f64,
    nz: usize,
    base: f64,
    material: &RasterMaterial,
) -> KwaversResult<RasterizedPlate> {
    if !dx.is_finite() || dx <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "rasterize_height_map: dx must be positive and finite, got {dx}"
        )));
    }
    if nz == 0 {
        return Err(KwaversError::InvalidInput(
            "rasterize_height_map: nz must be nonzero".to_string(),
        ));
    }
    if !base.is_finite() || base < 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "rasterize_height_map: base must be finite and non-negative, got {base}"
        )));
    }
    if !material.frequency_hz.is_finite() || material.frequency_hz <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "rasterize_height_map: frequency_hz must be positive and finite, got {}",
            material.frequency_hz
        )));
    }
    check_layer("layer", &material.layer)?;
    check_layer("background", &material.background)?;

    let shape2 = h.shape();
    let (nx, ny) = (shape2[0], shape2[1]);
    if nx == 0 || ny == 0 {
        return Err(KwaversError::InvalidInput(format!(
            "rasterize_height_map: height map must contain at least one column, got {nx}x{ny}"
        )));
    }
    let mut fields = MaterialFields::new((nx, ny, nz));
    let mut mask = Array3::from_elem((nx, ny, nz), false);

    // Phase per metre of surface displacement: the extra layer traversal
    // replacing background traversal over the error thickness.
    let contrast = 1.0 / material.layer.sound_speed - 1.0 / material.background.sound_speed;
    let phase_per_metre = 2.0 * std::f64::consts::PI * material.frequency_hz * contrast;

    let mut max_length = 0.0f64;
    let mut sum_sq_length = 0.0f64;
    let mut max_phase = 0.0f64;
    let mut sum_sq_phase = 0.0f64;
    let mut columns = 0usize;

    for j in 0..ny {
        for i in 0..nx {
            let hij = h[[i, j]];
            if !hij.is_finite() || hij < 0.0 {
                return Err(KwaversError::InvalidInput(format!(
                    "rasterize_height_map: height at ({i}, {j}) must be finite and non-negative, got {hij}"
                )));
            }
            let nominal = base + hij;
            if !nominal.is_finite() {
                return Err(KwaversError::InvalidInput(format!(
                    "rasterize_height_map: base + height at ({i}, {j}) overflowed to {nominal}"
                )));
            }
            let surface = (nominal / dx).round().min(f64::from_count(nz));
            let realized = surface * dx;
            for k in 0..nz {
                let cell = if f64::from_count(k) < surface {
                    mask[[i, j, k]] = true;
                    &material.layer
                } else {
                    &material.background
                };
                fields.c0[[i, j, k]] = cell.sound_speed;
                fields.rho0[[i, j, k]] = cell.density;
                fields.alpha0[[i, j, k]] = cell.alpha0;
                fields.alpha_power[[i, j, k]] = cell.alpha_power;
                fields.nonlinearity[[i, j, k]] = cell.nonlinearity;
            }
            let length_err = realized - nominal;
            let phase_err = phase_per_metre * length_err;
            max_length = max_length.max(length_err.abs());
            sum_sq_length += length_err * length_err;
            max_phase = max_phase.max(phase_err.abs());
            sum_sq_phase += phase_err * phase_err;
            columns += 1;
        }
    }

    let count = f64::from_count(columns);
    Ok(RasterizedPlate {
        fields,
        mask,
        error: RasterErrorReport {
            max_length,
            rms_length: (sum_sq_length / count).sqrt(),
            max_phase,
            rms_phase: (sum_sq_phase / count).sqrt(),
        },
    })
}

#[cfg(test)]
mod tests;
