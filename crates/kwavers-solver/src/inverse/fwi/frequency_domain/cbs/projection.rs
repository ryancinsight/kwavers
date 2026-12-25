//! BLI projection helpers for CBS source injection and receiver sampling.

use super::green::GreenOperatorKind;
use super::grid::{nonempty_bli_weights, GridSpec};
use super::temporal::{
    pstd_leapfrog_symbol, pstd_modal_frequency_bin_response, pstd_modal_theta_squared,
    pstd_source_kappa_symbol, PstdTemporalBinConfig,
};
use eunomia::Complex64;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::fft::{fft_3d_complex_into, ifft_3d_complex_inplace};
use kwavers_transducer::transducers::ElementPosition;
use leto::Array3;
use std::f64::consts::TAU;

/// Project point-source strengths onto cell-centered source density.
///
/// A unit point source contributes `+weight / dV`: this is the raw BLI
/// stencil of the physical source `S` in `(∇² + k²)p = −S` (Osnabrugge,
/// Leedumrongwatthanakun & Vellekoop 2016, J. Comput. Phys. 322, 113, Eq. 1).
/// The CBS solve inverts `(∇² + k²)u = q`, so integrating this density by the
/// CBS Green operator yields `−e^{-ikr} / (4πr)`; the physical sign `q = −S` is
/// applied in [`source_density_for_operator`].
///
/// # Errors
/// Returns an error when a source point has no BLI support on the grid.
pub fn source_density_from_bli(
    grid: GridSpec,
    sources: &[ElementPosition],
) -> KwaversResult<Vec<Complex64>> {
    bli_source_mask(grid, sources, grid.cell_volume_m3().recip())
}

/// Accumulate `scale · weight` of every source's BLI stencil into a
/// cell-centered (C-order) density.
fn bli_source_mask(
    grid: GridSpec,
    sources: &[ElementPosition],
    scale: f64,
) -> KwaversResult<Vec<Complex64>> {
    let mut mask = vec![Complex64::new(0.0, 0.0); grid.len()];
    for &source in sources {
        for contribution in nonempty_bli_weights(grid, source, "source")? {
            mask[contribution.linear_index] += Complex64::new(contribution.weight * scale, 0.0);
        }
    }
    Ok(mask)
}

/// Project sources according to the selected Green-operator discretization.
///
/// Every operator discretizes sources through the same BLI stencil; the PSTD
/// spectral operator applies its k-space source correction on top.
///
/// The CBS solve inverts `(∇² + k(x)²)u = q` (see `solve_volume_field`),
/// whereas the FWI forward model uses the outgoing monopole
/// `p = e^{-ikr} / (4πr)` of `(∇² + k²)p = -S` (Osnabrugge, Leedumrongwatthanakun
/// & Vellekoop 2016, J. Comput. Phys. 322, 113, Eq. 1), the convention of the
/// single-scatter Born operator. The continuous operators and the PSTD operator
/// without a temporal transfer (whose Green symbol tends to the spectral one as
/// `Δt → 0`) therefore return `q = -S` (times the PSTD source `κ` symbol), so a
/// homogeneous solve reproduces `+e^{-ikr} / (4πr)`. With a temporal transfer
/// the PSTD operator instead returns the PSTD solver's own source transfer,
/// whose sign is carried by the modal bin response and pinned by the generated
/// PSTD dataset it reproduces.
///
/// # Errors
/// Returns an error when source support or operator parameters are invalid.
pub fn source_density_for_operator(
    grid: GridSpec,
    sources: &[ElementPosition],
    reference_wavenumber_rad_per_m: f64,
    operator: GreenOperatorKind,
) -> KwaversResult<Vec<Complex64>> {
    match operator {
        GreenOperatorKind::DenseFreeSpace | GreenOperatorKind::SpectralPeriodic { .. } => {
            bli_source_mask(grid, sources, -grid.cell_volume_m3().recip())
        }
        GreenOperatorKind::SpectralPstdPeriodic {
            time_step_s,
            reference_sound_speed_m_s,
            temporal_transfer,
            ..
        } => source_density_from_pstd_grid_kappa(
            grid,
            sources,
            reference_wavenumber_rad_per_m,
            time_step_s,
            reference_sound_speed_m_s,
            temporal_transfer,
        ),
    }
}

fn source_density_from_pstd_grid_kappa(
    grid: GridSpec,
    sources: &[ElementPosition],
    reference_wavenumber_rad_per_m: f64,
    time_step_s: f64,
    reference_sound_speed_m_s: f64,
    temporal_transfer: Option<PstdTemporalBinConfig>,
) -> KwaversResult<Vec<Complex64>> {
    validate_pstd_source_parameters(
        reference_wavenumber_rad_per_m,
        time_step_s,
        reference_sound_speed_m_s,
        temporal_transfer,
    )?;
    // Without a temporal transfer the operator is the time-discrete spectral
    // CBS operator and takes its q = −S source; with one, the modal bin
    // response already carries the PSTD solver's source sign.
    let sign = if temporal_transfer.is_some() {
        1.0
    } else {
        -1.0
    };
    let (nx, ny, nz) = grid.dimensions;
    let mask = Array3::from_vec(
        [nx, ny, nz],
        bli_source_mask(grid, sources, sign / grid.cell_volume_m3())?,
    )?;

    let mut spectrum = Array3::<Complex64>::from_elem([nx, ny, nz], Complex64::default());
    fft_3d_complex_into(&mask, &mut spectrum);
    for ix in 0..nx {
        let kx = angular_mode(ix, nx, grid.spacing_m);
        for iy in 0..ny {
            let ky = angular_mode(iy, ny, grid.spacing_m);
            for iz in 0..nz {
                let kz = angular_mode(iz, nz, grid.spacing_m);
                let k = kx.mul_add(kx, ky.mul_add(ky, kz * kz)).sqrt();
                let source_kappa =
                    pstd_source_kappa_symbol(k, time_step_s, reference_sound_speed_m_s);
                let mut multiplier = Complex64::new(source_kappa, 0.0);
                if let Some(transfer) = temporal_transfer {
                    let theta_squared =
                        pstd_modal_theta_squared(k, time_step_s, reference_sound_speed_m_s);
                    let modal_response =
                        pstd_modal_frequency_bin_response(theta_squared, transfer)?;
                    let denominator = pstd_leapfrog_symbol(
                        reference_wavenumber_rad_per_m,
                        k,
                        time_step_s,
                        reference_sound_speed_m_s,
                    );
                    multiplier *=
                        modal_response * Complex64::new(denominator * grid.cell_volume_m3(), 0.0);
                }
                spectrum[[ix, iy, iz]] *= multiplier;
            }
        }
    }

    ifft_3d_complex_inplace(&mut spectrum);
    Ok(spectrum.iter().copied().collect())
}

/// Sample a cell-centered field at one receiver point through the BLI stencil.
///
/// # Errors
/// Returns an error when the receiver has no BLI support on the grid.
pub fn sample_field_with_bli(
    grid: GridSpec,
    field: &[Complex64],
    receiver: ElementPosition,
) -> KwaversResult<Complex64> {
    validate_field_len(grid, field)?;
    let weights = nonempty_bli_weights(grid, receiver, "receiver")?;
    Ok(weights
        .iter()
        .map(|contribution| field[contribution.linear_index] * contribution.weight)
        .sum())
}

/// Sample all ring-array receivers from one cell-centered field.
///
/// # Errors
/// Returns an error when the field length is invalid or a receiver is outside
/// the BLI support domain.
pub fn sample_array_with_bli(
    grid: GridSpec,
    field: &[Complex64],
    receivers: &[ElementPosition],
) -> KwaversResult<Vec<Complex64>> {
    receivers
        .iter()
        .map(|&receiver| sample_field_with_bli(grid, field, receiver))
        .collect()
}

/// Sample receivers according to the selected Green-operator discretization.
///
/// Every operator samples receivers through the same BLI stencil.
///
/// # Errors
/// Returns an error when field length or receiver support is invalid.
pub fn sample_array_for_operator(
    grid: GridSpec,
    field: &[Complex64],
    receivers: &[ElementPosition],
    _operator: GreenOperatorKind,
) -> KwaversResult<Vec<Complex64>> {
    sample_array_with_bli(grid, field, receivers)
}

/// Apply the Euclidean adjoint of BLI receiver sampling.
///
/// If `p_i = sum_j w_ij u_j`, this returns `R^H r`, i.e.
/// `sum_i conj(w_ij) r_i`. BLI weights are real, so conjugation is structural.
///
/// # Errors
/// Returns an error when residual cardinality differs from receiver count or a
/// receiver has no BLI support on the grid.
pub fn receiver_adjoint_from_bli(
    grid: GridSpec,
    receivers: &[ElementPosition],
    residual: &[Complex64],
) -> KwaversResult<Vec<Complex64>> {
    if residual.len() != receivers.len() {
        return Err(KwaversError::DimensionMismatch(format!(
            "CBS receiver residual mismatch: residual {}, geometry {}",
            residual.len(),
            receivers.len()
        )));
    }

    let mut adjoint = vec![Complex64::new(0.0, 0.0); grid.len()];
    for (&receiver, &value) in receivers.iter().zip(residual.iter()) {
        let weights = nonempty_bli_weights(grid, receiver, "receiver")?;
        for contribution in weights {
            adjoint[contribution.linear_index] += value * contribution.weight;
        }
    }
    Ok(adjoint)
}

/// Apply the Euclidean receiver adjoint for the selected operator.
///
/// Every operator uses the BLI receiver adjoint, the exact transpose of
/// [`sample_array_with_bli`] because gather and scatter share one stencil.
///
/// # Errors
/// Returns an error when residual cardinality or receiver support is invalid.
pub fn receiver_adjoint_for_operator(
    grid: GridSpec,
    receivers: &[ElementPosition],
    residual: &[Complex64],
    _operator: GreenOperatorKind,
) -> KwaversResult<Vec<Complex64>> {
    receiver_adjoint_from_bli(grid, receivers, residual)
}

fn validate_field_len(grid: GridSpec, field: &[Complex64]) -> KwaversResult<()> {
    if field.len() != grid.len() {
        return Err(KwaversError::DimensionMismatch(format!(
            "CBS field length mismatch: grid {}, field {}",
            grid.len(),
            field.len()
        )));
    }
    Ok(())
}

fn validate_pstd_source_parameters(
    reference_wavenumber_rad_per_m: f64,
    time_step_s: f64,
    reference_sound_speed_m_s: f64,
    temporal_transfer: Option<PstdTemporalBinConfig>,
) -> KwaversResult<()> {
    if !reference_wavenumber_rad_per_m.is_finite() || reference_wavenumber_rad_per_m <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "PSTD source projection reference wavenumber must be positive and finite, got {reference_wavenumber_rad_per_m}"
        )));
    }
    if !time_step_s.is_finite() || time_step_s <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "PSTD source projection time_step_s must be positive and finite, got {time_step_s}"
        )));
    }
    if !reference_sound_speed_m_s.is_finite() || reference_sound_speed_m_s <= 0.0 {
        return Err(KwaversError::InvalidInput(format!(
            "PSTD source projection reference sound speed must be positive and finite, got {reference_sound_speed_m_s}"
        )));
    }
    if let Some(transfer) = temporal_transfer {
        transfer.validate()?;
    }
    Ok(())
}

fn angular_mode(index: usize, count: usize, spacing_m: f64) -> f64 {
    let signed_index = if index <= count / 2 {
        index as f64
    } else {
        index as f64 - count as f64
    };
    TAU * signed_index / (count as f64 * spacing_m)
}
