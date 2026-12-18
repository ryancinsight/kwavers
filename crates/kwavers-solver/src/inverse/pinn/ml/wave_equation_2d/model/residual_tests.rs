//! PDE-residual tests for `PinnWave2D` (kwavers #1446).

use super::PinnWave2D;
use crate::inverse::pinn::ml::autodiff_utils::test_support::{
    coordinate, max_abs, plane_wave_parameters,
};
use crate::inverse::pinn::ml::wave_equation_2d::config::PinnConfig2D;
use kwavers_core::error::KwaversResult;

type B = coeus_core::MoiraiBackend;

/// A one-neuron network carrying the exact plane wave
/// `u = tanh(kx·x + ky·y − c|k|t)` of `u_tt = c²∇²u`.
pub(crate) fn plane_wave_2d(k: [f32; 2], c: f32) -> KwaversResult<PinnWave2D<B>> {
    let mut model = PinnWave2D::<B>::new(PinnConfig2D {
        hidden_layers: vec![1],
        ..PinnConfig2D::default()
    })?;
    let omega = c * (k[0] * k[0] + k[1] * k[1]).sqrt();
    model.load_parameters(&plane_wave_parameters(&[k[0], k[1], -omega], &[1.0])?);
    Ok(model)
}

fn relative_residual(k: [f32; 2], c: f32, x: &[f32], y: &[f32], t: &[f32]) -> KwaversResult<f32> {
    let model = plane_wave_2d(k, c)?;
    let residual = model.compute_pde_residual(
        &coordinate(x)?,
        &coordinate(y)?,
        &coordinate(t)?,
        f64::from(c),
    )?;
    Ok(max_abs(&residual) / (c * c * (k[0] * k[0] + k[1] * k[1])))
}

/// Unit domain, `c = 1`: the fixed step `3.45e-6` gave round-off of
/// hundreds of `c²k²` on this exact solution.
#[test]
fn test_exact_plane_wave_unit_domain() -> KwaversResult<()> {
    let relative = relative_residual(
        [2.4, -1.8],
        1.0,
        &[0.03, 0.41, 0.77, 0.95, 0.26],
        &[0.12, 0.88, 0.50, 0.07, 0.63],
        &[0.0, 0.35, 0.71, 0.98, 0.16],
    )?;
    assert!(relative < 1e-2, "residual / (c²k²) = {relative}");
    Ok(())
}

/// Anisotropic ultrasound-scale domain (20 mm × 8 mm, 8 µs, c = 1500 m/s).
#[test]
fn test_exact_plane_wave_anisotropic_physical_domain() -> KwaversResult<()> {
    let relative = relative_residual(
        [150.0, -120.0],
        1500.0,
        &[0.001, 0.009, 0.017, 0.020, 0.012],
        &[0.0005, 0.0071, 0.0033, 0.0080, 0.0019],
        &[0.0, 2.5e-6, 5.0e-6, 8.0e-6, 6.5e-6],
    )?;
    assert!(relative < 1e-2, "residual / (c²k²) = {relative}");
    Ok(())
}
