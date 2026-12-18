use super::CentralStencil;
use crate::inverse::pinn::be;
use crate::inverse::pinn::ml::autodiff_utils::{split_columns, stack_columns};
use coeus_autograd::Var;
use kwavers_core::error::KwaversResult;

type B = coeus_core::MoiraiBackend;

/// Plane-wave phase `s = kx·x + ky·y − ω·t` with `ω = c·|k|`, so that
/// `u = tanh(s)` solves `u_tt = c²(u_xx + u_yy)` exactly (d'Alembert).
const KX: f32 = 150.0;
const KY: f32 = -90.0;
const C: f32 = 1500.0;

fn omega() -> f32 {
    C * (KX * KX + KY * KY).sqrt()
}

fn column(values: &[f32]) -> KwaversResult<Var<f32, B>> {
    let tensor = be(coeus_tensor::Tensor::from_slice_on(
        vec![values.len(), 1],
        values,
        &B::default(),
    ))?;
    be(Var::new(tensor, false))
}

/// `u = tanh(kx x + ky y − ω t)` over a packed `[x, y, t]` input.
fn plane_wave(input: &Var<f32, B>) -> KwaversResult<Var<f32, B>> {
    let [x, y, t] = split_columns::<B, 3>(input)?;
    let phase = be(coeus_autograd::add(
        &be(coeus_autograd::scalar_mul(&x, KX))?,
        &be(coeus_autograd::sub(
            &be(coeus_autograd::scalar_mul(&y, KY))?,
            &be(coeus_autograd::scalar_mul(&t, omega()))?,
        ))?,
    ))?;
    be(coeus_autograd::tanh(&phase))
}

/// Anisotropic, non-unit collocation batch at ultrasound scale: x spans
/// 20 mm, y spans 12 mm, t spans 8 µs.
fn batch() -> KwaversResult<coeus_tensor::Tensor<f32, B>> {
    let x = column(&[0.001, 0.007, 0.013, 0.021, 0.004])?;
    let y = column(&[0.0005, 0.0125, 0.0062, 0.0091, 0.0033])?;
    let t = column(&[1.0e-6, 3.5e-6, 6.0e-6, 9.0e-6, 2.0e-6])?;
    stack_columns([&x, &y, &t])
}

fn tanh_derivatives(s: f32) -> (f32, f32) {
    let u = s.tanh();
    let sech2 = 1.0 - u * u;
    (sech2, -2.0 * u * sech2)
}

/// Every derivative of the exact plane wave matches its analytic value on
/// anisotropic physical spacing; the former fixed steps (1e-3, or 3.45e-6
/// in f32) aliased or drowned in round-off here (kwavers #1446, #1447).
#[test]
fn derivatives_match_exact_plane_wave() -> KwaversResult<()> {
    let input = batch()?;
    let stencil = CentralStencil::<B, _, 3>::physical(plane_wave, &input, 2, f64::from(C))?;
    let rates = [KX, KY, -omega()];
    let center: Vec<f32> = stencil.center().tensor.as_slice().to_vec();
    for (axis, rate) in rates.iter().enumerate() {
        let (first, second) = stencil.first_and_second(axis)?;
        let alone = stencil.second(axis)?;
        for (row, &u) in center.iter().enumerate() {
            let (d1, d2) = tanh_derivatives(u.atanh());
            let scale = rate * rate;
            let got2 = second.tensor.as_slice()[row];
            assert!(
                (got2 - rate * rate * d2).abs() <= 2e-2 * scale,
                "axis {axis} row {row}: {got2} vs {}",
                rate * rate * d2
            );
            assert_eq!(got2, alone.tensor.as_slice()[row]);
            let got1 = first.tensor.as_slice()[row];
            assert!(
                (got1 - rate * d1).abs() <= 1e-2 * rate.abs(),
                "axis {axis} row {row}: {got1}"
            );
        }
    }
    let mixed = stencil.mixed(0, 1)?;
    for (row, &u) in center.iter().enumerate() {
        let expected = KX * KY * tanh_derivatives(u.atanh()).1;
        let got = mixed.tensor.as_slice()[row];
        assert!(
            (got - expected).abs() <= 2e-2 * KX.abs() * KY.abs(),
            "mixed row {row}: {got} vs {expected}"
        );
    }
    Ok(())
}

#[test]
fn rejects_malformed_inputs() -> KwaversResult<()> {
    let input = batch()?;
    assert!(CentralStencil::<B, _, 2>::physical(plane_wave, &input, 1, 1.0).is_err());
    assert!(
        CentralStencil::<B, _, 3>::with_steps(plane_wave, &input, [1e-3, f32::NAN, 1e-6]).is_err()
    );
    let stencil = CentralStencil::<B, _, 3>::physical(plane_wave, &input, 2, 1.0)?;
    assert!(stencil.second(3).is_err());
    assert!(stencil.mixed(1, 1).is_err());
    Ok(())
}
