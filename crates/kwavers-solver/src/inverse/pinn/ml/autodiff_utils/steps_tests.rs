use super::{physical_steps, split_columns, stack_columns};
use crate::inverse::pinn::be;
use coeus_autograd::Var;
use kwavers_core::error::KwaversResult;

type B = coeus_core::MoiraiBackend;

const C: f32 = 1500.0;

fn column(values: &[f32]) -> KwaversResult<Var<f32, B>> {
    let tensor = be(coeus_tensor::Tensor::from_slice_on(
        vec![values.len(), 1],
        values,
        &B::default(),
    ))?;
    be(Var::new(tensor, false))
}

/// Anisotropic ultrasound-scale batch `[x, y, t]`: x spans 20 mm, y 12 mm.
fn batch() -> KwaversResult<Vec<f32>> {
    let x = column(&[0.001, 0.007, 0.013, 0.021, 0.004])?;
    let y = column(&[0.0005, 0.0125, 0.0062, 0.0091, 0.0033])?;
    let t = column(&[1.0e-6, 3.5e-6, 6.0e-6, 9.0e-6, 2.0e-6])?;
    Ok(stack_columns([&x, &y, &t])?.as_slice().to_vec())
}

#[test]
fn steps_follow_axis_spread_and_wave_speed() -> KwaversResult<()> {
    let values = batch()?;
    let steps = physical_steps::<3>(&values, 2, f64::from(C))?;
    // Spread 0.020 and 0.012 → 1.9e-2·L rounded down to a power of two.
    assert_eq!(steps[0], 2.0_f32.powi(-12));
    assert_eq!(steps[1], 2.0_f32.powi(-13));
    // Time step resolves the finest spatial step at speed c.
    let ideal = steps[1] / C;
    assert!(
        steps[2] <= ideal && steps[2] > 0.5 * ideal,
        "h_t = {}",
        steps[2]
    );
    Ok(())
}

#[test]
fn coincident_points_fall_back_to_unit_scale() -> KwaversResult<()> {
    let steps = physical_steps::<4>(&[0.0; 8], 3, 1.0)?;
    assert_eq!(&steps[..3], &[2.0_f32.powi(-6); 3]);
    Ok(())
}

#[test]
fn rejects_malformed_batches() -> KwaversResult<()> {
    let values = batch()?;
    assert!(physical_steps::<3>(&values, 3, 1.0).is_err());
    assert!(physical_steps::<3>(&values, 2, 0.0).is_err());
    assert!(physical_steps::<3>(&values[..4], 2, 1.0).is_err());
    assert!(physical_steps::<1>(&values, 0, 1.0).is_err());
    let x = column(&[1.0, 2.0])?;
    let y = column(&[1.0])?;
    assert!(stack_columns([&x, &y]).is_err());
    let packed = be(Var::new(stack_columns([&x, &x])?, false))?;
    assert!(split_columns::<B, 3>(&packed).is_err());
    let [a, b] = split_columns::<B, 2>(&packed)?;
    assert_eq!(a.tensor.shape(), b.tensor.shape());
    Ok(())
}
