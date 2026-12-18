//! Step selection and column packing for the shared central stencil.
//!
//! The optimum step of a second central difference evaluated in `f32` is
//! `h = (48 ε)^{1/4} L ≈ 1.9e-2 L`, where `L` is the length over which the
//! field varies (see `SECOND_ORDER_STEP`; Press et al., *Numerical
//! Recipes*, 3rd ed., §5.7). A fixed step in coordinate units is either
//! swamped by round-off on unit domains (kwavers #1446) or aliased at
//! ultrasound scales (#1447), so [`physical_steps`] takes `L` per spatial
//! axis from the spread of the collocation batch and the time step from the
//! wave speed, `h_t = min h_x / c_max`: a wave with `ω = c k` is then
//! resolved equally well in time and space (`ω h_t ≤ k h_x`).
//!
//! Steps are powers of two of at least one ulp of their column, so the
//! stencil can apply them exactly.

use crate::inverse::pinn::be;
use coeus_autograd::Var;
use coeus_tensor::Tensor;
use kwavers_core::error::{KwaversError, KwaversResult};

use super::SECOND_ORDER_STEP;

/// Per-axis steps for a packed row-major `[batch, D]` collocation batch.
///
/// Spatial axis `a`: `h_a = 1.9e-2 · L_a`, with `L_a` the spread of that
/// column; a column without spread takes the largest spatial spread, then
/// the largest spatial magnitude, then 1 (non-dimensional coordinates).
/// Time: `h_t = min_a h_a / max_wave_speed`. All steps are powers of two of
/// at least one ulp of their column.
///
/// # Errors
///
/// [`KwaversError::InvalidInput`] if `D < 2`, `time_axis >= D`, the batch is
/// empty or ragged, or the wave speed is not finite and positive.
pub fn physical_steps<const D: usize>(
    values: &[f32],
    time_axis: usize,
    max_wave_speed: f64,
) -> KwaversResult<[f32; D]> {
    if D < 2 || time_axis >= D {
        return Err(KwaversError::InvalidInput(format!(
            "stencil needs a time axis below {D} and at least one spatial axis, got time axis {time_axis}"
        )));
    }
    if values.is_empty() || values.len() % D != 0 {
        return Err(KwaversError::InvalidInput(format!(
            "stencil input of {} values is not a non-empty [batch, {D}] matrix",
            values.len()
        )));
    }
    if !(max_wave_speed.is_finite() && max_wave_speed > 0.0) {
        return Err(KwaversError::InvalidInput(format!(
            "wave speed must be finite and positive, got {max_wave_speed}"
        )));
    }
    let spread = |axis: usize| {
        let column = values.iter().skip(axis).step_by(D).copied();
        let (lo, hi) = column.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
        hi - lo
    };
    let spatial = (0..D).filter(|&axis| axis != time_axis);
    let widest = spatial.clone().map(spread).fold(0.0_f32, f32::max);
    let largest = spatial
        .clone()
        .map(|axis| column_max_abs::<D>(values, axis))
        .fold(0.0_f32, f32::max);
    let fallback = [widest, largest, 1.0]
        .into_iter()
        .find(|v| *v > 0.0)
        .unwrap_or(1.0);

    let mut steps = [0.0_f32; D];
    let mut finest = f32::INFINITY;
    for axis in spatial {
        let length = Some(spread(axis)).filter(|v| *v > 0.0).unwrap_or(fallback);
        steps[axis] = representable_step(
            SECOND_ORDER_STEP * length,
            column_max_abs::<D>(values, axis),
        );
        finest = finest.min(steps[axis]);
    }
    steps[time_axis] = representable_step(
        (f64::from(finest) / max_wave_speed) as f32,
        column_max_abs::<D>(values, time_axis),
    );
    Ok(steps)
}

/// Split a `[batch, D]` input into its `D` columns, each `[batch, 1]`.
///
/// # Errors
///
/// Backend errors from slicing; [`KwaversError::InvalidInput`] if the input
/// does not have `D` columns.
pub fn split_columns<B, const D: usize>(input: &Var<f32, B>) -> KwaversResult<[Var<f32, B>; D]>
where
    B: coeus_ops::BackendOps<f32> + Default,
{
    let shape = input.tensor.shape();
    if shape.len() != 2 || shape[1] != D {
        return Err(KwaversError::InvalidInput(format!(
            "expected a [batch, {D}] input, got {shape:?}"
        )));
    }
    let batch = shape[0];
    let columns = (0..D)
        .map(|c| be(coeus_autograd::slice(input, &[(0, batch), (c, c + 1)])))
        .collect::<KwaversResult<Vec<_>>>()?;
    columns
        .try_into()
        .map_err(|_| KwaversError::InternalError(format!("split into other than {D} columns")))
}

/// Pack `D` coordinate columns `[batch, 1]` into one `[batch, D]` tensor of
/// values (no graph).
///
/// # Errors
///
/// [`KwaversError::InvalidInput`] if the columns differ in length or are
/// empty; backend errors otherwise.
pub fn stack_columns<B, const D: usize>(columns: [&Var<f32, B>; D]) -> KwaversResult<Tensor<f32, B>>
where
    B: coeus_ops::BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
{
    let contiguous = columns
        .iter()
        .map(|c| be(c.tensor.to_contiguous()))
        .collect::<KwaversResult<Vec<_>>>()?;
    let batch = contiguous.first().map_or(0, |c| c.as_slice().len());
    if batch == 0 || contiguous.iter().any(|c| c.as_slice().len() != batch) {
        return Err(KwaversError::InvalidInput(format!(
            "expected {D} non-empty coordinate columns of equal length"
        )));
    }
    let mut values = vec![0.0_f32; batch * D];
    for (axis, column) in contiguous.iter().enumerate() {
        for (row, value) in column.as_slice().iter().enumerate() {
            values[row * D + axis] = *value;
        }
    }
    be(Tensor::from_slice_on(
        vec![batch, D],
        &values,
        &B::default(),
    ))
}

pub(super) fn packed_values<B, const D: usize>(
    input: &Tensor<f32, B>,
) -> KwaversResult<(Vec<f32>, usize)>
where
    B: coeus_ops::BackendOps<f32> + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
{
    let shape = input.shape();
    if shape.len() != 2 || shape[1] != D || shape[0] == 0 {
        return Err(KwaversError::InvalidInput(format!(
            "expected a non-empty [batch, {D}] input, got {shape:?}"
        )));
    }
    let batch = shape[0];
    Ok((be(input.to_contiguous())?.as_slice().to_vec(), batch))
}

pub(super) fn packed_var<B>(
    values: &[f32],
    batch: usize,
    columns: usize,
) -> KwaversResult<Var<f32, B>>
where
    B: coeus_ops::BackendOps<f32> + Default,
{
    let tensor = be(Tensor::from_slice_on(
        vec![batch, columns],
        values,
        &B::default(),
    ))?;
    be(Var::new(tensor, false))
}

pub(super) fn column_max_abs<const D: usize>(values: &[f32], axis: usize) -> f32 {
    values
        .iter()
        .skip(axis)
        .step_by(D)
        .fold(0.0_f32, |m, v| m.max(v.abs()))
}

/// Largest power of two `≤ step`, raised to at least the ulp of four times
/// the column magnitude so `x ± h` is exact after snapping.
pub(super) fn representable_step(step: f32, max_abs: f32) -> f32 {
    let pow2 = f32::from_bits(step.to_bits() & 0x7f80_0000);
    pow2.max(ulp(4.0 * max_abs)).max(f32::MIN_POSITIVE)
}

/// Unit in the last place of a non-negative finite `f32`.
pub(super) fn ulp(value: f32) -> f32 {
    let exponent = (value.abs().to_bits() >> 23) & 0xff;
    if exponent > 23 {
        f32::from_bits((exponent - 23) << 23)
    } else {
        f32::from_bits(1 << exponent.saturating_sub(1))
    }
}

#[cfg(test)]
#[path = "steps_tests.rs"]
mod tests;
