//! Shared central-difference stencil for every PINN PDE residual.
//!
//! `coeus_autograd` has no double backward, so second derivatives of a
//! network are taken as central differences of forward passes. Each
//! forward pass shares the network's weight `Var`s, so the differences stay
//! on the weight graph and a PDE loss built from them back-propagates (see
//! the weight-gradient contract in `second_order`). One `backward()` on
//! a `requires_grad` input, by contrast, gives a *first* derivative as a
//! detached tensor (kwavers #1445, #1448).
//!
//! # Steps
//!
//! [`CentralStencil::physical`] takes its per-axis steps from
//! `physical_steps` (one per spatial axis from the collocation spread, and
//! `h_t = min h_x / c_max` in time).
//!
//! Steps are powers of two and the stencil centre is snapped to a multiple
//! of the local ulp, so `x ± h` is exact in `f32` and the realised step is
//! exactly `h` on every row.

use crate::inverse::pinn::be;
use coeus_autograd::Var;
use coeus_tensor::Tensor;
use kwavers_core::error::{KwaversError, KwaversResult};

use super::steps::{
    column_max_abs, packed_values, packed_var, physical_steps, representable_step, ulp,
};
use super::ForwardOutput;

/// A network forward pass over a packed `[batch, D]` input. Any
/// `Fn(&Var) -> Var` or `Fn(&Var) -> KwaversResult<Var>` closure is one.
pub trait StencilForward<B: coeus_ops::BackendOps<f32> + Default> {
    /// Evaluate the network at `input`.
    ///
    /// # Errors
    ///
    /// Forward and backend errors of the network.
    fn evaluate(&self, input: &Var<f32, B>) -> KwaversResult<Var<f32, B>>;
}

impl<B, F, O> StencilForward<B> for F
where
    B: coeus_ops::BackendOps<f32> + Default,
    F: Fn(&Var<f32, B>) -> O,
    O: ForwardOutput<B>,
{
    fn evaluate(&self, input: &Var<f32, B>) -> KwaversResult<Var<f32, B>> {
        self(input).into_forward_result()
    }
}

/// Central-difference stencil around one packed `[batch, D]` input.
///
/// The centre value is evaluated once and shared by every derivative.
pub struct CentralStencil<B, F, const D: usize>
where
    B: coeus_ops::BackendOps<f32> + Default,
{
    forward_fn: F,
    values: Vec<f32>,
    batch: usize,
    steps: [f32; D],
    center: Var<f32, B>,
}

impl<B, F, const D: usize> CentralStencil<B, F, D>
where
    B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default,
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    F: StencilForward<B>,
{
    /// Stencil with steps from `physical_steps`.
    ///
    /// `time_axis` is the input column holding time, `max_wave_speed` the
    /// largest propagation speed in the batch (m/s, or coordinate units per
    /// time unit).
    ///
    /// # Errors
    ///
    /// [`KwaversError::InvalidInput`] if the input is not `[batch, D]` with
    /// `batch > 0`, `time_axis >= D` or the wave speed is not finite and
    /// positive; forward and backend errors otherwise.
    pub fn physical(
        forward_fn: F,
        input: &Tensor<f32, B>,
        time_axis: usize,
        max_wave_speed: f64,
    ) -> KwaversResult<Self> {
        let (values, batch) = packed_values::<B, D>(input)?;
        let steps = physical_steps::<D>(&values, time_axis, max_wave_speed)?;
        Self::build(forward_fn, values, batch, steps)
    }

    /// Stencil with explicit steps, one per input column, in coordinate
    /// units. Each is rounded down to a power of two and raised to at least
    /// one ulp of its column, so it can be applied exactly.
    ///
    /// # Errors
    ///
    /// [`KwaversError::InvalidInput`] for a malformed input or a step that
    /// is not finite and positive; forward and backend errors otherwise.
    pub fn with_steps(
        forward_fn: F,
        input: &Tensor<f32, B>,
        steps: [f32; D],
    ) -> KwaversResult<Self> {
        let (values, batch) = packed_values::<B, D>(input)?;
        let mut exact = steps;
        for (axis, step) in exact.iter_mut().enumerate() {
            if !(step.is_finite() && *step > 0.0) {
                return Err(KwaversError::InvalidInput(format!(
                    "stencil step for axis {axis} must be finite and positive, got {step}"
                )));
            }
            *step = representable_step(*step, column_max_abs::<D>(&values, axis));
        }
        Self::build(forward_fn, values, batch, exact)
    }

    fn build(
        forward_fn: F,
        mut values: Vec<f32>,
        batch: usize,
        steps: [f32; D],
    ) -> KwaversResult<Self> {
        for (index, value) in values.iter_mut().enumerate() {
            let step = steps[index % D];
            let unit = ulp(2.0 * (value.abs() + step));
            *value = (*value / unit).round() * unit;
        }
        let center = forward_fn.evaluate(&packed_var::<B>(&values, batch, D)?)?;
        Ok(Self {
            forward_fn,
            values,
            batch,
            steps,
            center,
        })
    }

    /// Network output at the (snapped) stencil centre, `[batch, n_out]`.
    pub fn center(&self) -> &Var<f32, B> {
        &self.center
    }

    /// Step applied on each axis.
    pub fn steps(&self) -> [f32; D] {
        self.steps
    }

    /// `∂²u/∂x_a² ≈ (u(x+h) − 2u(x) + u(x−h)) / h²`, `[batch, n_out]`,
    /// truncation `O(h²)`.
    ///
    /// # Errors
    ///
    /// Invalid axis, forward and backend errors.
    pub fn second(&self, axis: usize) -> KwaversResult<Var<f32, B>> {
        let (plus, minus) = self.pair(axis)?;
        let inv_h = 1.0 / self.steps[axis];
        let two_center = be(coeus_autograd::scalar_mul(&self.center, 2.0))?;
        let sum = be(coeus_autograd::add(&plus, &minus))?;
        let diff = be(coeus_autograd::sub(&sum, &two_center))?;
        be(coeus_autograd::scalar_mul(
            &be(coeus_autograd::scalar_mul(&diff, inv_h))?,
            inv_h,
        ))
    }

    /// `(∂u/∂x_a, ∂²u/∂x_a²)` from the same two evaluations; the first
    /// derivative is `(u(x+h) − u(x−h)) / 2h`.
    ///
    /// # Errors
    ///
    /// Invalid axis, forward and backend errors.
    pub fn first_and_second(&self, axis: usize) -> KwaversResult<(Var<f32, B>, Var<f32, B>)> {
        let (plus, minus) = self.pair(axis)?;
        let inv_h = 1.0 / self.steps[axis];
        let first = be(coeus_autograd::scalar_mul(
            &be(coeus_autograd::sub(&plus, &minus))?,
            0.5 * inv_h,
        ))?;
        let two_center = be(coeus_autograd::scalar_mul(&self.center, 2.0))?;
        let sum = be(coeus_autograd::add(&plus, &minus))?;
        let diff = be(coeus_autograd::sub(&sum, &two_center))?;
        let second = be(coeus_autograd::scalar_mul(
            &be(coeus_autograd::scalar_mul(&diff, inv_h))?,
            inv_h,
        ))?;
        Ok((first, second))
    }

    /// Mixed partial `∂²u/∂x_a∂x_b ≈ [u(+,+) − u(+,−) − u(−,+) + u(−,−)] / (4 h_a h_b)`.
    ///
    /// # Errors
    ///
    /// Invalid or equal axes, forward and backend errors.
    pub fn mixed(&self, a: usize, b: usize) -> KwaversResult<Var<f32, B>> {
        if a == b {
            return Err(KwaversError::InvalidInput(format!(
                "mixed partial needs two axes, got {a} twice"
            )));
        }
        let (ha, hb) = (self.step(a)?, self.step(b)?);
        let pp = self.eval(&[(a, ha), (b, hb)])?;
        let pm = self.eval(&[(a, ha), (b, -hb)])?;
        let mp = self.eval(&[(a, -ha), (b, hb)])?;
        let mm = self.eval(&[(a, -ha), (b, -hb)])?;
        let diag = be(coeus_autograd::add(&pp, &mm))?;
        let anti = be(coeus_autograd::add(&pm, &mp))?;
        let diff = be(coeus_autograd::sub(&diag, &anti))?;
        be(coeus_autograd::scalar_mul(
            &be(coeus_autograd::scalar_mul(&diff, 0.25 / ha))?,
            1.0 / hb,
        ))
    }

    fn step(&self, axis: usize) -> KwaversResult<f32> {
        self.steps.get(axis).copied().ok_or_else(|| {
            KwaversError::InvalidInput(format!("stencil axis {axis} out of range for {D} columns"))
        })
    }

    fn pair(&self, axis: usize) -> KwaversResult<(Var<f32, B>, Var<f32, B>)> {
        let h = self.step(axis)?;
        Ok((self.eval(&[(axis, h)])?, self.eval(&[(axis, -h)])?))
    }

    fn eval(&self, shifts: &[(usize, f32)]) -> KwaversResult<Var<f32, B>> {
        let mut shifted = self.values.clone();
        for row in shifted.chunks_exact_mut(D) {
            for &(axis, delta) in shifts {
                row[axis] += delta;
            }
        }
        self.forward_fn
            .evaluate(&packed_var::<B>(&shifted, self.batch, D)?)
    }
}

#[cfg(test)]
#[path = "stencil_tests.rs"]
mod tests;
