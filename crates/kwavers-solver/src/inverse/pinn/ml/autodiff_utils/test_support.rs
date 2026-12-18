//! Test fixtures shared by the PINN residual tests.

use crate::inverse::pinn::be;
use coeus_autograd::Var;
use kwavers_core::error::KwaversResult;

type B = coeus_core::MoiraiBackend;

fn parameter(shape: Vec<usize>, values: &[f32]) -> KwaversResult<Var<f32, B>> {
    let tensor = be(coeus_tensor::Tensor::from_slice_on(
        shape,
        values,
        &B::default(),
    ))?;
    be(Var::new(tensor, true))
}

/// Parameters of a one-neuron tanh network,
/// `u = polarisation · tanh(phase · input)`, in `Linear` order
/// `[input weight, input bias, output weight, output bias]`.
///
/// With `phase = (k, −ω)` over `(x, t)` inputs and `ω = c|k|`, the output is
/// a d'Alembert travelling wave `f(k·x − ωt)`, an exact solution of the
/// wave equation `u_tt = c²∇²u` (and, polarised along or across `k`, of the
/// Navier equation with `c = c_p` or `c_s`).
pub(crate) fn plane_wave_parameters(
    phase: &[f32],
    polarisation: &[f32],
) -> KwaversResult<Vec<Var<f32, B>>> {
    Ok(vec![
        parameter(vec![1, phase.len()], phase)?,
        parameter(vec![1], &[0.0])?,
        parameter(vec![polarisation.len(), 1], polarisation)?,
        parameter(vec![polarisation.len()], &vec![0.0; polarisation.len()])?,
    ])
}

/// Column `[n, 1]` leaf of coordinate values.
pub(crate) fn coordinate(values: &[f32]) -> KwaversResult<Var<f32, B>> {
    let tensor = be(coeus_tensor::Tensor::from_slice_on(
        vec![values.len(), 1],
        values,
        &B::default(),
    ))?;
    be(Var::new(tensor, false))
}

/// Largest `|value|` of a residual.
pub(crate) fn max_abs(value: &Var<f32, B>) -> f32 {
    value
        .tensor
        .as_slice()
        .iter()
        .fold(0.0_f32, |m, v| m.max(v.abs()))
}

/// True when every parameter's gradient is zero or absent.
pub(crate) fn gradients_vanish(parameters: &[Var<f32, B>]) -> bool {
    parameters.iter().all(|p| {
        p.grad()
            .map(|g| g.as_slice().iter().all(|&v| v == 0.0))
            .unwrap_or(true)
    })
}

/// Zero every parameter's accumulated gradient.
///
/// # Errors
/// Backend errors from `zero_grad`.
pub(crate) fn zero_gradients(parameters: &[Var<f32, B>]) -> KwaversResult<()> {
    for p in parameters {
        be(p.zero_grad())?;
    }
    Ok(())
}
