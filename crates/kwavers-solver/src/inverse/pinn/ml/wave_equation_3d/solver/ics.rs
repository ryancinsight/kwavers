use super::core::PinnWave3D;
use crate::inverse::pinn::be;
use coeus_autograd::Var;
use kwavers_core::error::{KwaversError, KwaversResult};

/// Initial-condition coordinate/value tensors `(x, y, z, t, u)`, each `[N, 1]`.
#[allow(clippy::type_complexity)] // 5 independent IC tensors, no cohesive grouping
type InitialConditionTensors<B> = (
    Var<f32, B>,
    Var<f32, B>,
    Var<f32, B>,
    Var<f32, B>,
    Var<f32, B>,
);

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> PinnWave3D<B>
where
    B::DeviceBuffer<f32>:
        coeus_core::CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    /// Compute temporal derivative ∂u/∂t at `t` via central finite difference
    /// with scale-aware step `eps` derived from the coordinate magnitude (#1463).
    pub(crate) fn compute_temporal_derivative_at_t0(
        &self,
        x: &Var<f32, B>,
        y: &Var<f32, B>,
        z: &Var<f32, B>,
        t: &Var<f32, B>,
    ) -> KwaversResult<Var<f32, B>> {
        let t_scale = t
            .tensor
            .as_slice()
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        // Floor at 1e-5 s (not 1e-3 s) so at t₀ = 0 the central-difference step
        // is ~3.45e-9 s (< 0.02 periods at 5 MHz) instead of 3.45e-7 s (~0.35
        // periods at 1 MHz), while still scaling with |t₀| to preserve f32 ULPs.
        let eps = f32::EPSILON.sqrt() * t_scale.max(1e-5_f32);

        let t_plus = be(coeus_autograd::scalar_add(t, eps))?;
        let t_minus = be(coeus_autograd::scalar_add(t, -eps))?;
        let u_plus = self.pinn.forward(x, y, z, &t_plus)?;
        let u_minus = self.pinn.forward(x, y, z, &t_minus)?;

        be(coeus_autograd::scalar_mul(
            &be(coeus_autograd::sub(&u_plus, &u_minus))?,
            0.5 / eps,
        ))
    }

    /// Extract velocity initial condition tensor from training data
    /// # Errors
    /// - Returns [`crate::KwaversError::InvalidInput`] if the precondition for invalid or out-of-range input parameters is violated.
    pub(crate) fn extract_velocity_initial_condition_tensor(
        _x_data: &[f32],
        _y_data: &[f32],
        _z_data: &[f32],
        t_data: &[f32],
        v_data: &[f32],
    ) -> KwaversResult<Var<f32, B>> {
        if (v_data.len()) != (t_data.len()) {
            return Err(KwaversError::InvalidInput(
                "v_data and t_data must have equal length".into(),
            ));
        }

        let min_t = t_data.iter().copied().fold(f32::INFINITY, |a, b| a.min(b));
        if !min_t.is_finite() {
            return Err(KwaversError::InvalidInput(
                "Training time coordinates must be finite".into(),
            ));
        }

        let eps = 1e-6_f32;
        let mut v_ic = Vec::new();

        for i in 0..(t_data.len()) {
            if (t_data[i] - min_t).abs() <= eps {
                v_ic.push(v_data[i]);
            }
        }

        if v_ic.is_empty() {
            return Err(KwaversError::InvalidInput(
                "No initial-condition velocity samples found in training data".into(),
            ));
        }

        let n_ic = v_ic.len();
        let backend = B::default();
        be(Var::new(
            be(coeus_tensor::Tensor::from_slice_on(
                vec![n_ic, 1],
                &v_ic,
                &backend,
            ))?,
            false,
        ))
    }

    /// Extract initial condition tensors.
    /// # Errors
    /// - Returns [`crate::KwaversError::InvalidInput`] if the precondition for invalid or out-of-range input parameters is violated.
    pub(crate) fn extract_initial_condition_tensors(
        x_data: &[f32],
        y_data: &[f32],
        z_data: &[f32],
        t_data: &[f32],
        u_data: &[f32],
    ) -> KwaversResult<InitialConditionTensors<B>> {
        let min_t = t_data.iter().copied().fold(f32::INFINITY, |a, b| a.min(b));
        if !min_t.is_finite() {
            return Err(KwaversError::InvalidInput(
                "Training time coordinates must be finite".into(),
            ));
        }

        let eps = 1e-6_f32;
        let mut x_ic = Vec::new();
        let mut y_ic = Vec::new();
        let mut z_ic = Vec::new();
        let mut u_ic = Vec::new();

        for i in 0..(t_data.len()) {
            if (t_data[i] - min_t).abs() <= eps {
                x_ic.push(x_data[i]);
                y_ic.push(y_data[i]);
                z_ic.push(z_data[i]);
                u_ic.push(u_data[i]);
            }
        }

        if x_ic.is_empty() {
            return Err(KwaversError::InvalidInput(
                "No initial-condition samples found in training data".into(),
            ));
        }

        let n_ic = x_ic.len();
        let t_ic = vec![min_t; n_ic];

        let backend = B::default();
        let mk = |v: &[f32]| -> KwaversResult<Var<f32, B>> {
            be(Var::new(
                be(coeus_tensor::Tensor::from_slice_on(
                    vec![n_ic, 1],
                    v,
                    &backend,
                ))?,
                false,
            ))
        };

        Ok((mk(&x_ic)?, mk(&y_ic)?, mk(&z_ic)?, mk(&t_ic)?, mk(&u_ic)?))
    }
}
