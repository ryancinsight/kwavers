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

/// Choose a central-difference step `eps` for `∂u/∂t` scaled to the data time
/// window `t_span` rather than the absolute clock offset `|t₀|` (#1463).
///
/// Enforces a floor of `4 * f32::EPSILON * max(|t_scale|, 1e-5)` so `t + eps`
/// and `t - eps` remain distinct in IEEE-754 `f32`.
pub(crate) fn temporal_derivative_step(t_scale: f32, t_span: f32) -> f32 {
    let base_scale = if t_span > 0.0 && t_span.is_finite() {
        t_span
    } else {
        1e-5_f32
    };
    let window_step = f32::EPSILON.sqrt() * base_scale;
    let ulp_floor = 4.0_f32 * f32::EPSILON * t_scale.abs().max(1e-5_f32);
    window_step.max(ulp_floor)
}

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> PinnWave3D<B>
where
    B::DeviceBuffer<f32>:
        coeus_core::CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    /// Compute temporal derivative ∂u/∂t at `t` via central finite difference
    /// with step `eps` scaled to the data time window `t_span` (#1463).
    pub(crate) fn compute_temporal_derivative_at_t0(
        &self,
        x: &Var<f32, B>,
        y: &Var<f32, B>,
        z: &Var<f32, B>,
        t: &Var<f32, B>,
        t_span: f32,
    ) -> KwaversResult<Var<f32, B>> {
        let t_scale = t
            .tensor
            .as_slice()
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        let eps = temporal_derivative_step(t_scale, t_span);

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

#[cfg(test)]
mod tests {
    use super::temporal_derivative_step;

    #[test]
    fn temporal_derivative_step_scales_with_window_and_respects_f32_ulp_floor() {
        // At t0 = 0 with no span, falls back to sqrt(eps_f32) * 1e-5 (~3.45e-9 s).
        let eps_zero = temporal_derivative_step(0.0, 0.0);
        assert!(eps_zero > 3e-9 && eps_zero < 4e-9, "eps_zero={eps_zero:e}");

        // At t0 = 1.0 s with a 100 us window, step is clamped to 4 * eps_f32 (~4.77e-7 s)
        // instead of sqrt(eps_f32) * 1.0 (~3.45e-4 s), so t0 ± eps remain distinct in f32
        // and a 100 kHz derivative stays accurate.
        let t0 = 1.0_f32;
        let eps_large_t0 = temporal_derivative_step(t0, 1e-4_f32);
        assert!(
            eps_large_t0 < 1e-6_f32,
            "eps at t0=1.0 should be O(ulp), got {eps_large_t0:e}"
        );
        assert!(t0 + eps_large_t0 > t0 && t0 - eps_large_t0 < t0);

        // Negative t_scale must obey the same |t_scale| ULP floor.
        assert_eq!(
            temporal_derivative_step(-t0, 1e-4_f32),
            eps_large_t0,
            "negative t_scale must use |t_scale| for the f32 ULP floor"
        );

        let omega = std::f32::consts::TAU * 1e5_f32; // 100 kHz
        let du_dt_fd = ((omega * (t0 + eps_large_t0)).sin() - (omega * (t0 - eps_large_t0)).sin())
            / (2.0 * eps_large_t0);
        let du_dt_exact = omega * (omega * t0).cos();
        let ratio = du_dt_fd / du_dt_exact;
        assert!(
            (ratio - 1.0).abs() < 0.05,
            "central-diff ratio at 100 kHz, t0=1.0 s was {ratio} (fd={du_dt_fd}, exact={du_dt_exact})"
        );
    }
}
