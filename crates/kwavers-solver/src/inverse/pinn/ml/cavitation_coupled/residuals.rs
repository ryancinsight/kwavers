//! Cavitation and bubble-scattering PDE residuals for PINN training.

use super::domain::CavitationCoupledDomain;
use super::mie_scattering::mie_backscatter_form_function;
use crate::inverse::pinn::be;
use crate::inverse::pinn::ml::physics::PinnDomainPhysicsParameters;
use coeus_autograd::Var;
use kwavers_core::error::KwaversResult;

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> CavitationCoupledDomain<B>
where
    B::DeviceBuffer<f32>:
        coeus_core::CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    /// Compute the bubble-wall acceleration residual at the equilibrium radius.
    ///
    /// ## Theorem (Rayleigh–Plesset limit of Keller–Miksis)
    /// For a spherical bubble driven by the acoustic pressure perturbation
    /// `P_ac(t)` in a liquid at ambient pressure `P_0`, the incompressible
    /// (Ṙ/c → 0) limit of the Keller–Miksis equation (Keller & Miksis 1980) is
    ///
    /// ```text
    /// ρ_l (R R̈ + 3/2 Ṙ²) = P_gas + P_v − 2σ/R − 4μṘ/R − (P_0 + P_ac)
    /// P_gas = P_g0 (R_0/R)^{3γ},   P_g0 = P_0 − P_v + 2σ/R_0
    /// ```
    ///
    /// `P_g0` is the Young–Laplace equilibrium gas pressure, the same reference
    /// the canonical `KellerMiksisModel` uses, so the bubble is at rest when
    /// `P_ac = 0`.
    ///
    /// For PINN training the bubble is evaluated at `R = R_0`, `Ṙ = 0`
    /// (coupling-residual steady-state assumption). The gas, vapour, surface
    /// tension and ambient terms then cancel exactly and the residual is
    ///
    /// ```text
    /// r = coupling_strength · R̈ = −coupling_strength · P_ac / (ρ_l R_0)
    /// ```
    ///
    /// The `acoustic_pressure` input is the acoustic perturbation (Pa), the
    /// same quantity `detect_nucleation_sites` compares with the Blake
    /// amplitude. The `ambient_pressure` domain parameter overrides the bubble
    /// parameters' `P_0`.
    ///
    /// This residual previously added `P_ac − P_0` and then `P_0` back, so the
    /// ambient pressure cancelled out of the liquid side, and it took the gas
    /// pressure as `initial_gas_pressure` without the Laplace term. A bubble at
    /// rest in a silent field then had a nonzero acceleration.
    ///
    /// ## References
    /// - Keller, J. B. & Miksis, M. (1980). *J. Acoust. Soc. Am.* 68, 628–633.
    /// - Brennen, C. E. (1995). *Cavitation and Bubble Dynamics*. Oxford, §2.4.
    pub(super) fn cavitation_residual(
        &self,
        acoustic_pressure: &Var<f32, B>,
        _bubble_positions: &Var<f32, B>,
        physics_params: &PinnDomainPhysicsParameters,
    ) -> KwaversResult<Var<f32, B>> {
        let bubble = &self.config.bubble_params;
        let ambient_pressure = physics_params
            .domain_params
            .get("ambient_pressure")
            .copied()
            .unwrap_or(bubble.p0);

        let r0 = bubble.r0;
        let radius = r0; // evaluated at the equilibrium radius
        let rho_l = bubble.rho_liquid;
        let p_vapor = bubble.pv;
        let p_laplace = 2.0 * bubble.sigma / radius;

        // Young–Laplace equilibrium gas pressure, compressed polytropically.
        let p_g0 = ambient_pressure - p_vapor + 2.0 * bubble.sigma / r0;
        let p_gas = p_g0 * (r0 / radius).powf(3.0 * bubble.gamma);

        // Ṙ = 0 (steady coupling residual): no viscous or inertial term.
        let p_internal = p_gas + p_vapor;
        // Static part of the liquid-side pressure; the acoustic perturbation
        // is added on the tensor below.
        let p_external_static = ambient_pressure + p_laplace;

        // R̈ = (P_int − P_ext_static − P_ac) / (ρ_l R)
        let scale = -1.0 / (rho_l * radius);
        let offset = (p_external_static - p_internal) as f32;
        let accel = be(coeus_autograd::scalar_mul(
            &be(coeus_autograd::scalar_add(acoustic_pressure, offset))?,
            scale as f32,
        ))?;

        be(coeus_autograd::scalar_mul(
            &accel,
            self.config.coupling_strength as f32,
        ))
    }

    /// Compute the acoustic scattering residual from bubble cloud.
    ///
    /// ## Theorem (Green's function acoustic scattering)
    ///
    /// For a spherical scatterer (bubble j) at `r_j` insonified by incident field
    /// `u_inc(r_j)`, the scattered pressure at receiver `r_i` is
    /// (Morse & Ingard 1968 §8.3):
    ///
    /// ```text
    /// u_scat(r_i) = u_inc(r_j) · f_bs(θ) · cos(k_l r) / r
    /// ```
    ///
    /// where `r = |r_i − r_j|` and `f_bs` is the Mie backscattering form function
    /// (Anderson 1950, eq. 14).  The incident field is evaluated at the *bubble*
    /// position (causality): the scatterer is driven by the field it is immersed
    /// in, not the field it radiates into.
    ///
    /// ## References
    /// - Anderson, V. C. (1950). *J. Acoust. Soc. Am.* 22, 426–431.
    /// - Morse, P. M. & Ingard, K. U. (1968). *Theoretical Acoustics* §8.3.
    pub(super) fn bubble_scattering_residual(
        &self,
        acoustic_field: &Var<f32, B>,
        bubble_positions: &Var<f32, B>,
    ) -> KwaversResult<Var<f32, B>> {
        let backend = B::default();

        if !self.config.nonlinear_acoustic {
            return be(Var::new(
                be(coeus_tensor::Tensor::zeros_on(
                    acoustic_field.tensor.shape(),
                    &backend,
                ))?,
                false,
            ));
        }

        // ─── Mie constants (computed once per call, constant across all bubble pairs) ───
        let omega = 2.0 * std::f32::consts::PI * self.config.center_frequency as f32;
        let k_l = omega / self.config.sound_speed as f32;

        // Interior sound speed: c_b = √(γ R_gas T / M)  — adiabatic ideal gas
        let gamma_b = self.config.bubble_params.gamma as f32;
        let m_gas = self.config.bubble_params.gas_species.molecular_weight() as f32;
        let t_amb = self.config.bubble_params.t0 as f32;
        let r_gas = kwavers_core::constants::GAS_CONSTANT as f32;
        let c_b = (gamma_b * r_gas * t_amb / m_gas).sqrt();
        let k_b = omega / c_b;

        // Ideal-gas density: ρ_b = P_0 M / (R_gas T)
        let rho_b = self.config.bubble_params.p0 as f32 * m_gas / (r_gas * t_amb);
        let rho_l = self.config.bubble_params.rho_liquid as f32;
        let r_bubble = self.config.bubble_params.r0 as f32;

        // Bubble positions are non-differentiable coordinate data (only used to
        // compute a scalar Mie phase/coefficient); read the raw values directly
        // rather than tracking gradients through a slice op.
        let pos_slice = bubble_positions.tensor.as_slice();
        let n_points = acoustic_field.tensor.shape()[0];

        let mut scattered_rows = Vec::with_capacity(n_points);

        for i in 0..n_points {
            let pos_i = (pos_slice[i * 2], pos_slice[i * 2 + 1]);
            let mut total = be(Var::new(
                be(coeus_tensor::Tensor::zeros_on(vec![1, 1], &backend))?,
                false,
            ))?;

            for j in 0..n_points {
                if i == j {
                    continue;
                }

                let pos_j = (pos_slice[j * 2], pos_slice[j * 2 + 1]);
                let dx = pos_i.0 - pos_j.0;
                let dy = pos_i.1 - pos_j.1;
                let dist_val = (dx * dx + dy * dy).sqrt().max(1e-6_f32);

                // Mie backscattering form function (Anderson 1950, eq. 14).
                let f_bs = mie_backscatter_form_function(k_l, k_b, rho_l, rho_b, r_bubble);
                let phase = k_l * dist_val;
                let scatter_coeff =
                    (f_bs.re * phase.cos() - f_bs.im * phase.sin()) / dist_val.max(1e-6_f32);

                // Incident field at bubble j drives the scattered field at receiver i.
                let field_j = be(coeus_autograd::slice(acoustic_field, &[(j, j + 1), (0, 1)]))?;
                let contribution = be(coeus_autograd::scalar_mul(&field_j, scatter_coeff))?;
                total = be(coeus_autograd::add(&total, &contribution))?;
            }
            scattered_rows.push(total);
        }

        let refs: Vec<&Var<f32, B>> = scattered_rows.iter().collect();
        be(coeus_autograd::cat(&refs, 0))
    }
}
