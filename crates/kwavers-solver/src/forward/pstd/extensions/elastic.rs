//! PSTD elastic extension — spectral isotropic-elastic stress/velocity
//! kernels that turn the canonical [`super::super::PSTDSolver`] into a
//! μ-aware elastic stepper.
//!
//! The spectral kernels are for homogeneous media. A constant material
//! coefficient can multiply a spectral derivative directly. Spatially varying
//! coefficients must be applied in real space after differentiation.
//! Use [super::ElasticPstdOrchestrator] for heterogeneous media.
//!
//! With zero shear modulus and zero initial shear stress, the homogeneous
//! update preserves zero shear stress and advances the normal stresses.
//!
//! # History
//!
//! The two `apply_*_in_place` functions previously lived as
//! `pub(crate)` methods on
//! [`kwavers_physics::acoustics::mechanics::elastic_wave::ElasticWave`] in
//! `solver/forward/elastic_wave.rs`. That file also carried an
//! `impl AcousticWaveModel for ElasticWave` whose `update_wave` hard-coded
//! `μ = 0` (`mu_scratch.fill(0.0)`) and therefore reduced to a duplicate
//! pseudospectral acoustic-fluid stepper, parallel to
//! [`super::super::PSTDSolver`]. Per the canonical solver matrix in
//! [`crate::forward`], that duplicate has been deleted; the spectral
//! primitives — the genuinely useful piece — live here as a PSTD plugin.

use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::fft::Complex64;
use kwavers_physics::acoustics::mechanics::elastic_wave::{
    parameters::{StressUpdateParams, VelocityUpdateParams},
    spectral_fields::{SpectralStressFields, SpectralVelocityFields},
};
use leto::ArrayView3;

/// Inputs to a single spectral elastic stress update.
///
/// Type alias for the existing [`StressUpdateParams`] so the public PSTD
/// extension surface is self-documenting (`SpectralStressUpdateInputs`)
/// without forcing readers to navigate into the physics module to understand
/// the kernel's contract.
pub type SpectralStressUpdateInputs<'a> = StressUpdateParams<'a>;

/// Inputs to a single spectral elastic velocity update.
pub type SpectralVelocityUpdateInputs<'a> = VelocityUpdateParams<'a>;

/// Configuration knobs for [`PstdElasticPlugin`].
///
/// Configuration for [`PstdElasticPlugin`].
///
/// The plugin currently has no tunable knobs beyond the shape it inherits
/// from the host PSTD solver. The unit struct keeps that explicit: future
/// flags (for example, anisotropic stiffness or viscoelastic memory variables)
/// belong here rather than on the host configuration.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpectralElasticConfig;

/// Homogeneous spectral elastic update kernels.
///
/// A handle that callers construct once per simulation and consult inside
/// the PSTD step loop. Holds no per-step state today; the API is shaped so
/// that the planned `SolverType::ElasticPSTD` orchestrator (see the `[arch]`
/// entry in `backlog.md`) can attach scratch buffers later without breaking
/// callers.
#[derive(Debug, Default)]
pub struct PstdElasticPlugin {
    config: SpectralElasticConfig,
}

impl PstdElasticPlugin {
    /// Construct a new plugin from its config.
    #[must_use]
    pub fn new(config: SpectralElasticConfig) -> Self {
        Self { config }
    }

    /// Borrow the active config.
    #[must_use]
    pub fn config(&self) -> &SpectralElasticConfig {
        &self.config
    }

    /// Update the spectral stress tensor in place.
    ///
    /// # Mathematical specification
    ///
    /// The incremental form of Hooke's law for a homogeneous isotropic
    /// elastic medium. The kernel adds each increment to the current stress:
    ///
    /// ```text
    ///   Δσ̃ₓₓ = dt · (λ · div_v + 2μ · ikₓ ṽₓ)
    ///   Δσ̃ᵧᵧ = dt · (λ · div_v + 2μ · ikᵧ ṽᵧ)
    ///   Δσ̃ᵤᵤ = dt · (λ · div_v + 2μ · ikᵤ ṽᵤ)
    ///   Δσ̃ₓᵧ = dt · μ · (ikᵧ ṽₓ + ikₓ ṽᵧ)
    ///   Δσ̃ₓᵤ = dt · μ · (ikᵤ ṽₓ + ikₓ ṽᵤ)
    ///   Δσ̃ᵧᵤ = dt · μ · (ikᵤ ṽᵧ + ikᵧ ṽᵤ)
    /// ```
    ///
    /// The valid path uses no heap allocation.
    ///
    /// # Errors
    ///
    /// Returns an error before writing to the output if either Lamé coefficient
    /// is empty, non-finite, or spatially varying. Use [super::ElasticPstdOrchestrator]
    /// for spatially varying materials.
    pub fn apply_stress_update_in_place(
        &self,
        params: &SpectralStressUpdateInputs<'_>,
        out: &mut SpectralStressFields,
    ) -> KwaversResult<()> {
        let lambda = homogeneous_coefficient(params.lame_lambda.view(), "Lamé λ")?;
        let mu = homogeneous_coefficient(params.lame_mu.view(), "Lamé μ")?;
        let c_dt = Complex64::new(params.dt, 0.0);
        let [nx, ny, nz] = out.txx.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let kap = params.kappa[[i, j, k]];
                    let dkx = params.dkx_op[[i, 0, 0]] * kap;
                    let dky = params.dky_op[[j, 0, 0]] * kap;
                    let dkz = params.dkz_op[[k, 0, 0]] * kap;

                    let vx = params.vx_fft[[i, j, k]];
                    let vy = params.vy_fft[[i, j, k]];
                    let vz = params.vz_fft[[i, j, k]];

                    let div_v = dkx * vx + dky * vy + dkz * vz;

                    out.txx[[i, j, k]] =
                        params.txx_fft[[i, j, k]] + c_dt * (lambda * div_v + 2.0 * mu * (dkx * vx));
                    out.tyy[[i, j, k]] =
                        params.tyy_fft[[i, j, k]] + c_dt * (lambda * div_v + 2.0 * mu * (dky * vy));
                    out.tzz[[i, j, k]] =
                        params.tzz_fft[[i, j, k]] + c_dt * (lambda * div_v + 2.0 * mu * (dkz * vz));
                    out.txy[[i, j, k]] =
                        params.txy_fft[[i, j, k]] + c_dt * mu * (dky * vx + dkx * vy);
                    out.txz[[i, j, k]] =
                        params.txz_fft[[i, j, k]] + c_dt * mu * (dkz * vx + dkx * vz);
                    out.tyz[[i, j, k]] =
                        params.tyz_fft[[i, j, k]] + c_dt * mu * (dkz * vy + dky * vz);
                }
            }
        }
        Ok(())
    }

    /// Update the spectral velocity field in place.
    ///
    /// # Mathematical specification
    ///
    /// Newton's second law in the spectral domain with the full elastic
    /// stress tensor (acoustic-fluid limit recovers `−∇p`):
    ///
    /// ```text
    ///   ṽₓ(t+dt) = ṽₓ(t) + (dt/ρ) · (ikₓ σ̃ₓₓ + ikᵧ σ̃ₓᵧ + ikᵤ σ̃ₓᵤ)
    ///   ṽᵧ(t+dt) = ṽᵧ(t) + (dt/ρ) · (ikₓ σ̃ₓᵧ + ikᵧ σ̃ᵧᵧ + ikᵤ σ̃ᵧᵤ)
    ///   ṽᵤ(t+dt) = ṽᵤ(t) + (dt/ρ) · (ikₓ σ̃ₓᵤ + ikᵧ σ̃ᵧᵤ + ikᵤ σ̃ᵤᵤ)
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error before writing to the output if density is empty,
    /// non-finite, non-positive, or spatially varying. Use
    /// [super::ElasticPstdOrchestrator] for spatially varying materials.
    pub fn apply_velocity_update_in_place(
        &self,
        params: &SpectralVelocityUpdateInputs<'_>,
        out: &mut SpectralVelocityFields,
    ) -> KwaversResult<()> {
        let rho = homogeneous_coefficient(params.density, "density")?;
        if rho <= 0.0 {
            return Err(KwaversError::InvalidInput(
                "Spectral elastic density must be positive".to_owned(),
            ));
        }
        let c_dt_rho = Complex64::new(params.dt / rho, 0.0);

        let [nx, ny, nz] = out.vx.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let kap = params.kappa[[i, j, k]];
                    let dkx = params.dkx_op[[i, 0, 0]] * kap;
                    let dky = params.dky_op[[j, 0, 0]] * kap;
                    let dkz = params.dkz_op[[k, 0, 0]] * kap;

                    let dtxx_dx = dkx * params.txx_fft[[i, j, k]];
                    let dtxy_dy = dky * params.txy_fft[[i, j, k]];
                    let dtxz_dz = dkz * params.txz_fft[[i, j, k]];

                    let dtxy_dx = dkx * params.txy_fft[[i, j, k]];
                    let dtyy_dy = dky * params.tyy_fft[[i, j, k]];
                    let dtyz_dz = dkz * params.tyz_fft[[i, j, k]];

                    let dtxz_dx = dkx * params.txz_fft[[i, j, k]];
                    let dtyz_dy = dky * params.tyz_fft[[i, j, k]];
                    let dtzz_dz = dkz * params.tzz_fft[[i, j, k]];

                    out.vx[[i, j, k]] =
                        params.vx_fft[[i, j, k]] + c_dt_rho * (dtxx_dx + dtxy_dy + dtxz_dz);
                    out.vy[[i, j, k]] =
                        params.vy_fft[[i, j, k]] + c_dt_rho * (dtxy_dx + dtyy_dy + dtyz_dz);
                    out.vz[[i, j, k]] =
                        params.vz_fft[[i, j, k]] + c_dt_rho * (dtxz_dx + dtyz_dy + dtzz_dz);
                }
            }
        }
        Ok(())
    }
}

fn homogeneous_coefficient(field: ArrayView3<'_, f64>, name: &str) -> KwaversResult<f64> {
    let mut values = field.iter().copied();
    if let Some(first) = values.next() {
        if first.is_finite() && values.all(|value| value == first) {
            return Ok(first);
        }
    }
    Err(KwaversError::InvalidInput(format!(
        "Spectral elastic {name} must be finite and spatially constant. Use ElasticPstdOrchestrator for heterogeneous media"
    )))
}

#[cfg(test)]
mod tests {
    use super::{PstdElasticPlugin, SpectralVelocityFields, VelocityUpdateParams};
    use kwavers_core::constants::fundamental::DENSITY_WATER_NOMINAL;
    use kwavers_math::fft::Complex64;
    use kwavers_physics::acoustics::mechanics::elastic_wave::parameters::StressUpdateParams;
    use kwavers_physics::acoustics::mechanics::elastic_wave::spectral_fields::SpectralStressFields;
    use leto::Array3;

    /// A homogeneous acoustic medium with zero initial shear stays shear-free.
    #[test]
    fn pstd_elastic_plugin_reduces_to_acoustic_when_mu_is_zero() {
        let (nx, ny, nz) = (8usize, 8, 8);
        let make_v = || {
            let mut v = Array3::<Complex64>::from_elem([nx, ny, nz], Complex64::default());
            for ([i, j, k], x) in v
                .indexed_iter_mut()
                .expect("velocity test fixture is indexable")
            {
                *x = Complex64::new((i + j + k) as f64 + 1.0, (i * j + 1) as f64);
            }
            v
        };
        let vx_fft = make_v();
        let vy_fft = make_v();
        let vz_fft = make_v();

        let mut dkx_op = Array3::<Complex64>::from_elem([nx, 1, 1], Complex64::default());
        let mut dky_op = Array3::<Complex64>::from_elem([ny, 1, 1], Complex64::default());
        let mut dkz_op = Array3::<Complex64>::from_elem([nz, 1, 1], Complex64::default());
        for i in 0..nx {
            dkx_op[[i, 0, 0]] = Complex64::new(0.0, (i + 1) as f64 * 0.1);
        }
        for j in 0..ny {
            dky_op[[j, 0, 0]] = Complex64::new(0.0, (j + 1) as f64 * 0.1);
        }
        for k in 0..nz {
            dkz_op[[k, 0, 0]] = Complex64::new(0.0, (k + 1) as f64 * 0.1);
        }

        let lame_lambda = Array3::<f64>::from_elem([nx, ny, nz], 2.25e9);
        let lame_mu = Array3::<f64>::zeros([nx, ny, nz]);
        let density = Array3::<f64>::from_elem([nx, ny, nz], DENSITY_WATER_NOMINAL);
        let stress_current = SpectralStressFields::new(nx, ny, nz);
        let unit_kappa = Array3::<f64>::ones([nx, ny, nz]);

        let mut params = StressUpdateParams {
            vx_fft: &vx_fft,
            vy_fft: &vy_fft,
            vz_fft: &vz_fft,
            txx_fft: &stress_current.txx,
            tyy_fft: &stress_current.tyy,
            tzz_fft: &stress_current.tzz,
            txy_fft: &stress_current.txy,
            txz_fft: &stress_current.txz,
            tyz_fft: &stress_current.tyz,
            dkx_op: &dkx_op,
            dky_op: &dky_op,
            dkz_op: &dkz_op,
            lame_lambda: &lame_lambda,
            lame_mu: &lame_mu,
            density: density.view(),
            dt: 1e-7,
            kappa: &unit_kappa,
        };

        let mut out = SpectralStressFields::new(nx, ny, nz);
        let plugin = PstdElasticPlugin::default();
        plugin
            .apply_stress_update_in_place(&params, &mut out)
            .unwrap();

        let zero = Complex64::new(0.0, 0.0);
        for x in out.txy.iter().chain(out.txz.iter()).chain(out.tyz.iter()) {
            assert_eq!(*x, zero, "shear stress must be zero when μ = 0");
        }
        let any_normal_nonzero = out
            .txx
            .iter()
            .chain(out.tyy.iter())
            .chain(out.tzz.iter())
            .any(|x| *x != zero);
        assert!(
            any_normal_nonzero,
            "normal stresses must be non-zero for a non-trivial velocity field"
        );

        let layered_lambda =
            Array3::from_shape_fn(
                [nx, ny, nz],
                |[i, _, _]| if i < nx / 2 { 2.25e9 } else { 9e9 },
            );
        let layered_mu =
            Array3::from_shape_fn([nx, ny, nz], |[i, _, _]| if i < nx / 2 { 0.0 } else { 1e9 });
        let sentinel = Complex64::new(7.0, 3.0);
        out.txx.fill(sentinel);
        out.tyy.fill(sentinel);
        out.tzz.fill(sentinel);
        out.txy.fill(sentinel);
        out.txz.fill(sentinel);
        out.tyz.fill(sentinel);
        for (lambda, mu, coefficient) in [
            (&layered_lambda, &lame_mu, "Lamé λ"),
            (&lame_lambda, &layered_mu, "Lamé μ"),
        ] {
            params.lame_lambda = lambda;
            params.lame_mu = mu;
            let error = plugin
                .apply_stress_update_in_place(&params, &mut out)
                .unwrap_err();
            assert!(error.to_string().contains(coefficient));
            assert!(error.to_string().contains("ElasticPstdOrchestrator"));
            for field in [&out.txx, &out.tyy, &out.tzz, &out.txy, &out.txz, &out.tyz] {
                assert!(field.iter().all(|&value| value == sentinel));
            }
        }
    }

    #[test]
    fn spectral_velocity_uses_uniform_density_and_rejects_layered_density() {
        let (nx, ny, nz) = (4, 1, 1);
        let shape = [nx, ny, nz];
        let dx = Complex64::new(0.0, 1.0);
        let dkx = Array3::from_elem(shape, dx);
        let dky = Array3::zeros([ny, 1, 1]);
        let dkz = Array3::zeros([nz, 1, 1]);
        let kappa = Array3::ones(shape);
        let zero = Array3::zeros(shape);
        let normal_stress = Array3::from_elem(shape, Complex64::new(3.0, 0.0));
        let homogeneous_density = Array3::from_elem(shape, 2.0);
        let mut params = VelocityUpdateParams {
            vx_fft: &zero,
            vy_fft: &zero,
            vz_fft: &zero,
            txx_fft: &normal_stress,
            tyy_fft: &zero,
            tzz_fft: &zero,
            txy_fft: &zero,
            txz_fft: &zero,
            tyz_fft: &zero,
            dkx_op: &dkx,
            dky_op: &dky,
            dkz_op: &dkz,
            density: homogeneous_density.view(),
            dt: 0.5,
            kappa: &kappa,
        };
        let plugin = PstdElasticPlugin::default();
        let mut out = SpectralVelocityFields::new(nx, ny, nz);
        plugin
            .apply_velocity_update_in_place(&params, &mut out)
            .unwrap();
        let expected = Complex64::new(0.0, 0.75);
        assert!(out.vx.iter().all(|&value| value == expected));

        let layered_density =
            Array3::from_shape_fn(shape, |[i, _, _]| if i < nx / 2 { 2.0 } else { 4.0 });
        params.density = layered_density.view();
        let sentinel = Complex64::new(4.0, 8.0);
        out.vx.fill(sentinel);
        out.vy.fill(sentinel);
        out.vz.fill(sentinel);
        let error = plugin
            .apply_velocity_update_in_place(&params, &mut out)
            .unwrap_err();
        assert!(error.to_string().contains("density"));
        assert!(error.to_string().contains("ElasticPstdOrchestrator"));
        for field in [&out.vx, &out.vy, &out.vz] {
            assert!(field.iter().all(|&value| value == sentinel));
        }
    }
}
