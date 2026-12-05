//! Optical diffusion solver implementation.

use crate::forward::nonlinear::kzk::spectral_helpers::wavenumber_vec;
use crate::krylov::{convergence_failure, policy, solve_cg, SliceOperator, SlicePreconditioner};
use kwavers_grid::Grid;
use leto::{Array1, Array3, ArrayView3};

use std::cell::RefCell;
use std::sync::Arc;

use kwavers_core::error::{KwaversError, KwaversResult, NumericalError};
use kwavers_math::fft::{get_fft_for_grid, Complex64, Fft3d};
use kwavers_medium::Medium;

const RELATIVE_RESIDUAL_TOLERANCE: f64 = 1e-10;
const MAX_REFINEMENT_ITERATIONS: usize = 256;

/// Periodic FFT-based optical diffusion solver for absorbed-energy generation.
#[derive(Debug)]
pub struct OpticalDiffusionSolver {
    /// Absorption coefficient `μ_a` [m⁻¹].
    mu_a: Array3<f64>,
    /// Reduced scattering coefficient `μ_s'` [m⁻¹].
    mu_s_prime: Array3<f64>,
    /// Squared effective attenuation `μ_eff² = 3μ_a(μ_a+μ_s')`.
    mu_eff_squared: Array3<f64>,
    /// Fluence `Φ(r)` [W/m²].
    fluence: Array3<f64>,
    /// Absorbed energy density `H = μ_a Φ` [W/m³].
    absorbed_energy: Array3<f64>,
    grid: Grid,
    fft: Arc<Fft3d>,
    k_squared: Array3<f64>,
    spectral_field: Array3<Complex64>,
}

impl OpticalDiffusionSolver {
    /// Build the optical solver from explicit material fields.
    ///
    /// # Errors
    /// Returns [`Err`] when the input shapes do not match the grid or the
    /// coefficient fields are negative, non-finite, or overflow `μ_eff²`.
    pub fn new(grid: Grid, mu_a: Array3<f64>, mu_s_prime: Array3<f64>) -> KwaversResult<Self> {
        if mu_a.shape() != [grid.nx, grid.ny, grid.nz]
            || mu_s_prime.shape() != [grid.nx, grid.ny, grid.nz]
        {
            return Err(KwaversError::DimensionMismatch(
                "optical coefficient fields must match the simulation grid".to_owned(),
            ));
        }

        let mut mu_eff_squared = Array3::zeros((grid.nx, grid.ny, grid.nz));
        for ((reaction, &absorption), &scattering) in mu_eff_squared
            .iter_mut()
            .zip(mu_a.iter())
            .zip(mu_s_prime.iter())
        {
            *reaction = 3.0 * absorption * (absorption + scattering);
            if !(absorption >= 0.0 && scattering >= 0.0 && reaction.is_finite()) {
                return Err(KwaversError::InvalidInput(
                    "optical coefficients must be finite, nonnegative, and yield finite squared attenuation"
                        .to_owned(),
                ));
            }
        }

        let kx = wavenumber_vec(grid.nx, grid.dx);
        let ky = wavenumber_vec(grid.ny, grid.dy);
        let kz = wavenumber_vec(grid.nz, grid.dz);
        let mut k_squared = Array3::zeros((grid.nx, grid.ny, grid.nz));
        for i in 0..grid.nx {
            for j in 0..grid.ny {
                for k in 0..grid.nz {
                    k_squared[[i, j, k]] =
                        kx[i].mul_add(kx[i], ky[j].mul_add(ky[j], kz[k] * kz[k]));
                }
            }
        }

        Ok(Self {
            mu_a,
            mu_s_prime,
            mu_eff_squared,
            fluence: Array3::zeros((grid.nx, grid.ny, grid.nz)),
            absorbed_energy: Array3::zeros((grid.nx, grid.ny, grid.nz)),
            fft: get_fft_for_grid(grid.nx, grid.ny, grid.nz),
            k_squared,
            spectral_field: Array3::zeros((grid.nx, grid.ny, grid.nz)),
            grid,
        })
    }

    /// Build the optical solver from the medium's optical coefficients.
    ///
    /// # Errors
    /// Returns [`Err`] when a medium-supplied optical coefficient is invalid.
    pub fn from_medium(grid: Grid, medium: &dyn Medium) -> KwaversResult<Self> {
        let mut mu_a = Array3::zeros((grid.nx, grid.ny, grid.nz));
        let mut mu_s_prime = Array3::zeros((grid.nx, grid.ny, grid.nz));

        for k in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    let (x, y, z) = grid.indices_to_coordinates(i, j, k);
                    mu_a[[i, j, k]] = medium
                        .optical_absorption_coefficient(x, y, z, &grid)
                        .into_base();
                    mu_s_prime[[i, j, k]] = medium
                        .optical_reduced_scattering_coefficient(x, y, z, &grid)
                        .map_err(|error| {
                            KwaversError::InvalidInput(format!(
                                "invalid reduced scattering coefficient at ({i},{j},{k}): {error}"
                            ))
                        })?
                        .in_unit::<aequitas::systems::si::units::PerMeter>();
                }
            }
        }

        Self::new(grid, mu_a, mu_s_prime)
    }

    /// Solve `(-∇² + μ_eff²) Φ = source` with periodic boundaries.
    ///
    /// The source is the right-hand side of the normalized equation. For the
    /// constant-`D` equation `-D∇²Φ + μ_aΦ = S`, pass `S/D`.
    /// A fully nonabsorbing periodic domain requires a zero-mean source,
    /// in which case the solution is chosen to have zero mean.
    ///
    /// # Errors
    /// Returns [`Err`] for an invalid source, an incompatible periodic zero
    /// mode, or a heterogeneous solve that fails to converge.
    pub fn solve(&mut self, source: &Array3<f64>) -> KwaversResult<&Array3<f64>> {
        self.solve_with_budget(source, MAX_REFINEMENT_ITERATIONS)
    }

    fn solve_with_budget(
        &mut self,
        source: &Array3<f64>,
        max_iterations: usize,
    ) -> KwaversResult<&Array3<f64>> {
        if source.shape() != [self.grid.nx, self.grid.ny, self.grid.nz] {
            return Err(KwaversError::DimensionMismatch(
                "optical source shape must match the simulation grid".to_owned(),
            ));
        }
        if source.iter().any(|value| !value.is_finite()) {
            return Err(KwaversError::InvalidInput(
                "optical source must be finite".to_owned(),
            ));
        }

        let first = self.mu_eff_squared[[0, 0, 0]];
        let uniform = self.mu_eff_squared.iter().all(|&value| value == first);
        let reference = if uniform {
            if first == 0.0 {
                check_periodic_zero_mode(source)?;
            }
            first
        } else {
            let count = self.mu_eff_squared.len() as f64;
            self.mu_eff_squared.iter().map(|&value| value / count).sum()
        };

        let invert_reference = |mode: &mut Complex64, k_squared| {
            let eigenvalue = k_squared + reference;
            if eigenvalue > 0.0 {
                *mode /= eigenvalue;
            } else {
                *mode = Complex64::default();
            }
        };
        apply_spectral_filter(
            &self.fft,
            &self.k_squared,
            &mut self.spectral_field,
            source.iter().copied(),
            invert_reference,
        );

        if uniform {
            // The spectral inverse is already the solution in a uniform medium.
            store_fluence(
                &mut self.fluence,
                &mut self.absorbed_energy,
                &self.mu_a,
                || self.spectral_field.iter().map(|mode| mode.re),
            )?;
        } else {
            let rhs: Array1<f64> = source.iter().copied().collect();
            let mut solution: Array1<f64> =
                self.spectral_field.iter().map(|mode| mode.re).collect();
            let spectrum = RefCell::new(&mut self.spectral_field);
            let fft = &self.fft;
            let k_squared = &self.k_squared;
            let mu_eff_squared = &self.mu_eff_squared;
            let operator = SliceOperator::new(rhs.len(), |input, output| {
                let mut buffer = spectrum.borrow_mut();
                apply_spectral_filter(
                    fft,
                    k_squared,
                    &mut buffer,
                    input.iter().copied(),
                    |mode, k_sq| {
                        *mode *= k_sq;
                    },
                );
                for (((value, laplacian), &reaction), &phi) in output
                    .iter_mut()
                    .zip(buffer.iter())
                    .zip(mu_eff_squared.iter())
                    .zip(input)
                {
                    *value = reaction.mul_add(phi, laplacian.re);
                }
            });
            let preconditioner = SlicePreconditioner::new(|input: &[f64], output: &mut [f64]| {
                let mut buffer = spectrum.borrow_mut();
                apply_spectral_filter(
                    fft,
                    k_squared,
                    &mut buffer,
                    input.iter().copied(),
                    invert_reference,
                );
                for (value, mode) in output.iter_mut().zip(buffer.iter()) {
                    *value = mode.re;
                }
            });
            let report = solve_cg(
                &operator,
                &preconditioner,
                &rhs,
                &mut solution,
                policy(0.0, RELATIVE_RESIDUAL_TOLERANCE, max_iterations)?,
            )?;
            if !report.converged() {
                return Err(convergence_failure("optical diffusion", &report));
            }
            store_fluence(
                &mut self.fluence,
                &mut self.absorbed_energy,
                &self.mu_a,
                || solution.iter().copied(),
            )?;
        }

        Ok(&self.fluence)
    }

    #[must_use]
    pub fn absorbed_energy_density(&self) -> ArrayView3<'_, f64> {
        self.absorbed_energy.view()
    }

    #[must_use]
    pub fn fluence(&self) -> ArrayView3<'_, f64> {
        self.fluence.view()
    }

    #[must_use]
    pub fn reduced_scattering(&self) -> ArrayView3<'_, f64> {
        self.mu_s_prime.view()
    }
}

fn check_periodic_zero_mode(source: &Array3<f64>) -> KwaversResult<()> {
    let scale = source.iter().map(|value| value.abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return Ok(());
    }

    let (signed, magnitude) = source
        .iter()
        .map(|&value| value / scale)
        .fold((0.0, 0.0), |(signed, magnitude), value| {
            (signed + value, magnitude + value.abs())
        });
    if signed.abs() > 64.0 * f64::EPSILON * magnitude {
        return Err(KwaversError::InvalidInput(
            "nonabsorbing periodic optical diffusion requires a zero-mean source".to_owned(),
        ));
    }
    Ok(())
}

fn apply_spectral_filter(
    fft: &Fft3d,
    k_squared: &Array3<f64>,
    field: &mut Array3<Complex64>,
    values: impl Iterator<Item = f64>,
    filter: impl Fn(&mut Complex64, f64),
) {
    for (mode, value) in field.iter_mut().zip(values) {
        *mode = Complex64::new(value, 0.0);
    }
    fft.forward_complex_inplace(field);
    for (mode, &k_squared) in field.iter_mut().zip(k_squared.iter()) {
        filter(mode, k_squared);
    }
    fft.inverse_complex_inplace(field);
}

fn store_fluence<I: Iterator<Item = f64>>(
    fluence: &mut Array3<f64>,
    absorbed_energy: &mut Array3<f64>,
    mu_a: &Array3<f64>,
    values: impl Fn() -> I,
) -> KwaversResult<()> {
    if values()
        .zip(mu_a.iter())
        .any(|(phi, &absorption)| !phi.is_finite() || !(absorption * phi).is_finite())
    {
        return Err(KwaversError::Numerical(NumericalError::Overflow));
    }
    for (((target, absorbed), &absorption), phi) in fluence
        .iter_mut()
        .zip(absorbed_energy.iter_mut())
        .zip(mu_a.iter())
        .zip(values())
    {
        *target = phi;
        *absorbed = absorption * phi;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
