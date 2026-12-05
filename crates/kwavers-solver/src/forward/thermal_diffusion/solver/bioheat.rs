//! Conservative Pennes stepping for [`super::ThermalDiffusionSolver`].
//!
//! The explicit step, the backward-Euler step, and the steady solve all call
//! [`HeterogeneousPennes`](kwavers_physics::thermal::diffusion::HeterogeneousPennes).
//! Every call writes the current grid into the operator before stepping.
//! Shape, spacing, and arterial temperature are not a shape-only cache: face
//! weights are `k_f / h²`, so a same-shaped grid with a new spacing is a
//! different operator. Conductivity, volumetric heat capacity, and perfusion
//! are resampled from the medium and the optional perfusion field on that
//! same call.
//!
//! # Linear systems
//!
//! Backward Euler solves
//! ```text
//! (C / Δt + K) θ^{n+1} = (C / Δt) θ^n + Q
//! ```
//! and the steady state solves `K θ = Q`, with Athena's conjugate gradient.
//! `C = ρ c_p` is the diagonal volumetric heat capacity and `K` is the
//! symmetric conduction-plus-perfusion operator (harmonic-mean face
//! conductivity). The rows are not divided by `C`. That scaling is
//! nonsymmetric when neighbouring heat capacities differ, and conjugate
//! gradient requires symmetry. `K` itself does not contain `C`; heat capacity
//! only enters the transient mass term.
//!
//! # Source units
//!
//! `external_source` is a temperature rate [K/s], the same contract as
//! [`super::ThermalDiffusionSolver::update`]. The volumetric source recovered
//! for the balance law is `Q = (K/s) · ρ c_p` with the local heat capacity.
//! Callers that already divided a volumetric source by one scalar `ρ c_p`
//! remain exact on a uniform medium.
//!
//! # Spatial order
//!
//! Bioheat accepts `spatial_order == 2` only. The flux stencil is the
//! second-order harmonic interface law. A fourth-order request is rejected
//! before any temperature update. It is not run as a silent downgrade, and
//! this operator does not claim fourth-order convergence across a
//! conductivity jump. `spatial_order` 4 remains the non-bioheat Laplacian.
//!
//! # Explicit timestep
//!
//! [`super::ThermalDiffusionSolver::explicit_stable_dt`] is the monotonicity
//! bound `Δt ≤ min_i C_i / (Σ k_f/h² + W_i)` for the geometry and coefficients
//! of the call. [`super::ThermalDiffusionSolver::update`] rejects a larger
//! explicit step before changing the temperature. The bound is sufficient for
//! a discrete maximum principle. It is not the spectral stability limit.
//! Backward Euler is not limited by it.
//!
//! # Perfusion
//!
//! `W` [W/(m³·K)] = `w_b · c_b` is prescribed tissue perfusion, not a
//! predicted velocity. Public entry points:
//!
//! - [`HeterogeneousPennes::new`](kwavers_physics::thermal::diffusion::HeterogeneousPennes::new)
//!   and [`assign_coefficients`](kwavers_physics::thermal::diffusion::HeterogeneousPennes::assign_coefficients)
//!   take the field directly.
//! - [`super::ThermalDiffusionSolver::set_perfusion_coefficient`] replaces the
//!   scalar on the solver. [`super::ThermalDiffusionSolver::clear_perfusion_coefficient`]
//!   restores the broadcast.
//! - With no field, `perfusion_rate · ρ_b · c_b` is written onto every voxel,
//!   including CSF and water. The medium trait has no perfusion channel.
//! - Python `ThermalSimulation` exposes only that scalar. It does not set a
//!   per-voxel field.
//!
//! `W (T − T_a)` is perfusion heat exchange. Resolved blood or CSF flow, and
//! the fluid-side heat transport that would go with it, belong in a separate
//! CFD coupling. This module does not carry a velocity and does not add a
//! second heat-exchange term.

use aequitas::systems::si::quantities::Time;
use athena_core::ConvergencePolicy;
use kwavers_core::error::{KwaversError, KwaversResult, NumericalError, ValidationError};
use kwavers_grid::Grid;
use kwavers_medium::{density_at, Medium};
use kwavers_physics::thermal::diffusion::{HeterogeneousPennes, HeterogeneousPennesError};
use leto::{Array1, Array3, ArrayView3};

use crate::krylov::{solve_cg, SliceOperator, SlicePreconditioner};

use super::ThermalDiffusionSolver;

impl ThermalDiffusionSolver {
    /// Replace the scalar perfusion rate with a per-voxel coefficient.
    ///
    /// `perfusion` is `W` [W/(m³·K)] = `w_b · c_b`. Use `0` in CSF, water, and
    /// any other unperfused region. The field is not an advection velocity; a
    /// large value is only a sink toward arterial temperature. Passing a field
    /// replaces the scalar `perfusion_rate · ρ_b · c_b` broadcast entirely,
    /// including in voxels left at zero.
    ///
    /// # Errors
    ///
    /// A value is non-finite or negative. The shape is checked on the next
    /// step against the grid, not here.
    pub fn set_perfusion_coefficient(&mut self, perfusion: Array3<f64>) -> KwaversResult<()> {
        for (index, value) in perfusion.iter().enumerate() {
            if !(value.is_finite() && *value >= 0.0) {
                return Err(KwaversError::Validation(ValidationError::InvalidValue {
                    parameter: format!("perfusion_coefficient[{index}]"),
                    value: *value,
                    reason: "W must be finite and non-negative, in W/(m³·K)".to_owned(),
                }));
            }
        }
        self.perfusion_coefficient = Some(perfusion);
        Ok(())
    }

    /// Drop a per-voxel perfusion field and return to the scalar broadcast.
    pub fn clear_perfusion_coefficient(&mut self) {
        self.perfusion_coefficient = None;
    }

    /// Sufficient explicit monotonicity bound for this medium and grid, in seconds.
    ///
    /// `Δt ≤ min_i (ρ c_p)_i / (Σ_faces k_f / h² + W_i)`, using the spacing and
    /// coefficients of this call. A forward-Euler step at or below the bound
    /// has non-negative weights, which is a discrete maximum principle. A
    /// larger step can still be bounded in a norm, so this is not the spectral
    /// stability limit. [`Self::update`] rejects an explicit step above it.
    /// [`Self::step_implicit`] does not use this bound.
    ///
    /// # Errors
    ///
    /// Coefficient sampling fails (non-positive conductivity or heat capacity,
    /// or a perfusion field whose shape is not the grid).
    pub fn explicit_stable_dt(&mut self, medium: &dyn Medium, grid: &Grid) -> KwaversResult<f64> {
        self.sync_bioheat(medium, grid)?;
        Ok(self.operator()?.stable_dt())
    }

    /// One backward-Euler step of the conservative Pennes equation.
    ///
    /// Solves the symmetric mass-matrix system with Athena CG. Dose tracking,
    /// when enabled, advances by `dt` exactly as [`Self::update`] does.
    ///
    /// # Errors
    ///
    /// Invalid `dt`, a source or perfusion shape mismatch, an unphysical
    /// coefficient, or a CG solve that does not converge.
    pub fn step_implicit(
        &mut self,
        medium: &dyn Medium,
        grid: &Grid,
        dt: Time<f64>,
        external_source: Option<ArrayView3<'_, f64>>,
    ) -> KwaversResult<()> {
        let dt_s = dt.into_base();
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(invalid_dt(dt_s));
        }
        self.prepare_bioheat(medium, grid, external_source)?;
        let theta = self.solve_bioheat_system(dt_s, external_source, true)?;
        self.write_excess(&theta)?;
        self.record_thermal_dose(dt)
    }

    /// Steady state of the conservative Pennes equation, `K (T − T_a) = Q`.
    ///
    /// Heat capacity does not appear. Conductivity is strictly positive, so
    /// every grid neighbour is joined by a face of positive conductance and
    /// the domain is one connected component. A single voxel with `W > 0`
    /// anchors that component. With every `W = 0` the conduction operator
    /// has a constant null vector: zero net heating leaves the mean
    /// temperature undetermined, and nonzero net heating has no solution.
    /// Positive Jacobi diagonals do not remove that null space, and a
    /// residual-based CG exit can report success on a constant field. This
    /// method therefore rejects an unanchored system before calling CG and
    /// leaves the temperature unchanged. Backward Euler is not subject to
    /// the check: `C/Δt` removes the constant mode.
    ///
    /// This replaces the temperature field and does not advance the
    /// thermal-dose clock: it is not a time step.
    ///
    /// # Errors
    ///
    /// Sampling fails, no voxel has `W > 0`, or CG does not converge.
    pub fn solve_steady(
        &mut self,
        medium: &dyn Medium,
        grid: &Grid,
        external_source: Option<ArrayView3<'_, f64>>,
    ) -> KwaversResult<()> {
        self.prepare_bioheat(medium, grid, external_source)?;
        self.require_steady_anchor()?;
        let theta = self.solve_bioheat_system(0.0, external_source, false)?;
        self.write_excess(&theta)
    }

    pub(super) fn advance_bioheat_explicit(
        &mut self,
        medium: &dyn Medium,
        grid: &Grid,
        dt: Time<f64>,
        external_source: Option<ArrayView3<'_, f64>>,
    ) -> KwaversResult<()> {
        let dt_s = dt.into_base();
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(invalid_dt(dt_s));
        }
        self.prepare_bioheat(medium, grid, external_source)?;
        let bound = self.operator()?.stable_dt();
        if dt_s > bound {
            return Err(KwaversError::Validation(ValidationError::InvalidValue {
                parameter: "dt".to_owned(),
                value: dt_s,
                reason: format!(
                    "explicit step exceeds the monotonicity bound {bound}; the bound is sufficient for a discrete maximum principle and is not the spectral stability limit"
                ),
            }));
        }
        let ThermalDiffusionSolver {
            bioheat,
            bioheat_scratch,
            temperature,
            ..
        } = self;
        let Some(operator) = bioheat.as_ref() else {
            return Err(missing_operator());
        };
        let Some(scratch) = bioheat_scratch.as_mut() else {
            return Err(missing_operator());
        };
        operator
            .step_with_rate(temperature, dt_s, scratch, |i, j, k, _rho_cp| {
                external_source
                    .as_ref()
                    .map(|source| source[[i, j, k]])
                    .unwrap_or(0.0)
            })
            .map_err(coefficient_error)
    }

    fn prepare_bioheat(
        &mut self,
        medium: &dyn Medium,
        grid: &Grid,
        external_source: Option<ArrayView3<'_, f64>>,
    ) -> KwaversResult<()> {
        self.require_second_order_bioheat()?;
        self.check_source_shape(external_source)?;
        let shape = [grid.nx, grid.ny, grid.nz];
        if self.temperature.shape() != shape {
            return Err(KwaversError::DimensionMismatch(format!(
                "thermal temperature shape {:?} does not match grid {shape:?}",
                self.temperature.shape()
            )));
        }
        self.sync_bioheat(medium, grid)?;
        if self.bioheat_scratch.as_ref().map(shape_of) != Some(shape) {
            self.bioheat_scratch = Some(Array3::zeros(shape));
        }
        Ok(())
    }

    fn sync_bioheat(&mut self, medium: &dyn Medium, grid: &Grid) -> KwaversResult<()> {
        let shape = [grid.nx, grid.ny, grid.nz];
        if let Some(perfusion) = &self.perfusion_coefficient {
            if shape_of(perfusion) != shape {
                return Err(KwaversError::DimensionMismatch(format!(
                    "perfusion coefficient shape {:?} does not match grid {shape:?}",
                    perfusion.shape()
                )));
            }
        }
        let arterial = self.config.arterial_temperature.into_base();
        let spacing = [grid.dx, grid.dy, grid.dz];
        let uniform = self.uniform_perfusion_coefficient();
        let rebuild = self.bioheat.as_ref().map(HeterogeneousPennes::shape) != Some(shape);
        if rebuild {
            self.bioheat = Some(
                HeterogeneousPennes::allocate(shape, arterial, spacing)
                    .map_err(coefficient_error)?,
            );
        }
        let geometry = {
            let Some(operator) = self.bioheat.as_mut() else {
                return Err(missing_operator());
            };
            operator.set_geometry(arterial, spacing)
        };
        if let Err(error) = geometry {
            self.bioheat = None;
            return Err(coefficient_error(error));
        }
        let perfusion = self.perfusion_coefficient.as_ref();
        let Some(operator) = self.bioheat.as_mut() else {
            return Err(missing_operator());
        };
        let assigned = operator.assign_coefficients(|i, j, k| {
            let (x, y, z) = grid.coords(i, j, k);
            let density = density_at(medium, x, y, z, grid).into_base();
            let specific_heat = medium.specific_heat(x, y, z, grid).into_base();
            let conductivity = medium.thermal_conductivity(x, y, z, grid).into_base();
            let perfusion = perfusion.map(|field| field[[i, j, k]]).unwrap_or(uniform);
            (density * specific_heat, conductivity, perfusion)
        });
        if let Err(error) = assigned {
            self.bioheat = None;
            return Err(coefficient_error(error));
        }
        Ok(())
    }

    fn require_steady_anchor(&self) -> KwaversResult<()> {
        let anchored = self.operator()?.perfusion().iter().any(|&w| w > 0.0);
        if anchored {
            return Ok(());
        }
        Err(KwaversError::Validation(ValidationError::InvalidParameter {
            parameter: "perfusion".to_owned(),
            reason: "steady solve needs at least one voxel with W > 0; adiabatic conduction on this grid is one connected component because conductivity is positive, and without perfusion the constant mode is a null vector".to_owned(),
        }))
    }

    fn require_second_order_bioheat(&self) -> KwaversResult<()> {
        if self.config.spatial_order == 2 {
            return Ok(());
        }
        Err(KwaversError::Validation(ValidationError::InvalidValue {
            parameter: "spatial_order".to_owned(),
            value: self.config.spatial_order as f64,
            reason: "bioheat accepts only the second-order conservative flux stencil; a fourth-order request is rejected rather than downgraded, because that stencil is what keeps the harmonic interface law and global heat balance".to_owned(),
        }))
    }

    fn uniform_perfusion_coefficient(&self) -> f64 {
        self.config.perfusion_rate.into_base()
            * self.config.blood_density.into_base()
            * self.config.blood_specific_heat.into_base()
    }

    /// `steady == false` selects backward Euler at `dt`; `steady == true` ignores `dt`.
    fn solve_bioheat_system(
        &self,
        dt: f64,
        external_source: Option<ArrayView3<'_, f64>>,
        backward_euler: bool,
    ) -> KwaversResult<Vec<f64>> {
        let operator = self.operator()?;
        let n = operator.len();
        let mut rhs_values = vec![0.0; n];
        let volumetric = |i, j, k, rho_cp: f64| {
            external_source
                .as_ref()
                .map(|source| source[[i, j, k]] * rho_cp)
                .unwrap_or(0.0)
        };
        if backward_euler {
            operator
                .write_backward_euler_rhs(&self.temperature, dt, &mut rhs_values, volumetric)
                .map_err(coefficient_error)?;
        } else {
            operator
                .write_steady_rhs(&mut rhs_values, volumetric)
                .map_err(coefficient_error)?;
        }
        let diagonal = if backward_euler {
            operator
                .backward_euler_diagonal(dt)
                .map_err(coefficient_error)?
        } else {
            operator.steady_diagonal()
        };
        let mut initial = vec![0.0; n];
        operator
            .pack_excess(&self.temperature, &mut initial)
            .map_err(coefficient_error)?;
        // Steady state does not need the current transient as a guess, but it
        // is a legitimate one and saves iterations when the field is close.
        let mut solution = array_from_slice(&initial);
        let rhs = array_from_slice(&rhs_values);
        let linear = SliceOperator::new(n, |input: &[f64], output: &mut [f64]| {
            let applied = if backward_euler {
                operator.apply_backward_euler(input, output, dt)
            } else {
                operator.apply_steady(input, output)
            };
            if applied.is_err() {
                // Buffers are sized to the operator. A mismatch means the
                // Krylov workspace contract broke; a non-finite image makes
                // CG report non-convergence instead of aborting.
                output.fill(f64::NAN);
            }
        });
        let preconditioner =
            SlicePreconditioner::new(move |residual: &[f64], output: &mut [f64]| {
                for ((scaled, &value), &diag) in
                    output.iter_mut().zip(residual.iter()).zip(diagonal.iter())
                {
                    *scaled = if diag > 0.0 { value / diag } else { value };
                }
            });
        let policy = ConvergencePolicy::new(1.0e-14, 1.0e-12, n.max(1)).map_err(|error| {
            KwaversError::Validation(ValidationError::InvalidParameter {
                parameter: "cg_policy".to_owned(),
                reason: error.to_string(),
            })
        })?;
        let report = solve_cg(&linear, &preconditioner, &rhs, &mut solution, policy)?;
        if !report.converged() {
            return Err(KwaversError::Numerical(NumericalError::ConvergenceFailed {
                method: if backward_euler {
                    "heterogeneous Pennes backward Euler".to_owned()
                } else {
                    "heterogeneous Pennes steady state".to_owned()
                },
                iterations: report.iterations,
                error: report.final_residual_norm,
            }));
        }
        let mut theta = vec![0.0; n];
        for (slot, value) in theta.iter_mut().zip(solution.iter()) {
            *slot = *value;
        }
        Ok(theta)
    }

    fn write_excess(&mut self, theta: &[f64]) -> KwaversResult<()> {
        let ThermalDiffusionSolver {
            bioheat,
            temperature,
            ..
        } = self;
        let Some(operator) = bioheat.as_ref() else {
            return Err(missing_operator());
        };
        operator
            .unpack_temperature(theta, temperature)
            .map_err(coefficient_error)
    }

    fn operator(&self) -> KwaversResult<&HeterogeneousPennes> {
        self.bioheat.as_ref().ok_or_else(missing_operator)
    }

    pub(super) fn record_thermal_dose(&mut self, dt: Time<f64>) -> KwaversResult<()> {
        if let Some(calculator) = self.dose_calculator.as_mut() {
            self.current_time += dt;
            calculator.update_dose(&self.temperature, dt, self.current_time)?;
        }
        Ok(())
    }

    pub(super) fn check_source_shape(
        &self,
        external_source: Option<ArrayView3<'_, f64>>,
    ) -> KwaversResult<()> {
        let shape = self.temperature.shape();
        if let Some(source) = external_source.as_ref() {
            if source.shape() != shape {
                return Err(KwaversError::DimensionMismatch(format!(
                    "thermal diffusion source shape {:?} does not match temperature shape {:?}",
                    source.shape(),
                    shape
                )));
            }
        }
        Ok(())
    }
}

fn array_from_slice(values: &[f64]) -> Array1<f64> {
    let mut array = Array1::zeros([values.len()]);
    for (slot, &value) in array.iter_mut().zip(values.iter()) {
        *slot = value;
    }
    array
}

fn shape_of(field: &Array3<f64>) -> [usize; 3] {
    let [nx, ny, nz] = field.shape();
    [nx, ny, nz]
}

fn missing_operator() -> KwaversError {
    KwaversError::InternalError("heterogeneous Pennes operator is not initialised".to_owned())
}

fn invalid_dt(dt: f64) -> KwaversError {
    KwaversError::Validation(ValidationError::InvalidValue {
        parameter: "dt".to_owned(),
        value: dt,
        reason: "thermal time step must be finite and positive".to_owned(),
    })
}

fn coefficient_error(error: HeterogeneousPennesError) -> KwaversError {
    match error {
        HeterogeneousPennesError::ShapeMismatch => KwaversError::DimensionMismatch(
            "heterogeneous Pennes coefficient fields differ in shape".to_owned(),
        ),
        HeterogeneousPennesError::InvalidCoefficient {
            field,
            index,
            value,
        } => KwaversError::Validation(ValidationError::InvalidValue {
            parameter: format!("{field} at {index:?}"),
            value,
            reason: "volumetric heat capacity and conductivity must be finite and positive; perfusion must be finite and non-negative; arterial temperature must be finite".to_owned(),
        }),
        HeterogeneousPennesError::InvalidSpacing => {
            KwaversError::Validation(ValidationError::InvalidParameter {
                parameter: "spacing".to_owned(),
                reason: "grid spacing must be finite and positive".to_owned(),
            })
        }
        HeterogeneousPennesError::InvalidTimeStep => {
            KwaversError::Validation(ValidationError::InvalidParameter {
                parameter: "dt".to_owned(),
                reason: "time step must be finite and positive".to_owned(),
            })
        }
        HeterogeneousPennesError::BufferLength { expected, actual } => {
            KwaversError::DimensionMismatch(format!(
                "heterogeneous Pennes buffer length {actual} does not match {expected} voxels"
            ))
        }
        HeterogeneousPennesError::FieldShape { expected, actual } => {
            KwaversError::DimensionMismatch(format!(
                "heterogeneous Pennes field shape {actual:?} does not match operator shape {expected:?}"
            ))
        }
    }
}
