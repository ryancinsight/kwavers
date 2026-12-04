//! Heterogeneous, conservative Pennes bioheat operator.
//!
//! Per voxel,
//! ```text
//! (ρ c_p) ∂T/∂t = ∇·(k ∇T) − W (T − T_a) + Q
//! ```
//! with volumetric heat capacity `ρ c_p` [J/(m³·K)], conductivity `k`
//! [W/(m·K)], perfusion coefficient `W` [W/(m³·K)] and source `Q` [W/m³].
//!
//! # Perfusion
//!
//! `W = w_b · c_b`. `w_b` is the blood *mass* perfusion rate [kg/(m³·s)] and
//! `c_b` is the specific heat of blood [J/(kg·K)], so `W` is a volumetric
//! heat-transfer coefficient [W/(m³·K)]. Equivalently, if `ω_b` is a
//! volumetric perfusion rate [1/s] and `ρ_b` the blood density,
//! `w_b = ω_b ρ_b` and `W = ω_b ρ_b c_b`.
//!
//! Cerebrospinal fluid and water are unperfused: `W = 0` in those voxels.
//! Bone is likewise unperfused. The equation contains no advection. A region
//! of large `W` is only a volumetric sink toward arterial temperature, not a
//! model of blood flow or of CSF motion.
//!
//! # Flux form
//!
//! [`super::PennesBioheat`] advances `α(x) ∇²T` with one scalar perfusion
//! rate. At a conductivity jump that stencil does not conserve heat: the
//! flux leaving a cell is not the flux entering its neighbour. This operator
//! discretises `∇·(k ∇T)` with the harmonic mean on each face,
//! ```text
//! k_f = 2 k_a k_b / (k_a + k_b)
//! ```
//! which is the exact series conductance of two half-cells. Face flux is
//! therefore continuous, and on an adiabatic domain the conductive
//! contributions cancel in the global energy balance.
//!
//! # Boundary and time stepping
//!
//! Boundary faces carry zero flux (adiabatic). [`Self::stable_dt`] is the
//! explicit-Euler positivity bound
//! `Δt ≤ min_i (ρ c_p)_i / (Σ_faces k_f / h² + W_i)`.
//!
//! # Steady state and backward Euler
//!
//! [`Self::apply_steady`] is the symmetric operator
//! `K θ = −∇·(k ∇θ) + W θ` on excess temperature `θ = T − T_a`.
//! [`Self::apply_backward_euler`] is the mass-matrix form
//! `(C / Δt) θ + K θ` with `C = ρ c_p`. Both are symmetric when heat
//! capacities differ. Dividing each row by `C` destroys that symmetry, so a
//! conjugate-gradient solve must use this form and not the row-scaled one.
//! The steady equation does not contain `C`; heat capacity affects only the
//! transient.
//!
//! Flat vectors are x-major with `z` fastest: index `(i, j, k)` is
//! `(i · n_y + j) · n_z + k`.

use leto::Array3;
use thiserror::Error;

/// Failure to build or apply a [`HeterogeneousPennes`] operator.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum HeterogeneousPennesError {
    /// Coefficient fields do not share one shape.
    #[error("coefficient fields differ in shape")]
    ShapeMismatch,
    /// A coefficient is non-finite or outside its physical range.
    #[error("invalid {field} {value} at {index:?}")]
    InvalidCoefficient {
        /// Name of the offending field.
        field: &'static str,
        /// Voxel index of the first offending value.
        index: [usize; 3],
        /// The offending value.
        value: f64,
    },
    /// Grid spacing is not finite and positive.
    #[error("spacing must be finite and positive")]
    InvalidSpacing,
    /// Time step is not finite and positive.
    #[error("time step must be finite and positive")]
    InvalidTimeStep,
    /// A flat buffer does not match the voxel count.
    #[error("buffer length {actual} does not match the {expected} voxels")]
    BufferLength {
        /// Length the operator requires.
        expected: usize,
        /// Length the caller passed.
        actual: usize,
    },
    /// A temperature or source field does not match the coefficient shape.
    #[error("field shape {actual:?} does not match the operator shape {expected:?}")]
    FieldShape {
        /// Operator shape `[nx, ny, nz]`.
        expected: [usize; 3],
        /// Shape the caller passed.
        actual: [usize; 3],
    },
}

/// Harmonic mean of two conductivities: the series conductance of two half-cells.
///
/// `k_f = 2 k_a k_b / (k_a + k_b)` [W/(m·K)]. The mean is symmetric in its
/// arguments, which is what makes the discrete flux operator symmetric.
#[must_use]
pub fn harmonic_face_conductivity(left: f64, right: f64) -> f64 {
    2.0 * left * right / (left + right)
}

/// Per-voxel Pennes coefficients and the conservative flux stencil.
#[derive(Debug, Clone)]
pub struct HeterogeneousPennes {
    rho_cp: Array3<f64>,
    conductivity: Array3<f64>,
    perfusion: Array3<f64>,
    arterial: f64,
    spacing: [f64; 3],
}

impl HeterogeneousPennes {
    /// Build from fields.
    ///
    /// `rho_cp > 0`, `conductivity > 0`, `perfusion ≥ 0`, all finite.
    /// `arterial` must be finite. `spacing` must be finite and positive.
    ///
    /// # Errors
    ///
    /// Shape mismatch, non-positive spacing, a non-finite arterial
    /// temperature, or an unphysical coefficient.
    pub fn new(
        rho_cp: Array3<f64>,
        conductivity: Array3<f64>,
        perfusion: Array3<f64>,
        arterial: f64,
        spacing: [f64; 3],
    ) -> Result<Self, HeterogeneousPennesError> {
        if rho_cp.shape() != conductivity.shape() || conductivity.shape() != perfusion.shape() {
            return Err(HeterogeneousPennesError::ShapeMismatch);
        }
        if !arterial.is_finite() || spacing.iter().any(|h| !(h.is_finite() && *h > 0.0)) {
            return Err(if arterial.is_finite() {
                HeterogeneousPennesError::InvalidSpacing
            } else {
                HeterogeneousPennesError::InvalidCoefficient {
                    field: "arterial",
                    index: [0, 0, 0],
                    value: arterial,
                }
            });
        }
        let [nx, ny, nz] = shape_of(&rho_cp);
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    validate_voxel(
                        rho_cp[[i, j, k]],
                        conductivity[[i, j, k]],
                        perfusion[[i, j, k]],
                        [i, j, k],
                    )?;
                }
            }
        }
        Ok(Self {
            rho_cp,
            conductivity,
            perfusion,
            arterial,
            spacing,
        })
    }

    /// Allocate a placeholder of `shape` filled with unit heat capacity and
    /// conductivity and zero perfusion, then ready for [`Self::assign_coefficients`].
    ///
    /// # Errors
    ///
    /// Non-finite arterial temperature or non-positive spacing. `shape` must
    /// already be a legal grid; this constructor does not reallocate later.
    pub fn allocate(
        shape: [usize; 3],
        arterial: f64,
        spacing: [f64; 3],
    ) -> Result<Self, HeterogeneousPennesError> {
        Self::new(
            Array3::from_elem(shape, 1.0),
            Array3::from_elem(shape, 1.0),
            Array3::zeros(shape),
            arterial,
            spacing,
        )
    }

    /// Replace every voxel's `(ρ c_p, k, W)` in place.
    ///
    /// The callback returns `(rho_cp, conductivity, perfusion)`. On failure
    /// the fields already written in this call are left as updated and the
    /// remaining voxels keep their previous values; callers that cannot
    /// tolerate a partial write should drop the operator.
    ///
    /// # Errors
    ///
    /// The first unphysical coefficient.
    pub fn assign_coefficients<F>(
        &mut self,
        mut coefficients: F,
    ) -> Result<(), HeterogeneousPennesError>
    where
        F: FnMut(usize, usize, usize) -> (f64, f64, f64),
    {
        let [nx, ny, nz] = self.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let (rho_cp, conductivity, perfusion) = coefficients(i, j, k);
                    validate_voxel(rho_cp, conductivity, perfusion, [i, j, k])?;
                    self.rho_cp[[i, j, k]] = rho_cp;
                    self.conductivity[[i, j, k]] = conductivity;
                    self.perfusion[[i, j, k]] = perfusion;
                }
            }
        }
        Ok(())
    }

    /// Grid shape `[nx, ny, nz]`.
    #[must_use]
    pub fn shape(&self) -> [usize; 3] {
        shape_of(&self.conductivity)
    }

    /// Voxel edge lengths `[dx, dy, dz]` in metres.
    #[must_use]
    pub fn spacing(&self) -> [f64; 3] {
        self.spacing
    }

    /// Arterial (baseline) temperature, in the same unit as `T`.
    #[must_use]
    pub fn arterial(&self) -> f64 {
        self.arterial
    }

    /// Volumetric heat capacity `ρ c_p` [J/(m³·K)].
    #[must_use]
    pub fn volumetric_heat_capacity(&self) -> &Array3<f64> {
        &self.rho_cp
    }

    /// Perfusion coefficient `W` [W/(m³·K)].
    #[must_use]
    pub fn perfusion(&self) -> &Array3<f64> {
        &self.perfusion
    }

    /// Conductivity `k` [W/(m·K)].
    #[must_use]
    pub fn conductivity(&self) -> &Array3<f64> {
        &self.conductivity
    }

    /// Replace the arterial temperature and the voxel spacing.
    ///
    /// Coefficients are left unchanged. Callers that resample `k`, `ρ c_p`,
    /// and `W` do that separately. Spacing is part of the face weights
    /// `k_f / h²`, so a same-shaped grid with a new `h` must come through here
    /// before the next step.
    ///
    /// # Errors
    ///
    /// Non-finite arterial temperature, or a spacing component that is not
    /// finite and positive.
    pub fn set_geometry(
        &mut self,
        arterial: f64,
        spacing: [f64; 3],
    ) -> Result<(), HeterogeneousPennesError> {
        if !arterial.is_finite() {
            return Err(HeterogeneousPennesError::InvalidCoefficient {
                field: "arterial",
                index: [0, 0, 0],
                value: arterial,
            });
        }
        if spacing.iter().any(|h| !(h.is_finite() && *h > 0.0)) {
            return Err(HeterogeneousPennesError::InvalidSpacing);
        }
        self.arterial = arterial;
        self.spacing = spacing;
        Ok(())
    }

    /// Sufficient explicit-Euler monotonicity bound, in seconds.
    ///
    /// `Δt ≤ min_i (ρ c_p)_i / (Σ_faces k_f / h² + W_i)`. At this value every
    /// forward-Euler weight is non-negative, so the step obeys a discrete
    /// maximum principle. It is not the spectral stability limit: a larger
    /// step can still be bounded in a norm while creating a new extremum.
    ///
    /// Returns [`f64::INFINITY`] when every voxel has `W = 0` and no neighbour
    /// (a single-cell domain): the explicit step is then an identity.
    #[must_use]
    pub fn stable_dt(&self) -> f64 {
        let [nx, ny, nz] = self.shape();
        let mut dt = f64::INFINITY;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let stiffness = self.stiffness_diagonal(i, j, k);
                    if stiffness > 0.0 {
                        dt = dt.min(self.rho_cp[[i, j, k]] / stiffness);
                    }
                }
            }
        }
        dt
    }

    /// Advance `temperature` by one explicit Euler step.
    ///
    /// `volumetric_source` is `Q` [W/m³]. `scratch` must match `temperature`;
    /// it is swapped with `temperature` and therefore holds the previous field
    /// on return.
    ///
    /// # Errors
    ///
    /// Non-positive `dt`, or a field whose shape is not the operator shape.
    pub fn step(
        &self,
        temperature: &mut Array3<f64>,
        volumetric_source: &Array3<f64>,
        dt: f64,
        scratch: &mut Array3<f64>,
    ) -> Result<(), HeterogeneousPennesError> {
        self.ensure_field(volumetric_source)?;
        self.step_with_rate(temperature, dt, scratch, |i, j, k, rho_cp| {
            volumetric_source[[i, j, k]] / rho_cp
        })
    }

    /// Explicit Euler step whose external source is already a temperature rate [K/s].
    ///
    /// The callback receives the voxel's volumetric heat capacity and returns
    /// the external contribution to `∂T/∂t`. The conductive and perfusion
    /// terms are still divided by `ρ c_p` inside the operator. This is the
    /// entry the public solver uses: its historical source argument is K/s,
    /// not W/m³.
    ///
    /// # Errors
    ///
    /// Non-positive `dt`, or a temperature field whose shape is not the operator shape.
    pub fn step_with_rate<S>(
        &self,
        temperature: &mut Array3<f64>,
        dt: f64,
        scratch: &mut Array3<f64>,
        mut rate: S,
    ) -> Result<(), HeterogeneousPennesError>
    where
        S: FnMut(usize, usize, usize, f64) -> f64,
    {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(HeterogeneousPennesError::InvalidTimeStep);
        }
        self.ensure_field(temperature)?;
        self.ensure_field(scratch)?;
        let [nx, ny, nz] = self.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let center = temperature[[i, j, k]];
                    let rho_cp = self.rho_cp[[i, j, k]];
                    let conduction = self.conduction(temperature, i, j, k);
                    let perfusion = self.perfusion[[i, j, k]] * (center - self.arterial);
                    let external = rate(i, j, k, rho_cp);
                    scratch[[i, j, k]] =
                        center + dt * (conduction - perfusion) / rho_cp + dt * external;
                }
            }
        }
        std::mem::swap(temperature, scratch);
        Ok(())
    }

    /// Apply `K θ = −∇·(k ∇θ) + W θ` into `out`.
    ///
    /// `K` is symmetric positive semi-definite. It is positive definite when
    /// at least one voxel has `W > 0` (the adiabatic conduction block alone
    /// has a constant null space).
    ///
    /// # Errors
    ///
    /// `theta` or `out` does not have one entry per voxel.
    pub fn apply_steady(
        &self,
        theta: &[f64],
        out: &mut [f64],
    ) -> Result<(), HeterogeneousPennesError> {
        self.ensure_buffer(theta)?;
        self.ensure_buffer(out)?;
        let [nx, ny, nz] = self.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let center = flat_index(ny, nz, i, j, k);
                    let conductivity = self.conductivity[[i, j, k]];
                    let theta_c = theta[center];
                    let mut acc = self.perfusion[[i, j, k]] * theta_c;
                    for_each_neighbour(self.shape(), self.spacing, i, j, k, |ni, nj, nk, h| {
                        let face = harmonic_face_conductivity(
                            conductivity,
                            self.conductivity[[ni, nj, nk]],
                        );
                        let neighbour = flat_index(ny, nz, ni, nj, nk);
                        acc += face * (theta_c - theta[neighbour]) / (h * h);
                    });
                    out[center] = acc;
                }
            }
        }
        Ok(())
    }

    /// Diagonal of [`Self::apply_steady`], in the same flat layout.
    #[must_use]
    pub fn steady_diagonal(&self) -> Vec<f64> {
        let [nx, ny, nz] = self.shape();
        let mut diagonal = Vec::with_capacity(nx * ny * nz);
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    diagonal.push(self.stiffness_diagonal(i, j, k));
                }
            }
        }
        diagonal
    }

    /// Apply the backward-Euler operator `(C / Δt) θ + K θ`.
    ///
    /// `C` is the diagonal of volumetric heat capacities. Adding `C / Δt`
    /// keeps the operator symmetric when those capacities differ. Row
    /// division by `C` does not: `(C⁻¹ K)_ij = K_ij / C_i`, which differs
    /// from `K_ji / C_j` wherever `C_i ≠ C_j` and a face couples the voxels.
    ///
    /// # Errors
    ///
    /// Non-positive `dt`, or a buffer whose length is not the voxel count.
    pub fn apply_backward_euler(
        &self,
        theta: &[f64],
        out: &mut [f64],
        dt: f64,
    ) -> Result<(), HeterogeneousPennesError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(HeterogeneousPennesError::InvalidTimeStep);
        }
        self.apply_steady(theta, out)?;
        let [nx, ny, nz] = self.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let index = flat_index(ny, nz, i, j, k);
                    out[index] += self.rho_cp[[i, j, k]] / dt * theta[index];
                }
            }
        }
        Ok(())
    }

    /// Diagonal of [`Self::apply_backward_euler`].
    ///
    /// # Errors
    ///
    /// Non-positive `dt`.
    pub fn backward_euler_diagonal(&self, dt: f64) -> Result<Vec<f64>, HeterogeneousPennesError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(HeterogeneousPennesError::InvalidTimeStep);
        }
        let [nx, ny, nz] = self.shape();
        let mut diagonal = Vec::with_capacity(nx * ny * nz);
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    diagonal.push(self.rho_cp[[i, j, k]] / dt + self.stiffness_diagonal(i, j, k));
                }
            }
        }
        Ok(diagonal)
    }

    /// Pack `θ = T − T_a` in the flat layout.
    ///
    /// # Errors
    ///
    /// The temperature field or `out` does not match the operator.
    pub fn pack_excess(
        &self,
        temperature: &Array3<f64>,
        out: &mut [f64],
    ) -> Result<(), HeterogeneousPennesError> {
        self.ensure_field(temperature)?;
        self.ensure_buffer(out)?;
        let [nx, ny, nz] = self.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    out[flat_index(ny, nz, i, j, k)] = temperature[[i, j, k]] - self.arterial;
                }
            }
        }
        Ok(())
    }

    /// Write `T = T_a + θ` back into `temperature`.
    ///
    /// # Errors
    ///
    /// The temperature field or `theta` does not match the operator.
    pub fn unpack_temperature(
        &self,
        theta: &[f64],
        temperature: &mut Array3<f64>,
    ) -> Result<(), HeterogeneousPennesError> {
        self.ensure_buffer(theta)?;
        self.ensure_field(temperature)?;
        let [nx, ny, nz] = self.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    temperature[[i, j, k]] = self.arterial + theta[flat_index(ny, nz, i, j, k)];
                }
            }
        }
        Ok(())
    }

    /// Right-hand side `(C / Δt) θ^n + Q` of one backward-Euler step.
    ///
    /// The callback receives `ρ c_p` and returns the volumetric source `Q` [W/m³].
    ///
    /// # Errors
    ///
    /// Non-positive `dt`, or a buffer / temperature shape mismatch.
    pub fn write_backward_euler_rhs<S>(
        &self,
        temperature: &Array3<f64>,
        dt: f64,
        out: &mut [f64],
        mut volumetric_source: S,
    ) -> Result<(), HeterogeneousPennesError>
    where
        S: FnMut(usize, usize, usize, f64) -> f64,
    {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(HeterogeneousPennesError::InvalidTimeStep);
        }
        self.ensure_field(temperature)?;
        self.ensure_buffer(out)?;
        let [nx, ny, nz] = self.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let rho_cp = self.rho_cp[[i, j, k]];
                    let theta = temperature[[i, j, k]] - self.arterial;
                    let source = volumetric_source(i, j, k, rho_cp);
                    out[flat_index(ny, nz, i, j, k)] = rho_cp / dt * theta + source;
                }
            }
        }
        Ok(())
    }

    /// Right-hand side `Q` of the steady problem `K θ = Q`.
    ///
    /// The callback receives `ρ c_p` and returns `Q` [W/m³]. Heat capacity
    /// does not enter the steady operator; it is passed so a caller that
    /// stores sources as K/s can recover `Q = (K/s) · ρ c_p` without a
    /// second copy of the field.
    ///
    /// # Errors
    ///
    /// `out` does not have one entry per voxel.
    pub fn write_steady_rhs<S>(
        &self,
        out: &mut [f64],
        mut volumetric_source: S,
    ) -> Result<(), HeterogeneousPennesError>
    where
        S: FnMut(usize, usize, usize, f64) -> f64,
    {
        self.ensure_buffer(out)?;
        let [nx, ny, nz] = self.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let rho_cp = self.rho_cp[[i, j, k]];
                    out[flat_index(ny, nz, i, j, k)] = volumetric_source(i, j, k, rho_cp);
                }
            }
        }
        Ok(())
    }

    /// Thermal energy relative to arterial temperature, `Σ (ρ c_p) (T − T_a) ΔV` [J].
    ///
    /// # Errors
    ///
    /// `temperature` does not match the operator shape.
    pub fn energy(&self, temperature: &Array3<f64>) -> Result<f64, HeterogeneousPennesError> {
        self.integrate(temperature, |rho_cp, _perfusion, theta| rho_cp * theta)
    }

    /// Perfusion sink `Σ W (T − T_a) ΔV` [W], evaluated at `temperature`.
    ///
    /// Positive when the tissue is warmer than arterial blood. Voxels with
    /// `W = 0` (CSF, water, bone) contribute nothing.
    ///
    /// # Errors
    ///
    /// `temperature` does not match the operator shape.
    pub fn perfusion_sink_power(
        &self,
        temperature: &Array3<f64>,
    ) -> Result<f64, HeterogeneousPennesError> {
        self.integrate(temperature, |_rho_cp, perfusion, theta| perfusion * theta)
    }

    /// Voxel count `nx · ny · nz`.
    #[must_use]
    pub fn len(&self) -> usize {
        let [nx, ny, nz] = self.shape();
        nx * ny * nz
    }

    /// `true` when a grid axis has length zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Net conductive power density [W/m³] into voxel `(i, j, k)`.
    fn conduction(&self, temperature: &Array3<f64>, i: usize, j: usize, k: usize) -> f64 {
        let center = temperature[[i, j, k]];
        let conductivity = self.conductivity[[i, j, k]];
        let mut acc = 0.0;
        for_each_neighbour(self.shape(), self.spacing, i, j, k, |ni, nj, nk, h| {
            let face = harmonic_face_conductivity(conductivity, self.conductivity[[ni, nj, nk]]);
            acc += face * (temperature[[ni, nj, nk]] - center) / (h * h);
        });
        acc
    }

    fn stiffness_diagonal(&self, i: usize, j: usize, k: usize) -> f64 {
        let conductivity = self.conductivity[[i, j, k]];
        let mut sum = self.perfusion[[i, j, k]];
        for_each_neighbour(self.shape(), self.spacing, i, j, k, |ni, nj, nk, h| {
            sum +=
                harmonic_face_conductivity(conductivity, self.conductivity[[ni, nj, nk]]) / (h * h);
        });
        sum
    }

    fn integrate(
        &self,
        temperature: &Array3<f64>,
        mut term: impl FnMut(f64, f64, f64) -> f64,
    ) -> Result<f64, HeterogeneousPennesError> {
        self.ensure_field(temperature)?;
        let dv = self.spacing[0] * self.spacing[1] * self.spacing[2];
        let [nx, ny, nz] = self.shape();
        let mut total = 0.0;
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let theta = temperature[[i, j, k]] - self.arterial;
                    total += term(self.rho_cp[[i, j, k]], self.perfusion[[i, j, k]], theta) * dv;
                }
            }
        }
        Ok(total)
    }

    fn ensure_field(&self, field: &Array3<f64>) -> Result<(), HeterogeneousPennesError> {
        let actual = shape_of(field);
        let expected = self.shape();
        if actual != expected {
            return Err(HeterogeneousPennesError::FieldShape { expected, actual });
        }
        Ok(())
    }

    fn ensure_buffer(&self, buffer: &[f64]) -> Result<(), HeterogeneousPennesError> {
        let expected = self.len();
        if buffer.len() != expected {
            return Err(HeterogeneousPennesError::BufferLength {
                expected,
                actual: buffer.len(),
            });
        }
        Ok(())
    }
}

fn shape_of(field: &Array3<f64>) -> [usize; 3] {
    let [nx, ny, nz] = field.shape();
    [nx, ny, nz]
}

fn validate_voxel(
    rho_cp: f64,
    conductivity: f64,
    perfusion: f64,
    index: [usize; 3],
) -> Result<(), HeterogeneousPennesError> {
    if !(rho_cp.is_finite() && rho_cp > 0.0) {
        return Err(HeterogeneousPennesError::InvalidCoefficient {
            field: "rho_cp",
            index,
            value: rho_cp,
        });
    }
    if !(conductivity.is_finite() && conductivity > 0.0) {
        return Err(HeterogeneousPennesError::InvalidCoefficient {
            field: "conductivity",
            index,
            value: conductivity,
        });
    }
    if !(perfusion.is_finite() && perfusion >= 0.0) {
        return Err(HeterogeneousPennesError::InvalidCoefficient {
            field: "perfusion",
            index,
            value: perfusion,
        });
    }
    Ok(())
}

fn for_each_neighbour(
    shape: [usize; 3],
    spacing: [f64; 3],
    i: usize,
    j: usize,
    k: usize,
    mut visit: impl FnMut(usize, usize, usize, f64),
) {
    let [nx, ny, nz] = shape;
    let [hx, hy, hz] = spacing;
    if i > 0 {
        visit(i - 1, j, k, hx);
    }
    if i + 1 < nx {
        visit(i + 1, j, k, hx);
    }
    if j > 0 {
        visit(i, j - 1, k, hy);
    }
    if j + 1 < ny {
        visit(i, j + 1, k, hy);
    }
    if k > 0 {
        visit(i, j, k - 1, hz);
    }
    if k + 1 < nz {
        visit(i, j, k + 1, hz);
    }
}

fn flat_index(ny: usize, nz: usize, i: usize, j: usize, k: usize) -> usize {
    (i * ny + j) * nz + k
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(
        values: impl Fn(usize) -> (f64, f64, f64),
        n: usize,
        spacing: f64,
        arterial: f64,
    ) -> HeterogeneousPennes {
        let mut rho_cp = Array3::zeros([n, 1, 1]);
        let mut conductivity = Array3::zeros([n, 1, 1]);
        let mut perfusion = Array3::zeros([n, 1, 1]);
        for i in 0..n {
            let (heat, k_value, w_value) = values(i);
            rho_cp[[i, 0, 0]] = heat;
            conductivity[[i, 0, 0]] = k_value;
            perfusion[[i, 0, 0]] = w_value;
        }
        HeterogeneousPennes::new(
            rho_cp,
            conductivity,
            perfusion,
            arterial,
            [spacing, spacing, spacing],
        )
        .expect("synthetic line coefficients are physical")
    }

    /// Stored-energy change equals sources minus the perfusion sink.
    ///
    /// The boundary contribution is zero because every boundary face is
    /// adiabatic. A conductivity jump and a block of `W = 0` (the CSF / water
    /// stand-in) sit inside the domain, so a non-conservative face would show
    /// up as a failure of this balance. The identity is the explicit-Euler
    /// one: the sink is evaluated at the temperature entering the step.
    #[test]
    fn energy_change_matches_source_minus_perfusion_sink() {
        let shape = [4, 3, 2];
        let spacing = 1.0e-3;
        let arterial = 310.0;
        let [nx, ny, nz] = shape;
        let mut rho_cp = Array3::zeros(shape);
        let mut conductivity = Array3::zeros(shape);
        let mut perfusion = Array3::zeros(shape);
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let checker = (i + j + k) % 2 == 0;
                    rho_cp[[i, j, k]] = if checker { 4.0e6 } else { 2.5e6 };
                    conductivity[[i, j, k]] = if checker { 0.57 } else { 0.32 };
                    // One octant is unperfused, the CSF / water stand-in.
                    perfusion[[i, j, k]] = if i < 2 { 0.0 } else { 2.0e4 };
                }
            }
        }
        let op = HeterogeneousPennes::new(
            rho_cp,
            conductivity,
            perfusion,
            arterial,
            [spacing, spacing, spacing],
        )
        .expect("synthetic cube is physical");
        let mut temperature = Array3::from_elem(shape, arterial);
        temperature[[1, 1, 0]] = arterial + 1.5;
        temperature[[3, 2, 1]] = arterial + 0.4;
        let mut source = Array3::zeros(shape);
        let source_density = 5.0e5;
        source[[0, 1, 1]] = source_density;
        let mut scratch = Array3::zeros(shape);
        let dt = 0.5 * op.stable_dt();
        let mut budget = 0.0;
        let mut source_scale = 0.0;
        let dv = spacing * spacing * spacing;
        let steps = 200;
        for _ in 0..steps {
            let sink = op
                .perfusion_sink_power(&temperature)
                .expect("temperature matches the operator");
            let source_power = source_density * dv;
            // Adiabatic faces: the physical boundary flux is identically zero.
            let boundary_power = 0.0;
            budget += dt * (source_power - sink - boundary_power);
            source_scale += dt * source_power.abs();
            op.step(&mut temperature, &source, dt, &mut scratch)
                .expect("explicit step accepts the synthetic source");
        }
        let energy = op
            .energy(&temperature)
            .expect("temperature matches the operator");
        let mut seeded = Array3::from_elem(shape, arterial);
        seeded[[1, 1, 0]] = arterial + 1.5;
        seeded[[3, 2, 1]] = arterial + 0.4;
        let initial = op.energy(&seeded).expect("seed field matches");
        let defect = (energy - initial - budget).abs();
        let relative = defect / source_scale;
        assert!(
            relative < 1.0e-10,
            "relative heat-balance defect {relative:.3e} (absolute {defect:.3e})"
        );
    }

    /// Piecewise-linear two-layer wall: flux is continuous and the interface
    /// temperature is the analytic series-conduction value.
    ///
    /// Heat `Q` enters the first cell and leaves through perfusion in the last
    /// cell. Interior cells are source-free and unperfused, so the exact
    /// discrete solution (and the exact continuum solution sampled at cell
    /// centres, with the interface on a face) is linear in each layer with
    /// slope `−q / k` and a harmonic-mean drop on the interface face.
    #[test]
    fn steady_two_layer_flux_and_interface_temperature_are_analytic() {
        let n = 32;
        let spacing = 1.0e-4;
        let mid = 16;
        let (k1, k2) = (0.57, 0.32);
        let arterial = 310.0;
        let source_density = 1.0e6;
        let sink = 1.0e7;
        let op = line(
            |i| {
                let heat = if i < mid { 4.1e6 } else { 2.5e6 };
                let conductivity = if i < mid { k1 } else { k2 };
                let perfusion = if i + 1 == n { sink } else { 0.0 };
                (heat, conductivity, perfusion)
            },
            n,
            spacing,
            arterial,
        );
        // Heat capacities differ across the interface on purpose. The steady
        // field does not depend on them; a row division by C would miss it.
        let flux = source_density * spacing;
        let analytic = |i: usize| -> f64 {
            let last = arterial + source_density / sink;
            if i >= mid {
                let faces = (n - 1 - i) as f64;
                last + faces * flux * spacing / k2
            } else {
                let faces_left = (mid - 1 - i) as f64;
                let faces_right = (n - 1 - mid) as f64;
                let face = harmonic_face_conductivity(k1, k2);
                last + faces_left * flux * spacing / k1
                    + flux * spacing / face
                    + faces_right * flux * spacing / k2
            }
        };
        let mut temperature = Array3::zeros([n, 1, 1]);
        for i in 0..n {
            temperature[[i, 0, 0]] = analytic(i);
        }
        let interface = {
            let left = analytic(mid - 1);
            let right = analytic(mid);
            let from_left = left - (flux / k1) * (spacing / 2.0);
            let from_right = right + (flux / k2) * (spacing / 2.0);
            assert!(
                (from_left - from_right).abs() < 1.0e-12,
                "interface reconstructions differ: {from_left} vs {from_right}"
            );
            from_left
        };

        let mut theta = vec![0.0; n];
        let mut image = vec![0.0; n];
        op.pack_excess(&temperature, &mut theta)
            .expect("analytic field matches");
        op.apply_steady(&theta, &mut image)
            .expect("steady operator accepts the packed field");
        for i in 0..n {
            let expected = if i == 0 { source_density } else { 0.0 };
            let residual = (image[i] - expected).abs();
            let scale = source_density.max(image[i].abs());
            assert!(
                residual <= 1.0e-9 * scale,
                "steady residual at {i} is {residual:.3e} (image {}, expected {expected})",
                image[i]
            );
        }

        let mut source = Array3::zeros([n, 1, 1]);
        source[[0, 0, 0]] = source_density;
        let mut scratch = Array3::zeros([n, 1, 1]);
        let dt = 0.5 * op.stable_dt();
        op.step(&mut temperature, &source, dt, &mut scratch)
            .expect("explicit step on the analytic field");
        let mut max_drift = 0.0_f64;
        for i in 0..n {
            max_drift = max_drift.max((temperature[[i, 0, 0]] - analytic(i)).abs());
        }
        assert!(
            max_drift < 1.0e-9,
            "analytic field drifted by {max_drift:.3e} in one explicit step"
        );

        let numeric_interface = temperature[[mid - 1, 0, 0]] - (flux / k1) * (spacing / 2.0);
        let interface_error = (numeric_interface - interface).abs();
        assert!(
            interface_error < 1.0e-9,
            "interface temperature error {interface_error:.3e} (numeric {numeric_interface}, analytic {interface})"
        );
        let face = harmonic_face_conductivity(k1, k2);
        let numeric_flux =
            -face * (temperature[[mid, 0, 0]] - temperature[[mid - 1, 0, 0]]) / spacing;
        let flux_error = (numeric_flux / flux - 1.0).abs();
        assert!(
            flux_error < 1.0e-12,
            "interface flux relative error {flux_error:.3e} (flux {numeric_flux}, expected {flux})"
        );
    }

    /// Uniform coefficients reduce the flux stencil to `k ∇²T` on interior nodes,
    /// which is the conduction term of [`super::PennesBioheat`] at second order.
    #[test]
    fn uniform_medium_matches_scalar_laplacian_update() {
        let n = 9;
        let spacing = 1.0e-3;
        let rho_cp = 3.6e6;
        let conductivity = 0.5;
        let perfusion = 1.2e4;
        let arterial = 310.0;
        let op = line(|_| (rho_cp, conductivity, perfusion), n, spacing, arterial);
        let mut temperature = Array3::zeros([n, 1, 1]);
        for i in 0..n {
            let x = i as f64 - 4.0;
            temperature[[i, 0, 0]] = arterial + 0.2 * x + 0.05 * x * x;
        }
        let mut source = Array3::zeros([n, 1, 1]);
        source[[4, 0, 0]] = 2.0e4;
        let initial = temperature.clone();
        let mut scratch = temperature.clone();
        let dt = 1.0e-2;
        op.step(&mut temperature, &source, dt, &mut scratch)
            .expect("uniform explicit step");
        for i in 1..n - 1 {
            let lap = (initial[[i + 1, 0, 0]] - 2.0 * initial[[i, 0, 0]] + initial[[i - 1, 0, 0]])
                / (spacing * spacing);
            let center = initial[[i, 0, 0]];
            let rate =
                (conductivity * lap - perfusion * (center - arterial) + source[[i, 0, 0]]) / rho_cp;
            let expected = center + dt * rate;
            let error = (temperature[[i, 0, 0]] - expected).abs();
            assert!(
                error < 1.0e-12,
                "interior voxel {i} differs from α∇²T by {error:.3e}"
            );
        }
    }

    /// The backward-Euler mass-matrix operator stays symmetric when `ρ c_p` jumps.
    ///
    /// Row division by `ρ c_p` is the formulation that does not.
    #[test]
    fn backward_euler_is_symmetric_for_unequal_heat_capacity() {
        let shape = [2, 2, 2];
        let mut rho_cp = Array3::zeros(shape);
        let mut conductivity = Array3::zeros(shape);
        let mut perfusion = Array3::from_elem(shape, 1.0e3);
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let hot = i + j + k;
                    rho_cp[[i, j, k]] = if hot % 2 == 0 { 1.0e6 } else { 4.0e6 };
                    conductivity[[i, j, k]] = if i == 0 { 0.40 } else { 0.80 };
                    if i == 0 && j == 0 && k == 0 {
                        perfusion[[i, j, k]] = 0.0;
                    }
                }
            }
        }
        let op = HeterogeneousPennes::new(
            rho_cp,
            conductivity,
            perfusion,
            310.0,
            [1.0e-3, 1.0e-3, 1.0e-3],
        )
        .expect("synthetic cube is physical");
        let dt = 0.02;
        let n = op.len();
        let mut columns = vec![vec![0.0; n]; n];
        let mut scaled = vec![vec![0.0; n]; n];
        for column in 0..n {
            let mut basis = vec![0.0; n];
            basis[column] = 1.0;
            op.apply_backward_euler(&basis, &mut columns[column], dt)
                .expect("mass-matrix apply");
            for row in 0..n {
                let heat = op.volumetric_heat_capacity()[[row / 4, (row / 2) % 2, row % 2]];
                // Flat layout is x-major, z fastest, ny = nz = 2:
                // index = ((i * ny) + j) * nz + k = 4*i + 2*j + k.
                let (i, j, k) = (row / 4, (row / 2) % 2, row % 2);
                debug_assert_eq!(flat_index(2, 2, i, j, k), row);
                scaled[column][row] = columns[column][row] / heat;
            }
        }
        let mut symmetric_gap = 0.0_f64;
        let mut scaled_gap = 0.0_f64;
        for row in 0..n {
            for column in 0..n {
                symmetric_gap =
                    symmetric_gap.max((columns[column][row] - columns[row][column]).abs());
                scaled_gap = scaled_gap.max((scaled[column][row] - scaled[row][column]).abs());
            }
        }
        assert!(
            symmetric_gap == 0.0,
            "mass-matrix asymmetry {symmetric_gap:.3e}"
        );
        assert!(
            scaled_gap > 1.0e-3,
            "row division by unequal C should be nonsymmetric, gap {scaled_gap:.3e}"
        );
    }

    /// A line source in a uniformly perfused medium converges to the Green
    /// function `T = Q' / (2 m k) exp(−m |x|)` at second order.
    ///
    /// Coefficients are synthetic. Nothing here is a scan or a patient.
    #[test]
    fn perfused_green_function_converges_at_second_order() {
        let conductivity: f64 = 0.5;
        let perfusion: f64 = 4.0e4;
        let decay = (perfusion / conductivity).sqrt();
        let line_source = 1.0e3;
        let mut errors = Vec::new();
        for spacing in [2.0e-4, 1.0e-4, 5.0e-5] {
            let n = ((0.06 / spacing) as usize) | 1;
            let center = n / 2;
            let op = line(|_| (1.0, conductivity, perfusion), n, spacing, 0.0);
            // The helper uses one spacing on every axis. Stretch the unused
            // axes to 1 m by rebuilding; ny = nz = 1 so they have no faces.
            let op = HeterogeneousPennes::new(
                op.volumetric_heat_capacity().clone(),
                op.conductivity().clone(),
                op.perfusion().clone(),
                0.0,
                [spacing, 1.0, 1.0],
            )
            .expect("rebuilt line");
            let mut source = Array3::zeros([n, 1, 1]);
            source[[center, 0, 0]] = line_source / spacing;
            let steps = (12.0 / perfusion / (0.95 * op.stable_dt())) as usize;
            let mut temperature = Array3::zeros([n, 1, 1]);
            let mut scratch = Array3::zeros([n, 1, 1]);
            let dt = 0.95 * op.stable_dt();
            for _ in 0..steps {
                op.step(&mut temperature, &source, dt, &mut scratch)
                    .expect("green-function march");
            }
            let x = 2.0e-3;
            let index = center + (x / spacing).round() as usize;
            let exact = line_source / (2.0 * decay * conductivity) * (-decay * x).exp();
            errors.push((temperature[[index, 0, 0]] / exact - 1.0).abs());
        }
        let order = (errors[1] / errors[2]).log2();
        assert!(
            errors[2] < 1.0e-4 && order > 1.8,
            "relative errors {errors:?}, observed order {order:.3}"
        );
    }
}
