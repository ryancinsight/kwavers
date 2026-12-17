//! Field-consuming Gor'kov evaluation: potential, 3D force, trap
//! equilibria and trap stiffness from a simulated acoustic field.
//!
//! # Why this module exists
//!
//! The Gor'kov potential itself has long existed in this crate as
//! scalar helpers ([`gorkov_potential`],
//! [`gorkov_radiation_force_1d`]): the caller supplies pre-computed
//! `⟨p²⟩`, `⟨v²⟩` and their 1D gradients as bare `f64` values. Nothing
//! consumed a simulated field, so the standard question of the
//! acoustic-tweezers literature — *what force does this computed field
//! exert on a small particle, and where is the trap stable?* — could
//! not be answered from a kwavers simulation without hand-rolling the
//! field reductions outside the library (kwavers #1714; the Dec 2026
//! steered-vortex audit had to do exactly that, audit-only).
//!
//! [`GorkovField`] is the field-consuming counterpart, placed beside
//! [`VolumetricArfField`](super::VolumetricArfField), the module's
//! other field-consuming evaluation. It takes the time-averaged
//! mean-square fields `⟨p²⟩(x)` and `⟨v²⟩(x) = ⟨|v|²⟩(x)` on the
//! solver grid — or, equivalently, single-frequency phasors, from
//! which `⟨p²⟩ = |P|²/2` and `⟨v²⟩ = Σᵢ|Vᵢ|²/2` — and evaluates
//!
//! ```text
//! U(x)  = (2πa³/3)·[ f₁·⟨p²⟩/(ρc²) − (3/2)·f₂·ρ·⟨v²⟩ ]     [J]
//! F(x)  = −∇U(x)                                            [N]
//! ```
//!
//! pointwise through the scalar [`gorkov_potential`], so the field
//! evaluation and the scalar helper can never drift apart. The force
//! is the second-order central difference of `U` (second-order
//! one-sided stencils on the boundary), the codebase's standard
//! discrete gradient. Trap equilibria are the local minima of `U`,
//! refined by parabolic interpolation per axis; the stiffness tensor
//! at an equilibrium is `K = ∇∇U = −∇F`, and an equilibrium is a
//! stable trap iff `K` is positive definite.
//!
//! # Validity regime — read before use
//!
//! Gor'kov's potential is the monopole+dipole truncation of the
//! scattering problem: it requires the **Rayleigh regime**
//! `ka = 2πa/λ ≪ 1`. The guard in [`regime`] classifies an operating
//! point and the checked constructor refuses `ka ≥ 1`, where higher
//! multipoles are unambiguously part of the force. The flagship
//! experimental vortex trap (Ghanem et al. 2020: a 3 mm sphere at
//! 1 MHz, `ka ≈ 6.3`) is far outside this module's regime — the
//! correct model there is the partial-wave / beam-shape-coefficient
//! force of Sapozhnikov & Bailey (2013), tracked separately as
//! kwavers #1716. This module deliberately does not extrapolate to
//! it.
//!
//! # References
//!
//! - Gor'kov, L.P. (1962). On the forces acting on a small particle
//!   in an acoustical field in an ideal fluid. *Sov. Phys. Dokl.* 6,
//!   773–775.
//! - Yosioka, K. & Kawasima, Y. (1955). Acoustic radiation pressure
//!   on a compressible sphere. *Acustica* 5, 167–173.
//! - Bruus, H. (2012). Acoustofluidics 7: The acoustic radiation
//!   force on small particles. *Lab Chip* 12, 1014–1021 (standing-wave
//!   force `F = 4πΦ·k·a³·E_ac·sin(2kx)`, `Φ = f₁/3 + f₂/2`).
//! - Sapozhnikov, O.A. & Bailey, M.R. (2013). Radiation forces
//!   exerted on arbitrary elastic spheres by focused beams. *J.
//!   Acoust. Soc. Am.* 133, 661–676 (the finite-`ka` model this
//!   module does **not** implement).

pub mod regime;

mod equilibria;
mod numerics;

pub use equilibria::TrapEquilibrium;
use numerics::gradient_negated;

use aequitas::systems::si::quantities::{Dimensionless, Length, MassDensity, Velocity};
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_math::fft::Complex64;
use leto::Array3;

use crate::analytical::sonogenetics::{
    acoustic_dipole_contrast, acoustic_monopole_contrast, gorkov_potential,
};

/// The particle whose radiation force is evaluated: a sphere of
/// radius `a` characterised by its density and compressibility
/// relative to the surrounding medium (the ratios the Gor'kov
/// contrast factors are functions of).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GorkovParticle {
    radius: Length,
    density_ratio: Dimensionless,
    compressibility_ratio: Dimensionless,
}

impl GorkovParticle {
    /// Construct from the radius and the two contrast ratios
    /// `ρ̃ = ρ_particle/ρ_medium`, `κ̃ = κ_particle/κ_medium`.
    ///
    /// # Errors
    /// [`KwaversError::Validation`] unless the radius is positive and
    /// finite and both ratios are positive and finite.
    pub fn new(
        radius: Length,
        density_ratio: Dimensionless,
        compressibility_ratio: Dimensionless,
    ) -> KwaversResult<Self> {
        let a = radius.into_base();
        if !a.is_finite() || a <= 0.0 {
            return Err(invalid(
                "radius",
                a,
                "particle radius must be positive and finite",
            ));
        }
        let density_ratio_value = density_ratio.into_base();
        if !density_ratio_value.is_finite() || density_ratio_value <= 0.0 {
            return Err(invalid(
                "density_ratio",
                density_ratio_value,
                "density ratio must be positive and finite",
            ));
        }
        let compressibility_ratio_value = compressibility_ratio.into_base();
        if !compressibility_ratio_value.is_finite() || compressibility_ratio_value < 0.0 {
            return Err(invalid(
                "compressibility_ratio",
                compressibility_ratio_value,
                "compressibility ratio must be non-negative and finite (0 is the incompressible limit)",
            ));
        }
        Ok(Self {
            radius,
            density_ratio,
            compressibility_ratio,
        })
    }

    /// Construct from typed densities: the density ratio is formed
    /// from `particle_density / medium_density`; the compressibility
    /// ratio (dimensionless) is given directly.
    ///
    /// # Errors
    /// As [`GorkovParticle::new`], and unless both densities are
    /// positive and finite.
    pub fn from_densities(
        radius: Length,
        particle_density: MassDensity,
        medium_density: MassDensity,
        compressibility_ratio: Dimensionless,
    ) -> KwaversResult<Self> {
        let rho_m = medium_density.into_base();
        if !rho_m.is_finite() || rho_m <= 0.0 {
            return Err(invalid(
                "medium_density",
                rho_m,
                "medium density must be positive and finite",
            ));
        }
        Self::new(
            radius,
            Dimensionless::from_base(particle_density.into_base() / rho_m),
            compressibility_ratio,
        )
    }

    /// Sphere radius.
    #[must_use]
    pub fn radius(&self) -> Length {
        self.radius
    }

    /// Density ratio `ρ̃ = ρ_particle/ρ_medium`.
    #[must_use]
    pub fn density_ratio(&self) -> Dimensionless {
        self.density_ratio
    }

    /// Compressibility ratio `κ̃ = κ_particle/κ_medium`.
    #[must_use]
    pub fn compressibility_ratio(&self) -> Dimensionless {
        self.compressibility_ratio
    }

    /// Monopole contrast factor `f₁ = 1 − κ̃`.
    #[must_use]
    pub fn monopole_contrast(&self) -> f64 {
        acoustic_monopole_contrast(self.compressibility_ratio.into_base())
    }

    /// Dipole contrast factor `f₂ = 2(ρ̃ − 1)/(2ρ̃ + 1)`.
    #[must_use]
    pub fn dipole_contrast(&self) -> f64 {
        acoustic_dipole_contrast(self.density_ratio.into_base())
    }

    /// Signed acoustophoretic contrast factor `Φ = f₁/3 + f₂/2`
    /// (Bruus 2012): `Φ > 0` particles collect at pressure nodes,
    /// `Φ < 0` at antinodes.
    #[must_use]
    pub fn contrast_factor(&self) -> f64 {
        self.monopole_contrast() / 3.0 + self.dipole_contrast() / 2.0
    }
}

/// The homogeneous medium the particle sits in. (Per-voxel media are
/// out of scope: trap analysis is performed in the coupling fluid,
/// and the scalar Gor'kov helpers this module lifts are likewise
/// homogeneous-medium laws.)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GorkovMedium {
    density: MassDensity,
    sound_speed: Velocity,
}

impl GorkovMedium {
    /// # Errors
    /// [`KwaversError::Validation`] unless both values are positive
    /// and finite.
    pub fn new(density: MassDensity, sound_speed: Velocity) -> KwaversResult<Self> {
        let rho = density.into_base();
        if !rho.is_finite() || rho <= 0.0 {
            return Err(invalid(
                "density",
                rho,
                "medium density must be positive and finite",
            ));
        }
        let c = sound_speed.into_base();
        if !c.is_finite() || c <= 0.0 {
            return Err(invalid(
                "sound_speed",
                c,
                "medium sound speed must be positive and finite",
            ));
        }
        Ok(Self {
            density,
            sound_speed,
        })
    }

    /// Medium density `ρ` [kg/m³].
    #[must_use]
    pub fn density(&self) -> MassDensity {
        self.density
    }

    /// Medium sound speed `c` [m/s].
    #[must_use]
    pub fn sound_speed(&self) -> Velocity {
        self.sound_speed
    }
}

/// A Gor'kov evaluation over a solver grid: potential `U(x)` [J] and
/// force `F(x) = −∇U(x)` [N] for one particle in one medium.
#[derive(Debug)]
pub struct GorkovField {
    particle: GorkovParticle,
    medium: GorkovMedium,
    spacing_m: [f64; 3],
    potential: Array3<f64>,
    force: [Array3<f64>; 3],
}

impl GorkovField {
    /// Evaluate from time-averaged mean-square fields: `⟨p²⟩` [Pa²]
    /// and `⟨v²⟩ = ⟨|v|²⟩` [(m/s)²] on a grid with the given voxel
    /// spacing [m].
    ///
    /// # Errors
    /// [`KwaversError::Validation`] on shape mismatch, a grid smaller
    /// than 3 voxels on any axis (the second-order boundary stencils
    /// need three points), or non-positive/non-finite spacing.
    pub fn from_mean_square_fields(
        particle: GorkovParticle,
        medium: GorkovMedium,
        mean_pressure_sq: &Array3<f64>,
        mean_velocity_sq: &Array3<f64>,
        spacing_m: [f64; 3],
    ) -> KwaversResult<Self> {
        let shape = mean_pressure_sq.shape();
        if mean_velocity_sq.shape() != shape {
            return Err(invalid(
                "mean_velocity_sq shape",
                mean_velocity_sq.len() as f64,
                "mean-square velocity field shape must match the pressure field shape",
            ));
        }
        for &n in &shape {
            if n < 3 {
                return Err(invalid(
                    "grid shape",
                    n as f64,
                    "each axis needs at least 3 voxels for the gradient stencils",
                ));
            }
        }
        for &h in &spacing_m {
            if !h.is_finite() || h <= 0.0 {
                return Err(invalid(
                    "spacing_m",
                    h,
                    "grid spacing must be positive and finite on every axis",
                ));
            }
        }

        let a = particle.radius.into_base();
        let rho = medium.density.into_base();
        let c = medium.sound_speed.into_base();
        let mut potential = Array3::<f64>::zeros(shape);
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    potential[[i, j, k]] = gorkov_potential(
                        a,
                        mean_pressure_sq[[i, j, k]],
                        mean_velocity_sq[[i, j, k]],
                        rho,
                        c,
                        particle.density_ratio.into_base(),
                        particle.compressibility_ratio.into_base(),
                    );
                }
            }
        }
        let force = gradient_negated(&potential, spacing_m);
        Ok(Self {
            particle,
            medium,
            spacing_m,
            potential,
            force,
        })
    }

    /// Evaluate from single-frequency phasors: pressure phasor `P`
    /// [Pa] and particle-velocity phasors `Vᵢ` [m/s] (peak complex
    /// amplitudes), giving `⟨p²⟩ = |P|²/2` and
    /// `⟨v²⟩ = (|Vₓ|² + |V_y|² + |V_z|²)/2`.
    ///
    /// # Errors
    /// As [`GorkovField::from_mean_square_fields`].
    pub fn from_phasors(
        particle: GorkovParticle,
        medium: GorkovMedium,
        pressure: &Array3<Complex64>,
        velocity: &[Array3<Complex64>; 3],
        spacing_m: [f64; 3],
    ) -> KwaversResult<Self> {
        let shape = pressure.shape();
        let mut mean_pressure_sq = Array3::<f64>::zeros(shape);
        let mut mean_velocity_sq = Array3::<f64>::zeros(shape);
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    mean_pressure_sq[[i, j, k]] = 0.5 * pressure[[i, j, k]].norm_sqr();
                    let mut v_sq = 0.0;
                    for component in velocity {
                        v_sq += component[[i, j, k]].norm_sqr();
                    }
                    mean_velocity_sq[[i, j, k]] = 0.5 * v_sq;
                }
            }
        }
        Self::from_mean_square_fields(
            particle,
            medium,
            &mean_pressure_sq,
            &mean_velocity_sq,
            spacing_m,
        )
    }

    /// The particle this evaluation is for.
    #[must_use]
    pub fn particle(&self) -> &GorkovParticle {
        &self.particle
    }

    /// The medium this evaluation is for.
    #[must_use]
    pub fn medium(&self) -> &GorkovMedium {
        &self.medium
    }

    /// Grid spacing [m].
    #[must_use]
    pub fn spacing_m(&self) -> [f64; 3] {
        self.spacing_m
    }

    /// Gor'kov potential `U(x)` [J] on the grid.
    #[must_use]
    pub fn potential(&self) -> &Array3<f64> {
        &self.potential
    }

    /// Force components `F(x) = −∇U(x)` [N] on the grid,
    /// `[Fₓ, F_y, F_z]`.
    #[must_use]
    pub fn force(&self) -> &[Array3<f64>; 3] {
        &self.force
    }
}

fn invalid(parameter: &str, value: f64, reason: &str) -> KwaversError {
    KwaversError::Validation(ValidationError::InvalidValue {
        parameter: parameter.to_owned(),
        value,
        reason: reason.to_owned(),
    })
}

#[cfg(test)]
mod tests;
