//! Rigid (sound-hard) scattering by the Burton–Miller equation.

use super::assembly::Assembled;
use super::BemSolver;
use crate::forward::bem::burton_miller::{AcousticSide, BoundarySystem, BurtonMillerAssembler};
use kwavers_core::error::KwaversResult;
use kwavers_math::fft::Complex64;
use leto::Array1;

/// A boundary field at the unknowns of a discretisation.
#[derive(Debug, Clone)]
pub struct BoundaryField {
    /// Collocation points.
    pub points: Vec<[f64; 3]>,
    /// Outward mesh normal at each point.
    pub normals: Vec<[f64; 3]>,
    /// Total surface pressure at each point.
    pub pressure: Vec<Complex64>,
}

impl BemSolver {
    /// Total surface pressure of a rigid scatterer in an incident field
    /// given at the mesh vertices.
    ///
    /// `p_inc` and `dp_inc_dn` (along the outward mesh normal) are
    /// interpolated linearly to the unknowns of
    /// [`super::BemConfig::discretisation`], the scattered field is solved
    /// from the Burton–Miller equation, and the total pressure is returned at
    /// the vertices (for discontinuous elements each element's linear field
    /// at its vertices, averaged). Use
    /// [`Self::solve_rigid_incident`] to sample an analytic incident field
    /// exactly at the collocation points instead.
    ///
    /// # Errors
    /// Returns [`kwavers_core::error::KwaversError::InvalidInput`] if the
    /// vectors are not one value per vertex, and propagates assembly and
    /// solve errors (including GMRES non-convergence).
    pub fn solve_rigid(
        &mut self,
        p_inc: Vec<Complex64>,
        dp_inc_dn: Vec<Complex64>,
    ) -> KwaversResult<Vec<Complex64>> {
        let nv = self.vertices.len();
        if nv == 0 {
            return Ok(Vec::new());
        }
        if p_inc.len() != nv || dp_inc_dn.len() != nv {
            return Err(kwavers_core::error::KwaversError::InvalidInput(format!(
                "BEM solve_rigid: {} pressures and {} normal derivatives for {nv} vertices",
                p_inc.len(),
                dp_inc_dn.len()
            )));
        }
        let cached = self.take_rigid_system()?;
        let system = &cached.value;
        let p = system.layout.from_vertex_values(&self.triangles, &p_inc);
        let q = system
            .layout
            .from_vertex_values(&self.triangles, &dp_inc_dn);
        let vertex_values = self
            .solve_rigid_dofs(system, &p, &q)
            .map(|total| system.layout.to_vertex_values(nv, &self.triangles, &total));
        self.rigid_system = Some(cached);
        vertex_values
    }

    /// Total surface pressure of a rigid scatterer at the collocation points,
    /// for an incident field `incident(point, outward_normal) -> (p, ∂p/∂n)`
    /// evaluated there.
    ///
    /// # Errors
    /// Propagates assembly and solve errors (including GMRES
    /// non-convergence).
    pub fn solve_rigid_incident<F>(&mut self, incident: F) -> KwaversResult<BoundaryField>
    where
        F: Fn([f64; 3], [f64; 3]) -> (Complex64, Complex64),
    {
        if self.vertices.is_empty() {
            return Ok(BoundaryField {
                points: Vec::new(),
                normals: Vec::new(),
                pressure: Vec::new(),
            });
        }
        let cached = self.take_rigid_system()?;
        let points = cached.value.layout.points.clone();
        let normals = cached.value.layout.normals.clone();
        let (p, q): (Vec<_>, Vec<_>) = points
            .iter()
            .zip(&normals)
            .map(|(&x, &n)| incident(x, n))
            .unzip();
        let pressure = self.solve_rigid_dofs(&cached.value, &p, &q);
        self.rigid_system = Some(cached);
        let pressure = pressure?;
        Ok(BoundaryField {
            points,
            normals,
            pressure,
        })
    }

    /// The exterior Burton–Miller system at the current configuration:
    /// the cached one if it was built for it on this mesh, otherwise a new
    /// assembly (kwavers #1910). The caller puts it back.
    fn take_rigid_system(&mut self) -> KwaversResult<Assembled<BoundarySystem>> {
        let config = self
            .assembler_config()
            .with_side(AcousticSide::Exterior)
            .with_discretisation(self.config.discretisation);
        Assembled::take_or_build(
            &mut self.rigid_system,
            config,
            &self.vertices,
            &self.triangles,
            |config, vertices, triangles| {
                BurtonMillerAssembler::new(config).assemble(vertices, triangles)
            },
        )
    }

    /// Solve `H p_s = G q_s` with `q_s = −q_inc` (rigid: the total normal
    /// velocity vanishes) and return `p_inc + p_s` at the unknowns.
    fn solve_rigid_dofs(
        &mut self,
        system: &BoundarySystem,
        p_inc: &[Complex64],
        q_inc: &[Complex64],
    ) -> KwaversResult<Vec<Complex64>> {
        let n = system.layout.len();
        let rhs = Array1::from_shape_fn([n], |[i]| {
            -(0..n)
                .map(|j| system.g[[i, j]] * q_inc[j])
                .sum::<Complex64>()
        });
        let scattered = self.solve_dense(&system.h, &rhs)?;
        Ok(p_inc
            .iter()
            .zip(scattered.iter())
            .map(|(&pi, &ps)| pi + ps)
            .collect())
    }
}
