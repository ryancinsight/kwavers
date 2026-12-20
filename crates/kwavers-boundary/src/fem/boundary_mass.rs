//! Boundary-mass and boundary-load assembly for FEM Robin, impedance and
//! radiation conditions.
//!
//! Every routine *adds* to the assembled operator (`A += c M_Γ`), never
//! replaces an entry, so the volumetric `K − k²M` contribution on boundary
//! nodes is kept (kwavers #1923).

use super::types::{BoundaryMassScheme, FemBoundaryFace};
use crate::validation::{invalid_parameter, validate_finite, validate_node};
use kwavers_core::error::KwaversResult;
use kwavers_math::fft::Complex64;
use kwavers_math::CompressedSparseRowMatrix;
use leto::Array1;

fn validate_faces(faces: &[FemBoundaryFace], system_size: usize) -> KwaversResult<()> {
    for face in faces {
        for &node in &face.nodes {
            validate_node(node, system_size)?;
        }
        if !face.area.is_finite() || face.area < 0.0 {
            return Err(invalid_parameter(
                "area",
                format!(
                    "Boundary face area must be finite and non-negative, got {}",
                    face.area
                ),
            ));
        }
    }
    Ok(())
}

/// Add `coefficient · ∫_Γ φ_i φ_j dS` over P1 boundary triangles to `matrix`.
///
/// [`BoundaryMassScheme::Consistent`] adds `c |T| (1 + δ_ij) / 12` for each
/// vertex pair of each face; [`BoundaryMassScheme::Lumped`] adds the row sum
/// `c |T| / 3` to each vertex diagonal. Missing entries are inserted.
///
/// # Errors
/// Returns a validation error, before touching `matrix`, for a non-finite
/// coefficient, a negative or non-finite area, or a node outside the square
/// system.
pub fn add_boundary_mass(
    matrix: &mut CompressedSparseRowMatrix<Complex64>,
    faces: &[FemBoundaryFace],
    coefficient: Complex64,
    scheme: BoundaryMassScheme,
) -> KwaversResult<()> {
    validate_finite("coefficient", coefficient)?;
    validate_faces(faces, matrix.rows.min(matrix.cols))?;
    for face in faces {
        match scheme {
            BoundaryMassScheme::Consistent => {
                let off = coefficient * (face.area / 12.0);
                for &i in &face.nodes {
                    for &j in &face.nodes {
                        let value = if i == j { off * 2.0 } else { off };
                        matrix.add_value(i, j, value);
                    }
                }
            }
            BoundaryMassScheme::Lumped => {
                let diagonal = coefficient * (face.area / 3.0);
                for &i in &face.nodes {
                    matrix.add_value(i, i, diagonal);
                }
            }
        }
    }
    Ok(())
}

/// Add the boundary load `g ∫_Γ φ_i dS = g |T| / 3` per face vertex to `rhs`
/// (exact for constant `g` on P1 triangles).
///
/// # Errors
/// Returns a validation error, before touching `rhs`, for a non-finite `g`,
/// a negative or non-finite area, or a node outside `rhs`.
pub fn add_boundary_load(
    rhs: &mut Array1<Complex64>,
    faces: &[FemBoundaryFace],
    g: Complex64,
) -> KwaversResult<()> {
    validate_finite("g", g)?;
    validate_faces(faces, rhs.len())?;
    for face in faces {
        let share = g * (face.area / 3.0);
        for &i in &face.nodes {
            rhs[i] += share;
        }
    }
    Ok(())
}

/// Add a lumped nodal boundary term `A_ii += coefficient · w_i` for
/// pre-integrated weights `(node, w_i)`.
///
/// # Errors
/// Returns a validation error, before touching `matrix`, for a non-finite
/// coefficient or weight, or a node outside the square system.
pub fn add_nodal_boundary_mass(
    matrix: &mut CompressedSparseRowMatrix<Complex64>,
    nodes: &[(usize, f64)],
    coefficient: Complex64,
) -> KwaversResult<()> {
    validate_finite("coefficient", coefficient)?;
    let size = matrix.rows.min(matrix.cols);
    for &(node, weight) in nodes {
        validate_node(node, size)?;
        if !weight.is_finite() {
            return Err(invalid_parameter(
                "weight",
                format!("Boundary weight must be finite, got {weight}"),
            ));
        }
    }
    for &(node, weight) in nodes {
        matrix.add_value(node, node, coefficient * weight);
    }
    Ok(())
}
