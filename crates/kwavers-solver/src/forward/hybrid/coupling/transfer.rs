//! Transfer operators for field coupling

use super::InterfaceGeometry;
use kwavers_core::error::{KwaversResult, ValidationError};
use kwavers_grid::Grid;
use leto::Array3;
use std::collections::HashMap;

/// Paired `(source, target)` grid-index lists for an interface transfer.
type IndexPair = (Vec<(usize, usize, usize)>, Vec<(usize, usize, usize)>);

/// Transfer operators for field coupling
#[derive(Debug, Clone)]
pub struct TransferOperators {
    /// Operators for each field type
    operators: HashMap<String, TransferOperator>,
}

/// Individual transfer operator
#[derive(Debug, Clone)]
pub struct TransferOperator {
    /// Interpolation weights
    pub weights: Vec<f64>,
    /// Source indices
    pub source_indices: Vec<(usize, usize, usize)>,
    /// Target indices
    pub target_indices: Vec<(usize, usize, usize)>,
}

impl TransferOperators {
    /// Create new transfer operators from interface geometry alone.
    ///
    /// Prefer [`Self::from_grids`] when the source and target grids are
    /// available so non-square faces and non-zero interface plane indices are
    /// represented exactly.
    ///
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn new(geometry: &InterfaceGeometry) -> KwaversResult<Self> {
        let grid_size = (geometry.num_points as f64).sqrt() as usize;
        Self::with_face(geometry.normal_direction, 0, 0, (grid_size, grid_size))
    }

    /// Create transfer operators directly from the source and target grids,
    /// preserving non-square tangential face extents and locating the interface
    /// plane index from `geometry.plane_position` (#1852).
    ///
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    pub fn from_grids(
        geometry: &InterfaceGeometry,
        source: &Grid,
        target: &Grid,
    ) -> KwaversResult<Self> {
        let (src_plane, tgt_plane, face_shape) = Self::face_from_grids(
            geometry.normal_direction,
            geometry.plane_position,
            source,
            target,
        )?;
        Self::with_face(geometry.normal_direction, src_plane, tgt_plane, face_shape)
    }

    fn face_from_grids(
        normal_direction: usize,
        plane_position: f64,
        source: &Grid,
        target: &Grid,
    ) -> KwaversResult<(usize, usize, (usize, usize))> {
        let plane_index = |pos: f64, spacing: f64, n: usize| -> usize {
            if n == 0 || !spacing.is_finite() || spacing <= 0.0 || !pos.is_finite() {
                return 0;
            }
            let idx = (pos / spacing).round();
            if idx <= 0.0 {
                0
            } else {
                // `plane_position` is derived from `n * spacing` (exclusive extent),
                // so convert to the matching inclusive plane index.
                (idx as usize).saturating_sub(1).min(n - 1)
            }
        };

        match normal_direction {
            0 => Ok((
                plane_index(plane_position, source.dx, source.nx),
                plane_index(plane_position, target.dx, target.nx),
                (source.ny.min(target.ny), source.nz.min(target.nz)),
            )),
            1 => Ok((
                plane_index(plane_position, source.dy, source.ny),
                plane_index(plane_position, target.dy, target.ny),
                (source.nx.min(target.nx), source.nz.min(target.nz)),
            )),
            2 => Ok((
                plane_index(plane_position, source.dz, source.nz),
                plane_index(plane_position, target.dz, target.nz),
                (source.nx.min(target.nx), source.ny.min(target.ny)),
            )),
            _ => Err(ValidationError::FieldValidation {
                field: "normal_direction".to_owned(),
                value: format!("{normal_direction}"),
                constraint: "Must be 0, 1, or 2".to_owned(),
            }
            .into()),
        }
    }

    fn with_face(
        normal_direction: usize,
        source_plane: usize,
        target_plane: usize,
        face_shape: (usize, usize),
    ) -> KwaversResult<Self> {
        let mut operators = HashMap::new();

        for field_type in ["pressure", "velocity_x", "velocity_y", "velocity_z"] {
            operators.insert(
                field_type.to_owned(),
                Self::create_operator_for_face(
                    normal_direction,
                    source_plane,
                    target_plane,
                    face_shape,
                )?,
            );
        }

        Ok(Self { operators })
    }

    /// Create a transfer operator for a specific face shape and plane indices.
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    fn create_operator_for_face(
        normal_direction: usize,
        source_plane: usize,
        target_plane: usize,
        face_shape: (usize, usize),
    ) -> KwaversResult<TransferOperator> {
        let (source_indices, target_indices) = Self::generate_indices_for_face(
            normal_direction,
            source_plane,
            target_plane,
            face_shape,
        )?;
        // Pointwise interface trace copy uses unit weights (not 1/N).
        let weights = vec![1.0; source_indices.len()];

        Ok(TransferOperator {
            weights,
            source_indices,
            target_indices,
        })
    }

    /// Generate source and target indices across the full rectangular face.
    /// # Errors
    /// - Returns [`Err`] if `normal_direction` is not 0, 1, or 2.
    ///
    fn generate_indices_for_face(
        normal_direction: usize,
        source_plane: usize,
        target_plane: usize,
        face_shape: (usize, usize),
    ) -> KwaversResult<IndexPair> {
        let (n1, n2) = face_shape;
        let capacity = n1.saturating_mul(n2);
        let mut source_indices = Vec::with_capacity(capacity);
        let mut target_indices = Vec::with_capacity(capacity);

        match normal_direction {
            0 => {
                // X-normal interface
                for j in 0..n1 {
                    for k in 0..n2 {
                        source_indices.push((source_plane, j, k));
                        target_indices.push((target_plane, j, k));
                    }
                }
            }
            1 => {
                // Y-normal interface
                for i in 0..n1 {
                    for k in 0..n2 {
                        source_indices.push((i, source_plane, k));
                        target_indices.push((i, target_plane, k));
                    }
                }
            }
            2 => {
                // Z-normal interface
                for i in 0..n1 {
                    for j in 0..n2 {
                        source_indices.push((i, j, source_plane));
                        target_indices.push((i, j, target_plane));
                    }
                }
            }
            _ => {
                return Err(ValidationError::FieldValidation {
                    field: "normal_direction".to_owned(),
                    value: format!("{normal_direction}"),
                    constraint: "Must be 0, 1, or 2".to_owned(),
                }
                .into());
            }
        }

        Ok((source_indices, target_indices))
    }

    /// Apply transfer operators to fields
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn apply(&self, source: &Array3<f64>, target: &mut Array3<f64>) -> KwaversResult<()> {
        // Apply pressure transfer operator
        if let Some(op) = self.operators.get("pressure") {
            Self::apply_operator(op, source, target)?;
        }

        Ok(())
    }

    /// Apply a single transfer operator
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn apply_operator(
        operator: &TransferOperator,
        source: &Array3<f64>,
        target: &mut Array3<f64>,
    ) -> KwaversResult<()> {
        let [snx, sny, snz] = source.shape();
        let [tnx, tny, tnz] = target.shape();
        for (idx, (&(si, sj, sk), &(ti, tj, tk))) in operator
            .source_indices
            .iter()
            .zip(operator.target_indices.iter())
            .enumerate()
        {
            if idx < operator.weights.len()
                && si < snx
                && sj < sny
                && sk < snz
                && ti < tnx
                && tj < tny
                && tk < tnz
            {
                target[[ti, tj, tk]] = source[[si, sj, sk]] * operator.weights[idx];
            }
        }

        Ok(())
    }
}
