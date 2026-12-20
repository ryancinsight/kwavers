//! Active-support graph construction for same-aperture inverse problems.

use eunomia::RealField;
use kwavers_core::error::KwaversResult;
use kwavers_math::inverse_problems::{CompactGridGraph, GridGraph};
use leto::Array2;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarPoint {
    pub x_m: f64,
    pub y_m: f64,
}

#[derive(Clone, Debug)]
pub struct ActiveGrid {
    pub indices: Vec<(usize, usize)>,
    pub points_m: Vec<PlanarPoint>,
    graph: CompactGridGraph,
}

impl ActiveGrid {
    #[must_use]
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Apply the four-neighbor graph Laplacian on the active tissue support.
    ///
    /// # Theorem
    ///
    /// For the undirected graph `G = (V, E)` induced by four-neighbor active
    /// CT pixels, define `(Lx)_i = deg(i)x_i - sum_{j in N(i)} x_j`. Then
    /// `x^T L x = sum_{(i,j) in E} (x_i - x_j)^2 >= 0`.
    ///
    /// # Proof
    ///
    /// Expanding `x^T L x` gives one `deg(i)x_i^2` term per vertex and one
    /// `-x_i x_j` term per directed neighbor relation. Each undirected edge is
    /// counted twice in the directed sum, so the edge contribution is
    /// `x_i^2 + x_j^2 - 2x_i x_j = (x_i - x_j)^2`.
    ///
    /// The operator is kwavers-math's masked grid graph compacted to the
    /// active pixels (kwavers#1926), in pixel units: the graph-H1 weight
    /// counts each neighbor difference once, whatever the pixel size.
    ///
    /// # Panics
    /// Panics if `values` or `out` does not have one entry per active pixel.
    pub fn graph_laplacian_into<T: RealField>(&self, values: &[T], out: &mut [T]) {
        self.graph.laplacian_into(values, out);
    }
}

/// The active pixels of `mask`, their centred positions at `spacing_m`, and
/// their four-neighbor graph.
///
/// # Errors
/// Returns `Err` if the mask's pixel count overflows `usize`.
pub fn active_grid(mask: &Array2<bool>, spacing_m: f64) -> KwaversResult<ActiveGrid> {
    let [nx, ny] = mask.shape();
    let inactive: Vec<bool> = mask.iter().map(|active| !active).collect();
    let graph = GridGraph::unit([nx, ny])?.with_frozen(&inactive)?.compact();
    // The compact voxels are the active pixels in row-major order.
    let indices: Vec<(usize, usize)> = graph
        .voxels()
        .iter()
        .map(|&voxel| (voxel / ny, voxel % ny))
        .collect();
    let cx = nx.saturating_sub(1) as f64 * 0.5;
    let cy = ny.saturating_sub(1) as f64 * 0.5;
    let points_m = indices
        .iter()
        .map(|&(ix, iy)| PlanarPoint {
            x_m: (ix as f64 - cx) * spacing_m,
            y_m: (iy as f64 - cy) * spacing_m,
        })
        .collect();
    Ok(ActiveGrid {
        indices,
        points_m,
        graph,
    })
}

#[must_use]
pub fn vector_from_image(image: &Array2<f64>, active: &ActiveGrid) -> Vec<f32> {
    active
        .indices
        .iter()
        .map(|(ix, iy)| image[[*ix, *iy]] as f32)
        .collect()
}

#[must_use]
pub fn image_from_vector(
    values: &[f32],
    active: &ActiveGrid,
    shape: (usize, usize),
) -> Array2<f64> {
    let mut image = Array2::<f64>::zeros(shape);
    for ((ix, iy), value) in active.indices.iter().zip(values.iter()) {
        image[[*ix, *iy]] = f64::from(*value);
    }
    image
}
