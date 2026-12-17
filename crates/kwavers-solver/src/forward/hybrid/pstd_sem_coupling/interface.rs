use super::{PstdSemCouplingConfig, SpectralCouplingInterface};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_mesh::tetrahedral::TetrahedralMesh;
use leto::Array2;

/// Paired interface region: PSTD grid points and the matching SEM node indices.
type PstdSemRegion = (Vec<(usize, usize, usize)>, Vec<usize>);

impl SpectralCouplingInterface {
    /// Create spectral coupling interface
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn new(
        pstd_grid: &Grid,
        sem_mesh: &TetrahedralMesh,
        config: &PstdSemCouplingConfig,
    ) -> KwaversResult<Self> {
        let (pstd_points, sem_nodes) =
            Self::find_interface_region(pstd_grid, sem_mesh, config.overlap_thickness)?;

        let modal_transform =
            Self::compute_modal_transform(&pstd_points, &sem_nodes, pstd_grid, sem_mesh, config)?;
        let projection_matrix =
            Self::compute_projection_matrix(&pstd_points, &sem_nodes, pstd_grid, sem_mesh, config)?;

        Ok(Self {
            pstd_interface_points: pstd_points,
            sem_interface_nodes: sem_nodes,
            modal_transform,
            projection_matrix,
        })
    }

    fn find_interface_region(
        pstd_grid: &Grid,
        sem_mesh: &TetrahedralMesh,
        overlap_thickness: usize,
    ) -> KwaversResult<PstdSemRegion> {
        let mut pstd_points = Vec::new();
        let mut sem_nodes = Vec::new();

        for i in 0..pstd_grid.nx {
            for j in 0..pstd_grid.ny {
                for k in 0..pstd_grid.nz {
                    let (x, y, z) = pstd_grid.indices_to_coordinates(i, j, k);

                    let mut is_interface = false;
                    let mut nearest_sem_node = None;
                    let mut min_distance = f64::INFINITY;

                    for (node_idx, node) in sem_mesh.nodes.iter().enumerate() {
                        let dx = x - node.coordinates[0];
                        let dy = y - node.coordinates[1];
                        let dz = z - node.coordinates[2];
                        let distance = dz.mul_add(dz, dx.mul_add(dx, dy * dy)).sqrt();

                        if distance < min_distance {
                            min_distance = distance;
                            nearest_sem_node = Some(node_idx);
                        }

                        if distance <= overlap_thickness as f64 * pstd_grid.dx {
                            is_interface = true;
                        }
                    }

                    if is_interface {
                        pstd_points.push((i, j, k));
                        if let Some(node_idx) = nearest_sem_node {
                            sem_nodes.push(node_idx);
                        }
                    }
                }
            }
        }

        if pstd_points.is_empty() {
            return Err(KwaversError::InvalidInput(
                "No interface points found between PSTD and SEM domains".to_owned(),
            ));
        }

        Ok((pstd_points, sem_nodes))
    }

    fn compute_modal_transform(
        pstd_points: &[(usize, usize, usize)],
        sem_nodes: &[usize],
        pstd_grid: &Grid,
        sem_mesh: &TetrahedralMesh,
        _config: &PstdSemCouplingConfig,
    ) -> KwaversResult<Array2<f64>> {
        let targets: Vec<[f64; 3]> = pstd_points
            .iter()
            .map(|&(i, j, k)| grid_point(pstd_grid, i, j, k))
            .collect();
        let sources = sem_node_points(sem_nodes, sem_mesh)?;
        resampling_matrix(&targets, &sources, pstd_grid.min_spacing())
    }

    fn compute_projection_matrix(
        pstd_points: &[(usize, usize, usize)],
        sem_nodes: &[usize],
        pstd_grid: &Grid,
        sem_mesh: &TetrahedralMesh,
        _config: &PstdSemCouplingConfig,
    ) -> KwaversResult<Array2<f64>> {
        let targets = sem_node_points(sem_nodes, sem_mesh)?;
        let sources: Vec<[f64; 3]> = pstd_points
            .iter()
            .map(|&(i, j, k)| grid_point(pstd_grid, i, j, k))
            .collect();
        resampling_matrix(&targets, &sources, pstd_grid.min_spacing())
    }
}

fn grid_point(grid: &Grid, i: usize, j: usize, k: usize) -> [f64; 3] {
    let (x, y, z) = grid.indices_to_coordinates(i, j, k);
    [x, y, z]
}

fn sem_node_points(
    sem_nodes: &[usize],
    sem_mesh: &TetrahedralMesh,
) -> KwaversResult<Vec<[f64; 3]>> {
    sem_nodes
        .iter()
        .map(|&n| {
            sem_mesh
                .nodes
                .get(n)
                .map(|node| node.coordinates)
                .ok_or_else(|| {
                    KwaversError::InvalidInput(format!("SEM interface node {n} is not in the mesh"))
                })
        })
        .collect()
}

/// Rows of resampling weights from `sources` onto each of `targets`.
///
/// Moving-least-squares shape functions with a linear basis and a Gaussian
/// weight one grid spacing `h` wide (Lancaster & Salkauskas 1981, Math.
/// Comp. 37(155):141, Eq. 2.4): `φⱼ(x) = wⱼ(x)·p(xⱼ − x)ᵀ·A⁺(x)·e₀` with
/// `A = Σⱼ wⱼ p pᵀ`, `p(d) = [1, d/h]`. Each row sums to 1 and reproduces
/// linear fields exactly (`Σⱼ φⱼ xⱼ = x`), so a continuous linear trace is a
/// fixed point of the exchange; the pseudo-inverse keeps that on the spanned
/// subspace when the sources are coplanar. A source that coincides with the
/// target is injected (`φ = δ`). The former kernel was a Gaussian of width
/// `0.1·coupling_order` *metres* (0.4 m on a 1 mm grid), which averaged the
/// whole interface (#1419).
fn resampling_matrix(
    targets: &[[f64; 3]],
    sources: &[[f64; 3]],
    h: f64,
) -> KwaversResult<Array2<f64>> {
    let mut weights = Array2::<f64>::zeros((targets.len(), sources.len()));
    let mut moment = Array2::<f64>::zeros((4, 4));
    let basis =
        |x: &[f64; 3], s: &[f64; 3]| [1.0, (s[0] - x[0]) / h, (s[1] - x[1]) / h, (s[2] - x[2]) / h];
    for (row, x) in targets.iter().enumerate() {
        let squared = |s: &[f64; 3]| basis(x, s)[1..].iter().map(|d| d * d).sum::<f64>();
        if let Some(col) = sources.iter().position(|s| squared(s) < 1e-18) {
            weights[[row, col]] = 1.0;
            continue;
        }
        moment.fill(0.0);
        for s in sources {
            let (p, w) = (basis(x, s), (-0.5 * squared(s)).exp());
            for a in 0..4 {
                for b in 0..4 {
                    moment[[a, b]] += w * p[a] * p[b];
                }
            }
        }
        let inverse = leto_ops::pinv(&moment.view())?;
        for (col, s) in sources.iter().enumerate() {
            let (p, w) = (basis(x, s), (-0.5 * squared(s)).exp());
            weights[[row, col]] = w * (0..4).map(|a| p[a] * inverse[[a, 0]]).sum::<f64>();
        }
    }
    Ok(weights)
}
