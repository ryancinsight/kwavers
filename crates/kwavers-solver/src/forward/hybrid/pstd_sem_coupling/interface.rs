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

fn distance_squared(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[2].mul_add(d[2], d[0].mul_add(d[0], d[1] * d[1]))
}

/// Index and squared distance of the source nearest to `x`.
fn nearest(sources: &[[f64; 3]], x: &[f64; 3]) -> Option<(usize, f64)> {
    sources
        .iter()
        .map(|s| distance_squared(s, x))
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

/// Distance from `sources[index]` to its nearest distinct neighbour (`0`
/// for a lone node). Interface node lists repeat a node once per grid point
/// that maps onto it, so coincident copies are skipped.
fn neighbour_spacing(sources: &[[f64; 3]], index: usize, h: f64) -> f64 {
    let node = &sources[index];
    let floor = 1e-18 * h * h;
    let d2 = sources
        .iter()
        .map(|s| distance_squared(s, node))
        .filter(|&d2| d2 > floor)
        .fold(f64::INFINITY, f64::min);
    if d2.is_finite() {
        d2.sqrt()
    } else {
        0.0
    }
}

/// Rows of resampling weights from `sources` onto each of `targets`.
///
/// Moving-least-squares shape functions with a linear basis (Lancaster &
/// Salkauskas 1981, Math. Comp. 37(155):141, Eq. 2.4):
/// `φⱼ(x) = wⱼ(x)·p(xⱼ)ᵀ·A⁺(x)·p(x)` with `A = Σⱼ wⱼ p(xⱼ) p(xⱼ)ᵀ`,
/// `p(q) = [1, (q − x̄)/H]` centred on the weighted source centroid
/// `x̄ = Σⱼ wⱼ xⱼ / Σⱼ wⱼ` and Gaussian weights `wⱼ = exp(−|xⱼ − x|²/2H²)`.
///
/// Centring makes `Σⱼ wⱼ p(xⱼ) = A·e₀ = (Σⱼ wⱼ)·e₀`, so
/// `Σⱼ φⱼ = e₀ᵀ A A⁺ p(x) = 1` whenever `e₀` lies in the range of `A`, which
/// it always does: rows sum to 1 even when the sources span only a plane or
/// a line and `A` is singular. The pseudo-inverse then reproduces linear
/// fields along the spanned directions and extends them as constants along
/// the rest (#1845). A basis centred on the target `x` lost that: for
/// coplanar sources a target δ off the plane got row sums `1/(1 + (δ/h)²)`.
///
/// The width is `H = max(h, s)`, with `s` the spacing between the source
/// nearest to `x` and its nearest neighbour, so a coarse SEM interface
/// (spacing ≫ h) keeps several nodes in the support instead of underflowing
/// to one. A source that coincides with the target is injected (`φ = δ`).
/// The former kernel was a Gaussian of width `0.1·coupling_order` *metres*
/// (0.4 m on a 1 mm grid), which averaged the whole interface (#1419).
pub(super) fn resampling_matrix(
    targets: &[[f64; 3]],
    sources: &[[f64; 3]],
    h: f64,
) -> KwaversResult<Array2<f64>> {
    let mut weights = Array2::<f64>::zeros((targets.len(), sources.len()));
    let mut moment = Array2::<f64>::zeros((4, 4));
    let mut kernel = vec![0.0; sources.len()];
    for (row, x) in targets.iter().enumerate() {
        let Some((closest, d2)) = nearest(sources, x) else {
            continue;
        };
        if d2 < 1e-18 * h * h {
            weights[[row, closest]] = 1.0;
            continue;
        }
        let width = h.max(neighbour_spacing(sources, closest, h));
        let mut total = 0.0;
        let mut centroid = [0.0; 3];
        for (w, s) in kernel.iter_mut().zip(sources) {
            *w = (-0.5 * distance_squared(s, x) / (width * width)).exp();
            total += *w;
            for axis in 0..3 {
                centroid[axis] = w.mul_add(s[axis], centroid[axis]);
            }
        }
        if total == 0.0 {
            // Every weight underflowed: the target is far outside the
            // support of all nodes. Take the nearest one.
            weights[[row, closest]] = 1.0;
            continue;
        }
        let centroid = centroid.map(|c| c / total);
        let basis = |q: &[f64; 3]| {
            [
                1.0,
                (q[0] - centroid[0]) / width,
                (q[1] - centroid[1]) / width,
                (q[2] - centroid[2]) / width,
            ]
        };
        moment.fill(0.0);
        for (&w, s) in kernel.iter().zip(sources) {
            let p = basis(s);
            for a in 0..4 {
                for b in 0..4 {
                    moment[[a, b]] += w * p[a] * p[b];
                }
            }
        }
        let inverse = leto_ops::pinv(&moment.view())?;
        let px = basis(x);
        let dual: [f64; 4] = std::array::from_fn(|a| (0..4).map(|b| inverse[[a, b]] * px[b]).sum());
        for (col, (&w, s)) in kernel.iter().zip(sources).enumerate() {
            let p = basis(s);
            weights[[row, col]] = w * (0..4).map(|a| p[a] * dual[a]).sum::<f64>();
        }
    }
    Ok(weights)
}
