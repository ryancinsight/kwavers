use super::assembler::BurtonMillerAssembler;
use super::config::BurtonMillerConfig;
use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
use kwavers_core::constants::numerical::FOUR_PI;
use kwavers_core::error::KwaversError;
use kwavers_math::fft::Complex64;

#[test]
fn test_burton_miller_config_creation() {
    let cfg = BurtonMillerConfig::new(100_000.0, SOUND_SPEED_WATER_SIM);
    assert!(cfg.wavenumber > 0.0);
    assert!(cfg.coupling_alpha.norm() > 0.0);
}

#[test]
fn test_burton_miller_config_custom_alpha() {
    let cfg = BurtonMillerConfig::new(100_000.0, SOUND_SPEED_WATER_SIM)
        .with_coupling_alpha(Complex64::new(0.0, 1.0));
    assert_eq!(cfg.coupling_alpha, Complex64::new(0.0, 1.0));
}

#[test]
fn test_assembler_creation() {
    let cfg = BurtonMillerConfig::new(100_000.0, SOUND_SPEED_WATER_SIM);
    let _assembler = BurtonMillerAssembler::new(cfg);
}

/// Parallel normals n_x = n_y = ẑ, field point y above collocation x.
/// ∂²G/(∂n_x ∂n_y) = G * [k² + 2ik/r − 2/r²]
/// # Panics
/// - Panics if assertion fails: `parallel normals: |result − expected| = {:.3e}`.
///
#[test]
fn test_hypersingular_parallel_normals_matches_formula() {
    let k = 2.0_f64;
    let r = 1.0_f64;
    let collocation = [0.0_f64, 0.0, 0.0];
    let point = [0.0_f64, 0.0, r];
    let nx = [0.0_f64, 0.0, 1.0];
    let ny = [0.0_f64, 0.0, 1.0];
    let result = BurtonMillerAssembler::double_normal_derivative(k, &collocation, &point, &ny, &nx);
    let (g, _) = crate::forward::bem::green::green_helmholtz(k, collocation, point);
    let expected = g * Complex64::new(k * k - 2.0 / (r * r), 2.0 * k / r);
    let diff = (result - expected).norm();
    assert!(
        diff < 1e-12,
        "parallel normals: |result − expected| = {:.3e}",
        diff
    );
}

/// Static limit k=0: ∂²G/(∂n_x ∂n_y) = (nxny − 3coscos)/(4πr³).
/// # Panics
/// - Panics if assertion fails: `static limit: |result − expected| = {:.3e}`.
///
#[test]
fn test_hypersingular_static_limit_matches_dipole_kernel() {
    let k = 0.0_f64;
    let r = 2.0_f64;
    let collocation = [0.0_f64, 0.0, 0.0];
    let point = [r, 0.0, 0.0];
    let nx = [0.0_f64, 0.0, 1.0];
    let ny = [0.0_f64, 0.0, 1.0];
    let result = BurtonMillerAssembler::double_normal_derivative(k, &collocation, &point, &ny, &nx);
    let g_static = 1.0 / (FOUR_PI * r);
    let expected = Complex64::new(g_static / (r * r), 0.0);
    let diff = (result - expected).norm();
    assert!(
        diff < 1e-14,
        "static limit: |result − expected| = {:.3e}",
        diff
    );
}

/// Perpendicular normals → result ≈ 0.
/// # Panics
/// - Panics if an internal precondition is violated.
///
#[test]
fn test_hypersingular_all_perpendicular_is_zero() {
    let k = 5.0_f64;
    let r = 1.5_f64;
    let collocation = [0.0_f64, 0.0, 0.0];
    let point = [r, 0.0, 0.0];
    let nx = [0.0_f64, 1.0, 0.0];
    let ny = [0.0_f64, 0.0, 1.0];
    let result = BurtonMillerAssembler::double_normal_derivative(k, &collocation, &point, &ny, &nx);
    assert!(
        result.norm() < 1e-14,
        "all-perpendicular: expected 0, got {:.3e}",
        result.norm()
    );
}

/// Near-singularity guard: r < 1e-10 returns exactly zero.
/// # Panics
/// - Panics if an internal precondition is violated.
///
#[test]
fn test_hypersingular_near_singular_returns_zero() {
    let collocation = [0.0_f64, 0.0, 0.0];
    let point = [1e-11_f64, 0.0, 0.0];
    let n = [0.0_f64, 0.0, 1.0];
    let result = BurtonMillerAssembler::double_normal_derivative(2.0, &collocation, &point, &n, &n);
    assert_eq!(result, Complex64::new(0.0, 0.0));
}

// ─── Assembly tests (kwavers #1408) ──────────────────────────────────────────

/// Unit icosphere subdivided `level` times (vertices on the unit sphere,
/// faces wound counter-clockwise seen from outside).
fn icosphere(level: usize) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let t = (1.0 + 5.0f64.sqrt()) / 2.0;
    let raw = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ];
    let unit = |p: [f64; 3]| {
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        [p[0] / l, p[1] / l, p[2] / l]
    };
    let mut nodes: Vec<[f64; 3]> = raw.iter().map(|&p| unit(p)).collect();
    let mut faces: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..level {
        let mut midpoints = std::collections::HashMap::new();
        let mut mid = |a: usize, b: usize, nodes: &mut Vec<[f64; 3]>| {
            *midpoints.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let (pa, pb) = (nodes[a], nodes[b]);
                nodes.push(unit([pa[0] + pb[0], pa[1] + pb[1], pa[2] + pb[2]]));
                nodes.len() - 1
            })
        };
        let mut refined = Vec::with_capacity(faces.len() * 4);
        for [a, b, c] in faces {
            let ab = mid(a, b, &mut nodes);
            let bc = mid(b, c, &mut nodes);
            let ca = mid(c, a, &mut nodes);
            refined.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        faces = refined;
    }
    (nodes, faces)
}

fn assembler(k: f64, alpha: Complex64) -> BurtonMillerAssembler {
    let mut cfg = BurtonMillerConfig::new(1.0, 1.0).with_coupling_alpha(alpha);
    cfg.wavenumber = k;
    BurtonMillerAssembler::new(cfg)
}

/// A collocation node that lies on no element (node 0, 2 m above the
/// triangle 1-2-3) has a free-term-only diagonal. The CBIE jump ½ multiplies
/// p and the HBIE jump ½ multiplies q, so H₀₀ = ½ and G₀₀ = −α/2
/// (Colton & Kress 2013, §3.1 jump relations of the double-layer and the
/// normal derivative of the single-layer potential).
/// # Panics
/// - Panics if the free terms are misplaced.
#[test]
fn test_free_terms_cbie_on_h_hbie_on_g() {
    let alpha = Complex64::new(0.3, -0.7);
    let nodes = [
        [0.2, 0.3, 2.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let asm = assembler(1.5, alpha);
    let h = asm.assemble_h_matrix(&nodes, &[[1, 2, 3]], 4).unwrap();
    let g = asm.assemble_g_matrix(&nodes, &[[1, 2, 3]], 4).unwrap();
    assert!(
        (h[[0, 0]] - Complex64::new(0.5, 0.0)).norm() < 1e-14,
        "H00 = {:?}",
        h[[0, 0]]
    );
    assert!(
        (g[[0, 0]] + alpha * 0.5).norm() < 1e-14,
        "G00 = {:?}",
        g[[0, 0]]
    );
}

/// Node j of an element receives ∫ N_j G dS, not the whole element integral,
/// so the three entries sum to ∫ G dS and match a fine reference rule.
/// Reference: 4⁵ congruent sub-triangles, centroid rule (relative error
/// ≈ 5e-5). The shared symmetric 3-point (degree-2) CBIE rule is within
/// ≈ 2e-3 of it here; whole-element weighting was off by a factor of 3.
/// # Panics
/// - Panics if element integrals are not shape-function weighted.
#[test]
fn test_element_integrals_use_shape_functions() {
    let k = 1.5;
    let x0 = [0.2, 0.3, 2.0];
    let tri = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let nodes = [x0, tri[0], tri[1], tri[2]];
    let g = assembler(k, Complex64::new(0.0, 0.0))
        .assemble_g_matrix(&nodes, &[[1, 2, 3]], 4)
        .unwrap();

    let levels = 5;
    let n_side = 1usize << levels;
    let h = 1.0 / n_side as f64;
    let mut reference = [Complex64::new(0.0, 0.0); 3];
    for a in 0..n_side {
        for b in 0..n_side - a {
            let mut cells = vec![[(a as f64 + 1.0 / 3.0) * h, (b as f64 + 1.0 / 3.0) * h]];
            if a + b + 1 < n_side {
                cells.push([(a as f64 + 2.0 / 3.0) * h, (b as f64 + 2.0 / 3.0) * h]);
            }
            for [u, v] in cells {
                let r = ((u - x0[0]).powi(2) + (v - x0[1]).powi(2) + x0[2].powi(2)).sqrt();
                let gv = Complex64::new(0.0, k * r).exp() / (FOUR_PI * r) * (0.5 * h * h);
                for (acc, n) in reference.iter_mut().zip([1.0 - u - v, u, v]) {
                    *acc += gv * n;
                }
            }
        }
    }
    for j in 0..3 {
        let rel = (g[[0, j + 1]] - reference[j]).norm() / reference[j].norm();
        assert!(rel < 5e-3, "G[0,{}] rel error {rel:.2e}", j + 1);
    }
}

/// Gauss's integral ∫_S ∂/∂n_y (1/4π|x−y|) dS_y = −½ on a closed surface
/// (e.g. Kellogg, *Foundations of Potential Theory*, 1929): with α = 0 and
/// k = 0 a constant p (q = 0) solves the CBIE, so every H row sums to ≈ 0.
/// The old assembly summed to ½ + 3·(−½) = −1.
/// # Panics
/// - Panics if the row sums do not vanish to discretisation accuracy.
#[test]
fn test_gauss_identity_row_sums_vanish_on_sphere() {
    let (nodes, faces) = icosphere(2);
    let h = assembler(0.0, Complex64::new(0.0, 0.0))
        .assemble_h_matrix(&nodes, &faces, nodes.len())
        .unwrap();
    let worst = (0..nodes.len())
        .map(|i| {
            (0..nodes.len())
                .map(|j| h[[i, j]])
                .fold(Complex64::new(0.0, 0.0), |a, b| a + b)
                .norm()
        })
        .fold(0.0, f64::max);
    assert!(worst < 0.1, "max |row sum| = {worst:.3e}");
}

/// Relative CBIE residual ‖H p − G q‖ / ‖G q‖ (α = 0) for the interior
/// plane wave p = e^{ikz}, q = ik n_z e^{ikz} on the unit sphere, an exact
/// Helmholtz solution inside (Green's representation formula,
/// Colton & Kress 2013, Theorem 2.1).
fn cbie_plane_wave_residual(level: usize, k: f64) -> f64 {
    let (nodes, faces) = icosphere(level);
    let asm = assembler(k, Complex64::new(0.0, 0.0));
    let h = asm.assemble_h_matrix(&nodes, &faces, nodes.len()).unwrap();
    let g = asm.assemble_g_matrix(&nodes, &faces, nodes.len()).unwrap();
    let p: Vec<Complex64> = nodes
        .iter()
        .map(|x| Complex64::new(0.0, k * x[2]).exp())
        .collect();
    let q: Vec<Complex64> = nodes
        .iter()
        .zip(&p)
        .map(|(x, &pi)| Complex64::new(0.0, k * x[2]) * pi)
        .collect();
    let (mut res, mut gq_norm) = (0.0, 0.0);
    for i in 0..nodes.len() {
        let (mut hp, mut gq) = (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
        for j in 0..nodes.len() {
            hp += h[[i, j]] * p[j];
            gq += g[[i, j]] * q[j];
        }
        res += (hp - gq).norm_sqr();
        gq_norm += gq.norm_sqr();
    }
    (res / gq_norm).sqrt()
}

/// The CBIE system is satisfied by the analytic interior plane wave on a
/// sphere to discretisation accuracy, and the residual falls under mesh
/// refinement (≈ halves per level for flat linear triangles).
/// # Panics
/// - Panics if the residual is large or does not converge.
#[test]
fn test_cbie_interior_plane_wave_on_sphere() {
    let coarse = cbie_plane_wave_residual(1, 2.0);
    let fine = cbie_plane_wave_residual(2, 2.0);
    assert!(fine < 0.25, "level-2 residual {fine:.3e}");
    assert!(
        fine < 0.6 * coarse,
        "no convergence: {coarse:.3e} -> {fine:.3e}"
    );
}

/// Element indices outside the collocation range are rejected, not a panic.
/// # Panics
/// - Panics if the invalid mesh is accepted.
#[test]
fn test_rejects_out_of_range_element() {
    let nodes = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let result =
        assembler(1.0, Complex64::new(0.0, 1.0)).assemble_h_matrix(&nodes, &[[0, 1, 2]], 2);
    assert!(
        matches!(result, Err(KwaversError::InvalidInput(ref msg)) if msg.contains("outside 0..2")),
        "{result:?}"
    );
}
