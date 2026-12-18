//! Tests for AMR module

use super::*;
use leto::Array3;

#[test]
fn test_octree_creation() {
    let bounds = kwavers_grid::Bounds::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let octree = Octree::new(bounds, 3).unwrap();

    assert_eq!(octree.node_count(), 1);
    assert_eq!(octree.leaf_count(), 1);
}

#[test]
fn test_refinement_manager() {
    let manager = RefinementManager::new(4);
    let error = Array3::ones((8, 8, 8));

    let markers = manager.mark_cells(&error, 0.5).unwrap();
    assert_eq!(markers.shape(), [8, 8, 8]);
}

#[test]
fn test_interpolation() {
    let interpolator = AmrConservativeInterpolator::new();
    let coarse = Array3::ones((4, 4, 4));

    let fine = interpolator.prolongate(&coarse);
    assert_eq!(fine.shape(), [8, 8, 8]);

    let restricted = interpolator.restrict(&fine);
    assert_eq!(restricted.shape(), [4, 4, 4]);
}

#[test]
fn test_error_estimation() {
    let estimator = ErrorEstimator::new();
    let field = Array3::zeros((8, 8, 8));

    let error = estimator.estimate_error(&field).unwrap();
    assert_eq!(error.shape(), field.shape());
}

#[test]
fn test_wavelet_transform() {
    let wavelet = WaveletTransform::new(WaveletBasis::Haar, 2);
    let data = Array3::ones((8, 8, 8));

    let coeffs = wavelet.forward(&data).unwrap();
    assert_eq!(coeffs.shape(), data.shape());

    let reconstructed = wavelet.inverse(&coeffs).unwrap();
    assert_eq!(reconstructed.shape(), data.shape());
}

/// Octree refined by markers in the far corner `[60, 64)³` of a 64³ lattice
/// over `domain` (kwavers#1410 reproduction: max_level 3).
fn far_corner_octree(domain: kwavers_grid::Bounds) -> Octree {
    let mut octree = Octree::new(domain, 3).unwrap();
    let markers = Array3::from_shape_fn([64, 64, 64], |[i, j, k]| {
        i8::from(i >= 60 && j >= 60 && k >= 60)
    });
    octree.update_refinement(&markers).unwrap();
    octree
}

/// Index of the refined child of an internal node, if exactly one is refined.
fn only_refined_child(node: &OctreeNode) -> Option<usize> {
    let children = node.children.as_ref()?;
    let refined: Vec<usize> = (0..8).filter(|&c| !children[c].is_leaf()).collect();
    (refined.len() == 1).then(|| refined[0])
}

#[test]
fn octree_refines_the_branch_that_contains_the_markers() {
    // kwavers#1410: node bounds must map onto the marker lattice relative to
    // the root domain. The node-relative mapping refined the origin-corner
    // chain (child 0 at every level) instead of the far corner (child 7).
    for domain in [
        kwavers_grid::Bounds::new([0.0; 3], [1.0; 3]),
        kwavers_grid::Bounds::new([2.0, -1.0, 0.5], [3.0, 1.0, 0.75]),
    ] {
        let octree = far_corner_octree(domain);
        let root = octree.root();
        assert_eq!(only_refined_child(root), Some(7));
        let level1 = &root.children.as_ref().unwrap()[7];
        assert_eq!(only_refined_child(level1), Some(7));
        let level2 = &level1.children.as_ref().unwrap()[7];
        assert!(level2
            .children
            .as_ref()
            .unwrap()
            .iter()
            .all(OctreeNode::is_leaf));
        // Root, 8 children, 8 grandchildren, 8 great-grandchildren.
        assert_eq!(octree.node_count(), 25);
    }
}

#[test]
fn interpolate_to_refined_keeps_the_field_in_place() {
    // kwavers#1405: each child must address its own sub-block. The
    // node-relative mapping prolongated the whole field from the low child
    // and wrote it back at coarse spacing, stretching it 2× toward the origin.
    let octree = far_corner_octree(kwavers_grid::Bounds::new([0.0; 3], [1.0; 3]));
    let field = Array3::from_shape_fn([16, 16, 16], |[i, j, k]| {
        (i as f64).mul_add(1.0, (3 * j + 7 * k) as f64)
    });

    let refined = AmrConservativeInterpolator::new()
        .interpolate_to_refined(&octree, &field)
        .unwrap();

    // Conservative prolongation followed by averaging restriction returns
    // each covered coarse cell's own value; no fine-level data exists yet
    // to synchronise from (kwavers#1405).
    assert!(field
        .iter()
        .zip(refined.iter())
        .all(|(&expected, &actual)| (expected - actual).abs() < 1e-12));
}

#[test]
fn octree_coarsens_only_where_every_marker_is_negative() {
    // Marker contract: 1 = refine, -1 = coarsen, 0 = no change. A node is
    // coarsened only when every covered marker is negative (deal.II and
    // p4est coarsen a family only when all of it is flagged).
    let domain = kwavers_grid::Bounds::new([0.0; 3], [1.0; 3]);
    let mut octree = far_corner_octree(domain);
    assert_eq!(octree.node_count(), 25);

    // All "no change": the refinement stays.
    octree
        .update_refinement(&Array3::zeros([64, 64, 64]))
        .unwrap();
    assert_eq!(octree.node_count(), 25);

    // One "no change" cell inside the deepest refined node keeps it.
    let mut markers = Array3::from_shape_fn([64, 64, 64], |_| -1_i8);
    markers[[63, 63, 63]] = 0;
    octree.update_refinement(&markers).unwrap();
    assert_eq!(octree.node_count(), 25);

    // All "coarsen": one level per pass, deepest internal node first.
    let markers = Array3::from_shape_fn([64, 64, 64], |_| -1_i8);
    octree.update_refinement(&markers).unwrap();
    assert_eq!(octree.node_count(), 17);
    octree.update_refinement(&markers).unwrap();
    octree.update_refinement(&markers).unwrap();
    assert_eq!(octree.node_count(), 1);
}

#[test]
fn cubic_prolongation_reproduces_cubic_polynomial_while_linear_differs() {
    let eval = |x: f64, y: f64, z: f64| {
        0.2 * x * x * x - 0.5 * x * x + 1.3 * y * y * y - 0.7 * z * z + 0.4 * x * y * z + 2.0
    };
    let coarse = Array3::from_shape_fn([5, 5, 5], |[i, j, k]| eval(i as f64, j as f64, k as f64));
    let cubic_interp = AmrConservativeInterpolator::with_scheme(AmrInterpolationScheme::Cubic);
    let linear_interp = AmrConservativeInterpolator::with_scheme(AmrInterpolationScheme::Linear);
    assert_eq!(cubic_interp.scheme(), AmrInterpolationScheme::Cubic);
    assert_eq!(linear_interp.scheme(), AmrInterpolationScheme::Linear);
    assert_eq!(
        AmrConservativeInterpolator::new().scheme(),
        AmrInterpolationScheme::Conservative
    );

    let cubic = cubic_interp.prolongate(&coarse);
    let linear = linear_interp.prolongate(&coarse);

    let mut max_cubic_err = 0.0_f64;
    let mut max_linear_err = 0.0_f64;
    for fi in 0..cubic.shape()[0] {
        for fj in 0..cubic.shape()[1] {
            for fk in 0..cubic.shape()[2] {
                let expected = eval(
                    0.5 * fi as f64 - 0.25,
                    0.5 * fj as f64 - 0.25,
                    0.5 * fk as f64 - 0.25,
                );
                max_cubic_err = max_cubic_err.max((cubic[[fi, fj, fk]] - expected).abs());
                max_linear_err = max_linear_err.max((linear[[fi, fj, fk]] - expected).abs());
            }
        }
    }

    assert!(
        max_cubic_err < 1e-11,
        "cubic prolongation max error {max_cubic_err} exceeds tolerance"
    );
    assert!(
        max_linear_err > 1e-2,
        "expected linear prolongation to show curvature error on cubic field, got {max_linear_err}"
    );
}

#[test]
fn cubic_prolongation_handles_quadratic_and_short_axes() {
    // Axis length 3 uses quadratic Lagrange (exact for quadratic in y);
    // axis lengths 1 and 2 fall back to cell-centred linear (exact for affine in z).
    let eval = |x: f64, y: f64, z: f64| 1.25 + 0.5 * x - 0.3 * y * y + 0.75 * y + 2.0 * z;
    let coarse = Array3::from_shape_fn([1, 3, 2], |[i, j, k]| eval(i as f64, j as f64, k as f64));
    let fine =
        AmrConservativeInterpolator::with_scheme(AmrInterpolationScheme::Cubic).prolongate(&coarse);
    assert_eq!(fine.shape(), [2, 6, 4]);
    for fi in 0..2 {
        for fj in 0..6 {
            for fk in 0..4 {
                let expected = eval(0.0, 0.5 * fj as f64 - 0.25, 0.5 * fk as f64 - 0.25);
                let actual = fine[[fi, fj, fk]];
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "fine[{fi},{fj},{fk}] = {actual}, expected {expected}"
                );
            }
        }
    }
}
