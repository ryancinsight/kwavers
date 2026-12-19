//! The shared grid graph (kwavers#1926): masked TV, physical spacing,
//! face diagonals and strided views.

use super::{
    add_smoothness_gradient, add_tv_gradient, smoothness_energy, tv_energy, GridGraph, TvProximal,
};
use leto::{Array2, Array3};

fn pseudo_random(seed: usize) -> f64 {
    let x = (seed as f64 * 12.9898 + 78.233).sin() * 43_758.545_3;
    x - x.floor()
}

/// Central differences of `weight·E` on `graph` match the masked TV
/// gradient; frozen voxels get zero, and the free gradient does not change
/// when the frozen values do (no coupling across the mask).
fn check_masked_tv<const N: usize>(shape: [usize; N], frozen: impl Fn([usize; N]) -> bool) {
    let (weight, epsilon) = (0.7, 1e-2);
    let model = leto::Array::<f64, leto::VecStorage<f64>, N>::from_shape_fn(shape, |index| {
        pseudo_random(index.iter().fold(7, |acc, &i| acc * 31 + i))
    });
    let mask = leto::Array::<bool, leto::VecStorage<bool>, N>::from_shape_fn(shape, &frozen);
    let graph = GridGraph::unit(shape)
        .unwrap()
        .with_frozen_view(mask.view())
        .unwrap();
    let mut gradient = leto::Array::<f64, leto::VecStorage<f64>, N>::zeros(shape);
    add_tv_gradient(&graph, gradient.view_mut(), model.view(), weight, epsilon);
    let h = 1e-6;
    for (index, &analytic) in gradient.indexed_iter() {
        let mut plus = model.clone();
        plus[index] += h;
        let mut minus = model.clone();
        minus[index] -= h;
        let numeric = weight
            * (tv_energy(&graph, plus.view(), epsilon) - tv_energy(&graph, minus.view(), epsilon))
            / (2.0 * h);
        assert!(
            (analytic - numeric).abs() <= 1e-6 * (1.0 + numeric.abs()),
            "{index:?}: analytic {analytic}, finite difference {numeric}"
        );
        if frozen(index) {
            assert_eq!(analytic, 0.0, "frozen voxel {index:?}");
        }
    }
    let mut moved = model.clone();
    for (index, value) in moved.indexed_iter_mut().unwrap() {
        if frozen(index) {
            *value += 100.0;
        }
    }
    let mut moved_gradient = leto::Array::<f64, leto::VecStorage<f64>, N>::zeros(shape);
    add_tv_gradient(
        &graph,
        moved_gradient.view_mut(),
        moved.view(),
        weight,
        epsilon,
    );
    assert_eq!(
        gradient, moved_gradient,
        "TV couples across the frozen mask"
    );
}

#[test]
fn masked_tv_gradient_matches_finite_difference_and_decouples() {
    check_masked_tv([7, 6], |[i, j]| i == 3 || (j == 0 && i > 4));
    check_masked_tv([5, 4, 6], |[i, j, k]| i == 0 || (j == 2 && k > 2));
}

/// Without the mask the same TV term does couple across the shell: the
/// regression the masked FWI hit (kwavers#1926).
#[test]
fn unmasked_tv_couples_across_the_shell() {
    let shape = [6, 6];
    let model = Array2::from_shape_fn(shape, |[i, j]| pseudo_random(i * 6 + j));
    let mut moved = model.clone();
    moved[[3, 3]] += 100.0;
    let graph = GridGraph::unit(shape).unwrap();
    let mut a = Array2::zeros(shape);
    let mut b = Array2::zeros(shape);
    add_tv_gradient(&graph, a.view_mut(), model.view(), 1.0, 1e-2);
    add_tv_gradient(&graph, b.view_mut(), moved.view(), 1.0, 1e-2);
    assert_ne!(a[[2, 3]], b[[2, 3]]);
}

/// With physical spacing `L·m` is `−∇²m` in units of `m`/metre²: on
/// `m = a·x² + b·z²` every interior voxel gets `−2a − 2b`, whatever the
/// spacing and however anisotropic, where unit spacing gave
/// `−2a·dx² − 2b·dz²` (kwavers#1876 item 2).
#[test]
fn physical_smoothness_is_resolution_independent_and_isotropic() {
    let (a, b) = (3.0, 5.0);
    for (dx, dz) in [(1e-3, 1e-3), (5e-4, 5e-4), (1e-3, 2.5e-4)] {
        let shape = [9, 9];
        let model = Array2::from_shape_fn(shape, |[i, k]| {
            a * (i as f64 * dx).powi(2) + b * (k as f64 * dz).powi(2)
        });
        let graph = GridGraph::new(shape, [dx, dz]).unwrap();
        let mut gradient = Array2::zeros(shape);
        add_smoothness_gradient(&graph, gradient.view_mut(), model.view(), 1.0);
        for i in 1..8 {
            for k in 1..8 {
                let value = gradient[[i, k]];
                assert!(
                    (value + 2.0 * (a + b)).abs() < 1e-8,
                    "dx {dx} dz {dz} [{i},{k}]: {value}"
                );
            }
        }
        // Energy: ½Σ|∇m|² per cell, the same as the sum of squared
        // physical gradients on each edge.
        let ramp = Array2::from_shape_fn(shape, |[i, _]| 2.0 * i as f64 * dx);
        let energy = smoothness_energy(&graph, ramp.view(), 1.0);
        assert!((energy - 0.5 * 4.0 * 8.0 * 9.0).abs() < 1e-9, "{energy}");
    }
}

/// TV with physical spacing is the cell-sum of `|∇m|` in `m`/metre: a ramp
/// of slope `g` costs `|g|` per difference along either axis, however
/// anisotropic the spacing.
#[test]
fn physical_tv_is_isotropic() {
    let (dx, dz, g) = (1e-3, 2.5e-4, 40.0);
    let shape = [6, 6];
    let graph = GridGraph::new(shape, [dx, dz]).unwrap();
    let along_x = Array2::from_shape_fn(shape, |[i, _]| g * i as f64 * dx);
    let along_z = Array2::from_shape_fn(shape, |[_, k]| g * k as f64 * dz);
    let ex = tv_energy(&graph, along_x.view(), 0.0);
    let ez = tv_energy(&graph, along_z.view(), 0.0);
    assert!((ex - g * 30.0).abs() < 1e-9, "{ex}");
    assert!((ez - g * 30.0).abs() < 1e-9, "{ez}");
}

/// The Laplacian bound is `4·Σ s²` over directions with an edge.
#[test]
fn laplacian_bound_uses_spacing_and_active_directions() {
    let graph = GridGraph::new([4, 1, 4], [0.5, 1.0, 0.25]).unwrap();
    assert_eq!(graph.laplacian_bound(), 4.0 * (4.0 + 16.0));
    let fdtv = GridGraph::unit([4, 4, 4])
        .unwrap()
        .with_face_diagonals()
        .unwrap();
    assert!((fdtv.laplacian_bound() - 4.0 * (3.0 + 6.0 * 0.5)).abs() < 1e-12);
    assert!(GridGraph::new([3], [0.0]).is_err());
    assert!(GridGraph::new([3, 3], [1.0, f64::NAN]).is_err());
    assert!(GridGraph::<4>::unit([2; 4])
        .unwrap()
        .with_face_diagonals()
        .is_err());
}

/// Face-diagonal TV is the exact derivative of its energy, also masked.
#[test]
fn face_diagonal_tv_gradient_matches_finite_difference() {
    let shape = [4, 5, 3];
    let model = Array3::from_shape_fn(shape, |[i, j, k]| pseudo_random(17 + (i * 5 + j) * 3 + k));
    let mask = Array3::from_shape_fn(shape, |[i, j, _]| i == 1 && j == 2);
    let graph = GridGraph::new(shape, [1.0, 0.5, 2.0])
        .unwrap()
        .with_frozen_view(mask.view())
        .unwrap()
        .with_face_diagonals()
        .unwrap();
    assert!(graph.is_frozen(5 * 3 + 2 * 3));
    let mut gradient = Array3::zeros(shape);
    add_tv_gradient(&graph, gradient.view_mut(), model.view(), 1.0, 1e-3);
    for (index, &analytic) in gradient.indexed_iter() {
        let mut plus = model.clone();
        plus[index] += 1e-6;
        let mut minus = model.clone();
        minus[index] -= 1e-6;
        let numeric =
            (tv_energy(&graph, plus.view(), 1e-3) - tv_energy(&graph, minus.view(), 1e-3)) / 2e-6;
        assert!(
            (analytic - numeric).abs() <= 1e-6 * (1.0 + numeric.abs()),
            "{index:?}"
        );
        if mask[index] {
            assert_eq!(analytic, 0.0);
        }
    }
}

/// A strided (transposed) view gives the same result as the dense copy.
#[test]
fn strided_views_match_dense_arrays() {
    let model = Array2::from_shape_fn([5, 4], |[i, j]| pseudo_random(i * 4 + j));
    let transposed = model.view().transpose([1, 0]).unwrap();
    let dense = transposed.to_contiguous();
    let graph = GridGraph::new([4, 5], [1e-3, 2e-3]).unwrap();
    let mut from_view = Array2::zeros([5, 4]);
    let mut from_dense = Array2::zeros([4, 5]);
    add_tv_gradient(
        &graph,
        from_view.view_mut().transpose_mut([1, 0]).unwrap(),
        transposed,
        0.5,
        1e-4,
    );
    add_tv_gradient(&graph, from_dense.view_mut(), dense.view(), 0.5, 1e-4);
    let back = from_view.view().transpose([1, 0]).unwrap().to_contiguous();
    assert_eq!(back, from_dense);
    assert_eq!(
        tv_energy(&graph, transposed, 1e-4),
        tv_energy(&graph, dense.view(), 1e-4)
    );
}

/// With isotropic spacing `h`, `TV_h = TV_1/h`, so the physical prox at
/// weight `w` is the voxel-unit prox at `w/h`.
#[test]
fn physical_tv_prox_rescales_the_weight() {
    let shape = [6, 5];
    let input: Vec<f64> = (0..30).map(pseudo_random).collect();
    let h = 0.5;
    let physical = TvProximal::from_graph(GridGraph::new(shape, [h, h]).unwrap()).unwrap();
    let unit = TvProximal::new(shape).unwrap();
    let a = physical.apply(&input, 0.05, &mut Vec::new()).unwrap();
    let b = unit.apply(&input, 0.05 / h, &mut Vec::new()).unwrap();
    assert!(a.certified && b.certified);
    let distance = a
        .image
        .iter()
        .zip(&b.image)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        distance <= a.error_bound + b.error_bound + 1e-12,
        "{distance}"
    );
    let diagonal = GridGraph::unit(shape)
        .unwrap()
        .with_face_diagonals()
        .unwrap();
    assert!(TvProximal::from_graph(diagonal).is_err());
}

/// The kernels before the graph fold (kwavers#1876 item 1 and #1382), kept
/// as the reference: multi-index loops over unit-spaced forward differences.
mod reference {
    use leto::{Array3, ArrayView};

    fn free(mask: Option<&ArrayView<'_, bool, 3>>, index: [usize; 3]) -> bool {
        mask.is_none_or(|mask| !mask[index])
    }

    pub fn smoothness(
        model: &Array3<f64>,
        weight: f64,
        mask: Option<ArrayView<'_, bool, 3>>,
    ) -> Array3<f64> {
        let shape = model.shape();
        let mut gradient = Array3::zeros(shape);
        for (index, _) in model.indexed_iter() {
            if !free(mask.as_ref(), index) {
                continue;
            }
            for axis in 0..3 {
                if index[axis] + 1 < shape[axis] {
                    let mut next = index;
                    next[axis] += 1;
                    if free(mask.as_ref(), next) {
                        let flux = weight * (model[next] - model[index]);
                        gradient[index] -= flux;
                        gradient[next] += flux;
                    }
                }
            }
        }
        gradient
    }

    pub fn tv(model: &Array3<f64>, weight: f64, epsilon: f64) -> (Array3<f64>, f64) {
        let shape = model.shape();
        let mut gradient = Array3::zeros(shape);
        let mut energy = 0.0;
        for (index, &value) in model.indexed_iter() {
            let mut diffs = [0.0; 3];
            let mut squared = epsilon;
            for axis in 0..3 {
                if index[axis] + 1 < shape[axis] {
                    let mut next = index;
                    next[axis] += 1;
                    let d = model[next] - value;
                    diffs[axis] = d;
                    squared = d.mul_add(d, squared);
                }
            }
            let norm = squared.sqrt();
            energy += norm;
            for (axis, &d) in diffs.iter().enumerate() {
                if index[axis] + 1 < shape[axis] {
                    let flux = weight * d / norm;
                    let mut next = index;
                    next[axis] += 1;
                    gradient[index] -= flux;
                    gradient[next] += flux;
                }
            }
        }
        (gradient, energy)
    }
}

/// On a unit graph the folded kernels reproduce the pre-fold kernels bit
/// for bit (same edge order and arithmetic).
#[test]
fn unit_graph_reproduces_the_previous_kernels_exactly() {
    let shape = [6, 5, 4];
    let model = Array3::from_shape_fn(shape, |[i, j, k]| pseudo_random(3 + (i * 5 + j) * 4 + k));
    let mask = Array3::from_shape_fn(shape, |[i, j, k]| (i + 2 * j + k) % 5 == 0);
    let unit = GridGraph::unit(shape).unwrap();
    let masked = unit.clone().with_frozen_view(mask.view()).unwrap();
    for (graph, mask) in [(&unit, None), (&masked, Some(mask.view()))] {
        let mut gradient = Array3::zeros(shape);
        add_smoothness_gradient(graph, gradient.view_mut(), model.view(), 0.3);
        assert_eq!(gradient, reference::smoothness(&model, 0.3, mask));
    }
    let (expected, energy) = reference::tv(&model, 0.7, 1e-3);
    let mut gradient = Array3::zeros(shape);
    add_tv_gradient(&unit, gradient.view_mut(), model.view(), 0.7, 1e-3);
    assert_eq!(gradient, expected);
    assert_eq!(tv_energy(&unit, model.view(), 1e-3), energy);
}

/// The compacted Laplacian is the masked graph Laplacian restricted to the
/// free voxels (gather, masked `L`, scatter), here with anisotropic spacing.
#[test]
fn compact_laplacian_matches_masked_full_grid() {
    let shape = [5, 6];
    let active = Array2::from_shape_fn(shape, |[i, j]| (i * 7 + j * 3) % 4 != 0);
    let frozen = Array2::from_shape_fn(shape, |index| !active[index]);
    let graph = GridGraph::new(shape, [1.0, 0.5])
        .unwrap()
        .with_frozen_view(frozen.view())
        .unwrap();
    let compact = graph.compact();
    let full = Array2::from_shape_fn(shape, |[i, j]| pseudo_random(i * 6 + j + 40));
    let values: Vec<f64> = compact
        .voxels()
        .iter()
        .map(|&v| full.as_slice().unwrap()[v])
        .collect();
    let mut out = vec![0.0; compact.len()];
    compact.laplacian_into(&values, &mut out);
    let mut gradient = Array2::zeros(shape);
    add_smoothness_gradient(&graph, gradient.view_mut(), full.view(), 1.0);
    for (&voxel, &got) in compact.voxels().iter().zip(&out) {
        let want = gradient.as_slice().unwrap()[voxel];
        assert!((got - want).abs() < 1e-12, "{voxel}: {got} vs {want}");
    }
    let mut single = vec![0.0_f32; compact.len()];
    let values32: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    compact.laplacian_into(&values32, &mut single);
    assert!(single
        .iter()
        .zip(&out)
        .all(|(a, b)| (f64::from(*a) - b).abs() < 1e-5));
}
