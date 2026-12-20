//! Grid-graph construction against a brute-force edge scan, and the masked
//! anisotropic smoothness and TV-prox checks of the kwavers#1940 review.

use super::grid_graph::BACKWARD_SHIFT;
use super::{add_smoothness_gradient, smoothness_energy, tv_energy, GridGraph, TvProximal};
use leto::{Array, Array3, VecStorage};

fn pseudo_random(seed: usize) -> f64 {
    let x = (seed as f64 * 12.9898 + 78.233).sin() * 43_758.545_3;
    x - x.floor()
}

fn unravel<const N: usize>(mut voxel: usize, shape: [usize; N]) -> [usize; N] {
    let mut index = [0; N];
    for axis in (0..N).rev() {
        index[axis] = voxel % shape[axis];
        voxel /= shape[axis];
    }
    index
}

/// The edge bits by definition: an edge exists when its far end is inside
/// the grid and neither end is frozen; a frozen voxel holds only bit 31.
fn brute_force_bits<const N: usize>(graph: &GridGraph<N>, frozen: &[bool]) -> Vec<u32> {
    let shape = graph.shape();
    (0..graph.len())
        .map(|voxel| {
            if frozen[voxel] {
                return 1 << 31;
            }
            let index = unravel(voxel, shape);
            let mut bits = 0;
            for (d, direction) in graph.directions().iter().enumerate() {
                for (sign, shift) in [(1, d as u32), (-1, BACKWARD_SHIFT + d as u32)] {
                    let inside = (0..N).all(|a| {
                        let next = index[a] as isize + sign * direction.offset[a];
                        (0..shape[a] as isize).contains(&next)
                    });
                    if inside && !frozen[voxel.wrapping_add_signed(sign * direction.flat)] {
                        bits |= 1 << shift;
                    }
                }
            }
            bits
        })
        .collect()
}

fn check_build<const N: usize>(shape: [usize; N]) {
    let len = shape.iter().product::<usize>();
    let first: Vec<bool> = (0..len).map(|v| pseudo_random(v + 3) < 0.25).collect();
    let second: Vec<bool> = (0..len).map(|v| pseudo_random(v + 911) < 0.15).collect();
    let both: Vec<bool> = first.iter().zip(&second).map(|(a, b)| *a || *b).collect();
    let none = vec![false; len];
    let axis = GridGraph::new(shape, [0.5; N]).unwrap();
    assert_eq!(
        axis.edge_bits(),
        brute_force_bits(&axis, &none),
        "{shape:?}"
    );
    let masked = axis.clone().with_frozen(&first).unwrap();
    assert_eq!(masked.edge_bits(), brute_force_bits(&masked, &first));
    let accumulated = masked.clone().with_frozen(&second).unwrap();
    assert_eq!(
        accumulated.edge_bits(),
        brute_force_bits(&accumulated, &both)
    );
    if (2..=3).contains(&N) {
        let diagonal_last = masked.with_face_diagonals().unwrap();
        assert_eq!(
            diagonal_last.edge_bits(),
            brute_force_bits(&diagonal_last, &first)
        );
        let frozen_last = axis
            .with_face_diagonals()
            .unwrap()
            .with_frozen(&first)
            .unwrap();
        assert_eq!(frozen_last.edge_bits(), diagonal_last.edge_bits());
    }
}

/// The per-row boundary patterns and the per-frozen-voxel pruning reproduce
/// the definition on every rank, singleton axes and mask order included.
#[test]
fn edge_bits_match_a_brute_force_scan() {
    check_build::<0>([]);
    check_build([1]);
    check_build([7]);
    check_build([3, 1]);
    check_build([1, 4]);
    check_build([5, 6]);
    check_build([1, 1, 1]);
    check_build([2, 2, 2]);
    check_build([4, 1, 3]);
    check_build([3, 4, 5]);
    check_build([2, 3, 2, 3]);
}

const SHAPE: [usize; 3] = [6, 5, 7];
const SPACING: [f64; 3] = [1e-3, 2.5e-4, 5e-4];

fn frozen_at([i, j, k]: [usize; 3]) -> bool {
    (i == 2 && k > 1) || (j + k) % 5 == 0
}

fn speed_model() -> Array3<f64> {
    Array3::from_shape_fn(SHAPE, |[i, j, k]| {
        1500.0 + 30.0 * (2.0 * pseudo_random(i * 41 + j * 13 + k) - 1.0)
    })
}

/// On an anisotropic masked grid, `weight·L·m` is the exact derivative of
/// the smoothness energy (central differences of a quadratic, up to
/// round-off), frozen voxels get no gradient, and the free gradient does not
/// see the frozen values (Chung 1997, §1.2: the masked graph has no edge to
/// them).
#[test]
fn masked_anisotropic_smoothness_gradient_is_the_energy_derivative() {
    let mask = Array3::from_shape_fn(SHAPE, frozen_at);
    let axis = GridGraph::new(SHAPE, SPACING)
        .unwrap()
        .with_frozen_view(mask.view())
        .unwrap();
    let diagonal = axis.clone().with_face_diagonals().unwrap();
    let (model, weight, h) = (speed_model(), 1e-6, 1e-3);
    for graph in [&axis, &diagonal] {
        let mut gradient = Array3::zeros(SHAPE);
        add_smoothness_gradient(graph, gradient.view_mut(), model.view(), weight);
        let scale = gradient.iter().fold(0.0_f64, |a, g| a.max(g.abs()));
        assert!(scale > 0.0);
        for (index, &analytic) in gradient.indexed_iter() {
            let mut plus = model.clone();
            plus[index] += h;
            let mut minus = model.clone();
            minus[index] -= h;
            let numeric = (smoothness_energy(graph, plus.view(), weight)
                - smoothness_energy(graph, minus.view(), weight))
                / (2.0 * h);
            assert!(
                (analytic - numeric).abs() <= 1e-6 * scale,
                "{index:?}: analytic {analytic}, finite difference {numeric}"
            );
            if frozen_at(index) {
                assert_eq!(analytic, 0.0, "frozen voxel {index:?}");
            }
        }
        let mut moved = model.clone();
        for (index, value) in moved.indexed_iter_mut().unwrap() {
            if frozen_at(index) {
                *value += 300.0;
            }
        }
        let mut moved_gradient = Array3::zeros(SHAPE);
        add_smoothness_gradient(graph, moved_gradient.view_mut(), moved.view(), weight);
        assert_eq!(
            gradient, moved_gradient,
            "smoothness couples across the mask"
        );
    }
}

/// The TV prox on an anisotropic grid (`dz = dx/4`) with a frozen plane is
/// certified, returns the frozen values unchanged, reports the objective of
/// its image, and no perturbation of the free voxels lowers the objective
/// by more than the certified gap (Chambolle 2004, eq. 2.1, strongly convex
/// primal: `F(v) ≥ F(u*) + ½‖v − u*‖²` and `F(u) ≤ F(u*) + gap`).
#[test]
fn anisotropic_masked_tv_prox_is_certified_and_keeps_frozen_values() {
    let shape = [4, 5, 6];
    let len = 4 * 5 * 6;
    let frozen: Vec<bool> = (0..len)
        .map(|v| unravel(v, shape)[1] == 2 || v % 11 == 0)
        .collect();
    let graph = GridGraph::new(shape, [1.0, 1.0, 0.25])
        .unwrap()
        .with_frozen(&frozen)
        .unwrap();
    let input: Vec<f64> = (0..len).map(|v| pseudo_random(v + 17)).collect();
    let weight = 0.05;
    let prox = TvProximal::from_graph(graph.clone()).unwrap();
    let solution = prox.apply(&input, weight, &mut Vec::new()).unwrap();
    assert!(solution.certified, "{solution:?}");
    for (voxel, _) in frozen.iter().enumerate().filter(|(_, &f)| f) {
        assert_eq!(solution.image[voxel], input[voxel], "frozen voxel {voxel}");
    }
    let objective = |image: &[f64]| {
        let view = Array::<f64, VecStorage<f64>, 3>::from_shape_vec(shape, image.to_vec()).unwrap();
        let fidelity: f64 = image.iter().zip(&input).map(|(u, f)| (u - f).powi(2)).sum();
        0.5 * fidelity + weight * tv_energy(&graph, view.view(), 0.0)
    };
    let at_solution = objective(&solution.image);
    assert!(
        (at_solution - solution.objective).abs() <= 1e-9 * at_solution.abs().max(1.0),
        "{at_solution} vs reported {}",
        solution.objective
    );
    let gap = 0.5 * solution.error_bound * solution.error_bound;
    for (trial, size) in (0..200).zip([1e-2, 1e-4].iter().cycle()) {
        let perturbed: Vec<f64> = solution
            .image
            .iter()
            .enumerate()
            .map(|(v, &u)| {
                let step = size * (2.0 * pseudo_random(trial * len + v + 5) - 1.0);
                if frozen[v] {
                    u
                } else {
                    u + step
                }
            })
            .collect();
        assert!(
            objective(&perturbed) >= at_solution - gap - 1e-12,
            "trial {trial}: perturbation lowered the objective"
        );
    }
}
