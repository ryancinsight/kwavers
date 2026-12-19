//! Regularization weights with units and the rescaled grid graph
//! (kwavers#1926, #1876).

use super::{add_smoothness_gradient, add_tv_gradient, GridGraph, RegularizationWeight};
use leto::Array3;

fn model(shape: [usize; 3]) -> Array3<f64> {
    Array3::from_shape_fn(shape, |[i, j, k]| {
        let (a, b, c) = (i as f64 * 0.9, j as f64 * 0.4, k as f64 * 0.6);
        1500.0 + 30.0 * (a.sin() + (b + 0.3 * a).cos() + (c - 0.2 * b).sin())
    })
}

fn masked(spacing: [f64; 3]) -> GridGraph<3> {
    let frozen = Array3::from_shape_fn([5, 4, 6], |[i, j, k]| (i + 2 * j + k) % 5 == 0);
    GridGraph::new([5, 4, 6], spacing)
        .and_then(|graph| graph.with_face_diagonals())
        .and_then(|graph| graph.with_frozen_view(frozen.view()))
        .unwrap_or_else(|e| panic!("graph: {e}"))
}

/// `with_spacing` keeps the stencil and the frozen edges and only rebuilds
/// the scales: rescaling a physically built masked graph to unit spacing
/// gives the graph built on unit spacing, bit for bit.
#[test]
fn with_spacing_rescales_without_touching_edges() {
    let physical = masked([5e-4, 1e-3, 2.5e-4]);
    let unit = masked([1.0; 3]);
    let rescaled = physical
        .clone()
        .with_spacing([1.0; 3])
        .unwrap_or_else(|e| panic!("rescale: {e}"));
    assert_eq!(rescaled.spacing(), [1.0; 3]);
    let m = model([5, 4, 6]);
    for graph in [&unit, &rescaled] {
        assert_eq!(graph.laplacian_bound(), unit.laplacian_bound());
    }
    let (mut a, mut b) = (Array3::zeros([5, 4, 6]), Array3::zeros([5, 4, 6]));
    add_tv_gradient(&unit, a.view_mut(), m.view(), 0.3, 1e-2);
    add_tv_gradient(&rescaled, b.view_mut(), m.view(), 0.3, 1e-2);
    assert_eq!(a, b);
    assert!(physical.clone().with_spacing([1.0, 0.0, 1.0]).is_err());
}

/// On an isotropic grid a per-cell weight `w` is the physical weight
/// `w·h²` for smoothness and `w·h` (with `ε → ε/h`) for TV.
#[test]
fn per_cell_weight_has_its_isotropic_physical_equivalent() {
    let h = 5e-4;
    let shape = [5, 4, 6];
    let m = model(shape);
    let per_cell = RegularizationWeight::PerCell(0.01);
    assert_eq!(per_cell.spacing([h; 3]), [1.0; 3]);
    assert_eq!(RegularizationWeight::Physical(2.0).spacing([h; 3]), [h; 3]);
    let unit = masked(per_cell.spacing([h; 3]));
    let physical = masked([h; 3]);

    let (mut want, mut got) = (Array3::zeros(shape), Array3::zeros(shape));
    add_smoothness_gradient(&unit, want.view_mut(), m.view(), per_cell.value());
    let w = per_cell.physical_equivalent(h, 2);
    add_smoothness_gradient(&physical, got.view_mut(), m.view(), w);
    for (index, &g) in got.indexed_iter() {
        assert!((g - want[index]).abs() <= 1e-12 * (1.0 + want[index].abs()));
    }

    let epsilon = 1e-2;
    let (mut want, mut got) = (Array3::zeros(shape), Array3::zeros(shape));
    add_tv_gradient(&unit, want.view_mut(), m.view(), per_cell.value(), epsilon);
    let w = per_cell.physical_equivalent(h, 1);
    add_tv_gradient(&physical, got.view_mut(), m.view(), w, epsilon / (h * h));
    for (index, &g) in got.indexed_iter() {
        assert!((g - want[index]).abs() <= 1e-10 * (1.0 + want[index].abs()));
    }
}

#[test]
fn weight_accessors() {
    let w = RegularizationWeight::Physical(3.0);
    assert_eq!(w.scaled(0.5), RegularizationWeight::Physical(1.5));
    assert!(w.is_physical() && w.is_active());
    assert_eq!(w.physical_equivalent(1e-3, 2), 3.0);
    assert!(!RegularizationWeight::default().is_active());
    assert_eq!(RegularizationWeight::default(), RegularizationWeight::OFF);
}
