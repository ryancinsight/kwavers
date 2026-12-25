//! Tests for the hybrid coupling interface (#1844).

use super::*;
use crate::forward::hybrid::domain_decomposition::DomainType;
use kwavers_core::constants::thermodynamic::BODY_TEMPERATURE_C;
use leto::Array4;

fn interface_for(grid: &Grid) -> CouplingInterface {
    CouplingInterface::new(grid, grid, HybridInterpolationScheme::Linear).unwrap()
}

fn region(start: (usize, usize, usize), end: (usize, usize, usize)) -> DomainRegion {
    DomainRegion::new(start, end, DomainType::PSTD, 1.0)
}

/// Field stack whose pressure is `p(i, j, k)` and whose temperature is body
/// temperature.
fn stack(shape: [usize; 3], p: impl Fn(usize, usize, usize) -> f64) -> Array4<f64> {
    let [nx, ny, nz] = shape;
    let (p_idx, t_idx) = (
        UnifiedFieldType::Pressure.index(),
        UnifiedFieldType::Temperature.index(),
    );
    let mut fields = Array4::<f64>::zeros((UnifiedFieldType::COUNT, nx, ny, nz));
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                fields[[p_idx, i, j, k]] = p(i, j, k);
                fields[[t_idx, i, j, k]] = BODY_TEMPERATURE_C;
            }
        }
    }
    fields
}

fn assert_unchanged(before: &Array4<f64>, after: &Array4<f64>) {
    for (idx, &value) in after.indexed_iter() {
        let expected = before[idx];
        assert!(
            (value - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "coupling changed {idx:?}: {expected} -> {value}"
        );
    }
}

#[test]
fn shared_face_lies_between_the_last_and_first_planes_of_the_pair() {
    let shape = [12, 10, 9];
    let lower = region((0, 1, 2), (6, 9, 8));
    let upper = region((6, 0, 0), (12, 10, 9));
    let face = SharedFace::between(&upper, &lower, shape).unwrap();
    assert_eq!((face.axis, face.lower_plane, face.upper_plane), (0, 5, 6));
    // One trace sample per cell of the 8 × 6 tangential overlap.
    assert_eq!(face.trace_shape(), [1, 8, 6]);

    // Along y, with a partial overlap in x.
    let below = region((0, 0, 0), (8, 4, 9));
    let above = region((4, 4, 0), (12, 10, 9));
    let face = SharedFace::between(&below, &above, shape).unwrap();
    assert_eq!((face.axis, face.lower_plane, face.upper_plane), (1, 3, 4));
    assert_eq!(face.trace_shape(), [4, 1, 9]);
}

#[test]
fn regions_touching_on_an_edge_or_separated_share_no_face() {
    let shape = [12, 12, 12];
    let a = region((0, 0, 0), (6, 6, 12));
    // Edge contact: adjacent in x but disjoint in y.
    assert!(SharedFace::between(&a, &region((6, 6, 0), (12, 12, 12)), shape).is_none());
    // A one-plane gap.
    assert!(SharedFace::between(&a, &region((7, 0, 0), (12, 6, 12)), shape).is_none());
}

/// The hybrid's sub-solvers share one grid, so the halo each side reads is
/// the neighbour's own face plane and the coupling must leave both traces
/// intact. Before #1844 plane 0 here was copied onto plane 2, the first plane
/// of `regions[1]`, two planes from the face at 1 | 2; the previous version
/// of this test asserted exactly that copy (#1420).
#[test]
fn apply_coupling_preserves_both_traces_of_a_conforming_face() {
    let grid = Grid::new(4, 3, 2, 1.0, 1.0, 1.0).unwrap();
    let mut interface = interface_for(&grid);
    let before = stack([4, 3, 2], |i, j, k| {
        [1.0, 7.0, 20.0, -3.0][i] + 2.0 * j as f64 + (k * k) as f64
    });
    let mut fields = before.clone();
    let regions = [region((0, 0, 0), (2, 3, 2)), region((2, 0, 0), (4, 3, 2))];

    interface
        .apply_coupling(&mut fields, &regions, &grid)
        .unwrap();

    assert_unchanged(&before, &fields);
    let metrics = interface.quality_metrics();
    assert!(metrics.conservation_error.abs() < 1e-9);
    assert!(metrics.interpolation_error.abs() < 1e-9);
}

/// A non-square 8 × 6 face inside a larger grid, between three regions along
/// x: the old coordinate path laid ⌊√48⌋² = 36 points over the full-grid
/// extent and scrambled such a trace, and the third region was never coupled.
#[test]
fn every_adjacent_pair_transfers_a_linear_field_exactly() {
    let shape = [12, 10, 9];
    let grid = Grid::new(12, 10, 9, 1.0e-3, 1.0e-3, 1.0e-3).unwrap();
    let mut interface = interface_for(&grid);
    let before = stack(shape, |i, j, k| {
        100.0 * i as f64 + 10.0 * j as f64 + k as f64 + 0.5
    });
    let mut fields = before.clone();
    let regions = [
        region((0, 1, 2), (4, 9, 8)),
        region((4, 1, 2), (8, 9, 8)),
        region((8, 1, 2), (12, 9, 8)),
    ];

    interface
        .apply_coupling(&mut fields, &regions, &grid)
        .unwrap();

    assert_unchanged(&before, &fields);
}

/// Assembly already put each owner's trace on both face planes, so a
/// coupling step must leave them bit-identical whatever the field's scale.
/// Before the identity transfer was skipped, the conservation rescale wiped a
/// 1e-3 Pa variation on a 1e6 Pa mean (cancellation in `Σs² − N·m²`) and
/// flattened 1e-7 Pa traces to their mean (an absolute 1e-10 Pa² floor).
#[test]
fn small_variations_on_the_face_planes_survive_a_coupling_step() {
    let grid = Grid::new(4, 6, 5, 1.0e-3, 1.0e-3, 1.0e-3).unwrap();
    let regions = [region((0, 0, 0), (2, 6, 5)), region((2, 0, 0), (4, 6, 5))];
    for (mean, variation) in [(1.0e6, 1.0e-3), (0.0, 1.0e-7)] {
        let mut interface = interface_for(&grid);
        let before = stack([4, 6, 5], |i, j, k| {
            mean + variation * ((i * 31 + j * 7 + k * 3) % 11) as f64
        });
        let mut fields = before.clone();
        interface
            .apply_coupling(&mut fields, &regions, &grid)
            .unwrap();
        for (idx, &value) in fields.indexed_iter() {
            assert_eq!(
                value, before[idx],
                "mean {mean} Pa, variation {variation} Pa: coupling changed {idx:?}"
            );
        }
    }
}

/// Regression test for #1852: `TransferOperators::from_grids` must cover the
/// full rectangular face (not `⌊√N⌋²`), write to the interface plane index
/// (not always 0), use unit weights (not `1/N`), and assign instead of
/// accumulating across repeated calls.
#[test]
fn transfer_operators_from_grids_covers_non_square_face_without_accumulation() {
    let source_grid = Grid::new(4, 6, 3, 1.0, 1.0, 1.0).unwrap();
    let target_grid = Grid::new(4, 6, 5, 1.0, 1.0, 1.0).unwrap();
    let geometry = InterfaceGeometry::from_grids(&source_grid, &target_grid).unwrap();
    assert_eq!(geometry.normal_direction, 2);

    let transfer = TransferOperators::from_grids(&geometry, &source_grid, &target_grid).unwrap();
    let mut source = Array3::<f64>::zeros((4, 6, 3));
    for i in 0..4 {
        for j in 0..6 {
            source[[i, j, 2]] = 10.0 + (i * 6 + j) as f64;
        }
    }
    let mut target = Array3::<f64>::zeros((4, 6, 5));

    // Apply twice to verify assignment (no accumulation).
    transfer.apply(&source, &mut target).unwrap();
    transfer.apply(&source, &mut target).unwrap();

    for i in 0..4 {
        for j in 0..6 {
            assert_eq!(
                target[[i, j, 2]],
                source[[i, j, 2]],
                "non-square face point ({i}, {j}, 2) mismatch"
            );
            assert_eq!(
                target[[i, j, 0]],
                0.0,
                "plane 0 must not be overwritten when interface is at plane 2"
            );
        }
    }
}

#[test]
fn get_interface_coords_matches_full_non_square_face() {
    let source_grid = Grid::new(4, 6, 3, 1.0, 1.0, 1.0).unwrap();
    let target_grid = Grid::new(4, 6, 3, 1.0, 1.0, 1.0).unwrap();
    let interface = CouplingInterface::new(
        &source_grid,
        &target_grid,
        HybridInterpolationScheme::Linear,
    )
    .unwrap();
    let coords = interface.get_interface_coords(true).unwrap();
    assert_eq!(coords.len(), 4 * 6);
}

#[test]
fn transfer_operators_from_grids_handles_x_and_y_normals_and_mismatched_spacing() {
    // X-normal face (normal_direction = 0) with non-square (ny=5, nz=3)
    let src_x = Grid::new(3, 5, 3, 1.0, 1.0, 1.0).unwrap();
    let tgt_x = Grid::new(6, 5, 3, 0.5, 1.0, 1.0).unwrap();
    let geom_x = InterfaceGeometry::from_grids(&src_x, &tgt_x).unwrap();
    assert_eq!(geom_x.normal_direction, 0);
    let tx = TransferOperators::from_grids(&geom_x, &src_x, &tgt_x).unwrap();
    let mut sx = Array3::<f64>::zeros((3, 5, 3));
    for j in 0..5 {
        for k in 0..3 {
            sx[[2, j, k]] = 1.0 + (j * 3 + k) as f64;
        }
    }
    let mut dx = Array3::<f64>::zeros((6, 5, 3));
    tx.apply(&sx, &mut dx).unwrap();
    for j in 0..5 {
        for k in 0..3 {
            assert_eq!(dx[[5, j, k]], sx[[2, j, k]]);
        }
    }

    // Y-normal face (normal_direction = 1) with plane_position = 0.0
    let src_y = Grid::new(4, 3, 5, 1.0, 1.0, 1.0).unwrap();
    let tgt_y = Grid::new(4, 3, 5, 1.0, 1.0, 1.0).unwrap();
    let mut geom_y = InterfaceGeometry::from_grids(&src_y, &tgt_y).unwrap();
    geom_y.normal_direction = 1;
    geom_y.plane_position = 0.0;
    let ty = TransferOperators::from_grids(&geom_y, &src_y, &tgt_y).unwrap();
    let mut sy = Array3::<f64>::zeros((4, 3, 5));
    for i in 0..4 {
        for k in 0..5 {
            sy[[i, 0, k]] = 20.0 + (i * 5 + k) as f64;
        }
    }
    let mut dy = Array3::<f64>::zeros((4, 3, 5));
    ty.apply(&sy, &mut dy).unwrap();
    for i in 0..4 {
        for k in 0..5 {
            assert_eq!(dy[[i, 0, k]], sy[[i, 0, k]]);
        }
    }
}
