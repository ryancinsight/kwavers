//! Tests for the hybrid coupling interface.

use super::*;
use crate::forward::hybrid::domain_decomposition::DomainType;
use kwavers_core::constants::thermodynamic::BODY_TEMPERATURE_C;
use leto::Array4;

fn test_interface() -> CouplingInterface {
    let grid = Grid::new(4, 3, 2, 1.0, 1.0, 1.0).unwrap();
    let mut interface =
        CouplingInterface::new(&grid, &grid, HybridInterpolationScheme::Linear).unwrap();
    interface.geometry.normal_direction = 0;
    interface
}

#[test]
fn extract_interface_data_reads_component_first_pressure_plane() {
    let interface = test_interface();
    let p_idx = UnifiedFieldType::Pressure.index();
    let t_idx = UnifiedFieldType::Temperature.index();
    let mut fields = Array4::<f64>::zeros((UnifiedFieldType::COUNT, 4, 3, 2));
    for i in 0..4 {
        for j in 0..3 {
            for k in 0..2 {
                fields[[p_idx, i, j, k]] = 100.0 * i as f64 + 10.0 * j as f64 + k as f64;
                fields[[t_idx, i, j, k]] = -10_000.0;
            }
        }
    }

    let region = DomainRegion::new((1, 0, 0), (4, 3, 2), DomainType::PSTD, 1.0);
    let data = interface.extract_interface_data(&fields, &region).unwrap();

    assert_eq!(data.shape(), [3, 3, 2]);
    assert_eq!(data[[0, 2, 1]], fields[[p_idx, 1, 2, 1]]);
    assert_eq!(data[[1, 2, 1]], 0.0);
    assert_eq!(fields[[t_idx, 1, 2, 1]], -10_000.0);
}

#[test]
fn apply_to_target_writes_component_first_pressure_plane_only() {
    let interface = test_interface();
    let p_idx = UnifiedFieldType::Pressure.index();
    let t_idx = UnifiedFieldType::Temperature.index();
    let mut fields = Array4::<f64>::zeros((UnifiedFieldType::COUNT, 4, 3, 2));
    fields.index_axis_mut::<3>(0, t_idx).unwrap().fill(25.0);
    let mut data = Array3::<f64>::zeros((2, 3, 2));
    for j in 0..3 {
        for k in 0..2 {
            data[[0, j, k]] = 10.0 * j as f64 + k as f64;
            data[[1, j, k]] = 999.0;
        }
    }

    let region = DomainRegion::new((2, 0, 0), (4, 3, 2), DomainType::FDTD, 1.0);
    interface
        .apply_to_target(&mut fields, &data, &region)
        .unwrap();

    for j in 0..3 {
        for k in 0..2 {
            assert_eq!(fields[[p_idx, 2, j, k]], data[[0, j, k]]);
            assert_eq!(fields[[p_idx, 3, j, k]], 0.0);
            assert_eq!(fields[[t_idx, 2, j, k]], 25.0);
        }
    }
}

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
