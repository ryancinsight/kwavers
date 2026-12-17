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

fn pressure_plane_sum(fields: &Array4<f64>, x: usize) -> f64 {
    let p_idx = UnifiedFieldType::Pressure.index();
    let mut sum = 0.0;
    for j in 0..3 {
        for k in 0..2 {
            sum += fields[[p_idx, x, j, k]];
        }
    }
    sum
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

#[test]
fn apply_coupling_carries_source_integral_into_target_plane() {
    let mut interface = test_interface();
    let grid = Grid::new(4, 3, 2, 1.0, 1.0, 1.0).unwrap();
    let p_idx = UnifiedFieldType::Pressure.index();
    let t_idx = UnifiedFieldType::Temperature.index();
    let mut fields = Array4::<f64>::zeros((UnifiedFieldType::COUNT, 4, 3, 2));
    fields
        .index_axis_mut::<3>(0, t_idx)
        .expect("invariant: axis 0 in range for Array4")
        .fill(BODY_TEMPERATURE_C);

    let mut value = 1.0;
    for j in 0..3 {
        for k in 0..2 {
            fields[[p_idx, 0, j, k]] = value;
            value += 1.0;
            fields[[p_idx, 2, j, k]] = 20.0 + 2.0 * j as f64 + k as f64;
        }
    }

    let source_sum = pressure_plane_sum(&fields, 0);
    let regions = [
        DomainRegion::new((0, 0, 0), (2, 3, 2), DomainType::PSTD, 1.0),
        DomainRegion::new((2, 0, 0), (4, 3, 2), DomainType::FDTD, 1.0),
    ];

    interface
        .apply_coupling(&mut fields, &regions, &grid)
        .unwrap();

    // The target plane receives the source interface integral (#1420); it
    // used to keep its own pre-coupling integral (135) instead of 21.
    let target_sum_after = pressure_plane_sum(&fields, 2);
    assert!((target_sum_after - source_sum).abs() < 1e-9);
    assert_eq!(fields[[t_idx, 2, 1, 1]], BODY_TEMPERATURE_C);
    assert_eq!(fields[[p_idx, 3, 1, 1]], 0.0);

    let metrics = interface.quality_metrics();
    assert!(metrics.conservation_error.abs() < 1e-9);
    assert!(metrics.interpolation_error.is_finite());
    assert_eq!(metrics.time, 0.0);
}

#[test]
fn apply_coupling_lets_a_wave_enter_a_quiescent_target() {
    let mut interface = test_interface();
    let grid = Grid::new(4, 3, 2, 1.0, 1.0, 1.0).unwrap();
    let p_idx = UnifiedFieldType::Pressure.index();
    let mut fields = Array4::<f64>::zeros((UnifiedFieldType::COUNT, 4, 3, 2));
    for j in 0..3 {
        for k in 0..2 {
            fields[[p_idx, 0, j, k]] = 1.0e5 * (j as f64 - 1.0) + 2.0e4;
        }
    }
    let regions = [
        DomainRegion::new((0, 0, 0), (2, 3, 2), DomainType::PSTD, 1.0),
        DomainRegion::new((2, 0, 0), (4, 3, 2), DomainType::FDTD, 1.0),
    ];

    interface
        .apply_coupling(&mut fields, &regions, &grid)
        .unwrap();

    let source_energy: f64 = (0..3)
        .flat_map(|j| (0..2).map(move |k| (j, k)))
        .map(|(j, k)| fields[[p_idx, 0, j, k]].powi(2))
        .sum();
    let target_energy: f64 = (0..3)
        .flat_map(|j| (0..2).map(move |k| (j, k)))
        .map(|(j, k)| fields[[p_idx, 2, j, k]].powi(2))
        .sum();
    assert!(
        (target_energy - source_energy).abs() <= 1e-9 * source_energy,
        "quiet target must receive the source energy: {target_energy} vs {source_energy}"
    );
    assert!((pressure_plane_sum(&fields, 2) - 6.0 * 2.0e4).abs() < 1e-6);
}
