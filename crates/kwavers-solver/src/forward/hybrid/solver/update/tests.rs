//! Source-injection contract of [`HybridSolver::update`] (#1423).

use crate::forward::hybrid::config::{
    HybridConfig, HybridDecompositionStrategy, HybridValidationConfig,
};
use crate::forward::hybrid::domain_decomposition::{DomainRegion, DomainType};
use crate::forward::hybrid::HybridSolver;
use kwavers_boundary::{DomainPMLBoundary, DomainPmlConfig};
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_field::mapping::UnifiedFieldType;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_signal::Signal;
use kwavers_source::{PointSource, SimpleCustomSource, Source, SourceField};
use leto::Array4;
use std::sync::Arc;

#[derive(Debug, Clone)]
struct ConstantSignal(f64);

impl Signal for ConstantSignal {
    fn amplitude(&self, _t: f64) -> f64 {
        self.0
    }

    fn frequency(&self, _t: f64) -> f64 {
        0.0
    }

    fn phase(&self, _t: f64) -> f64 {
        0.0
    }

    fn clone_box(&self) -> Box<dyn Signal> {
        Box::new(self.clone())
    }
}

const N: usize = 12;
const DX: f64 = 1.0e-3;

fn solver_with(grid: &Grid, medium: &HomogeneousMedium, regions: &[DomainRegion]) -> HybridSolver {
    let config = HybridConfig {
        decomposition_strategy: HybridDecompositionStrategy::Static,
        validation: HybridValidationConfig {
            enable_validation: false,
            ..HybridValidationConfig::default()
        },
        ..HybridConfig::default()
    };
    let mut solver = HybridSolver::new(config, grid, medium).unwrap();
    solver.regions = regions.to_vec();
    solver
}

fn point_source(index: (usize, usize, usize), amplitude: f64) -> Arc<dyn Source> {
    let position = (
        index.0 as f64 * DX,
        index.1 as f64 * DX,
        index.2 as f64 * DX,
    );
    Arc::new(PointSource::new(
        position,
        Arc::new(ConstantSignal(amplitude)),
    ))
}

/// One update from a quiescent field; returns the assembled field stack.
fn step_once(regions: &[DomainRegion], sources: &[Arc<dyn Source>]) -> Array4<f64> {
    let grid = Grid::new(N, N, N, DX, DX, DX).unwrap();
    let medium =
        HomogeneousMedium::from_minimal(DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM, &grid);
    let mut solver = solver_with(&grid, &medium, regions);
    let mut boundary =
        DomainPMLBoundary::new(DomainPmlConfig::default().with_thickness(1)).unwrap();
    let mut fields = Array4::<f64>::zeros((UnifiedFieldType::COUNT, N, N, N));
    solver
        .update(&mut fields, &medium, sources, &mut boundary, 1.0e-8, 0.0)
        .unwrap();
    fields
}

fn whole_grid(domain_type: DomainType) -> DomainRegion {
    DomainRegion::new((0, 0, 0), (N, N, N), domain_type, 1.0)
}

fn pressure_at(fields: &Array4<f64>, index: (usize, usize, usize)) -> f64 {
    fields[[
        UnifiedFieldType::Pressure.index(),
        index.0,
        index.1,
        index.2,
    ]]
}

#[test]
fn pressure_source_radiates_identically_in_every_region_type() {
    // Source 5 cells from every face of a whole-grid Hybrid region, where the
    // raised-cosine PSTD weight w(5) = 1. Before #1423 only the FDTD copy was
    // sourced, so PSTD regions and Hybrid interiors returned an all-zero field.
    let src = (6, 6, 6);
    let sources = [point_source(src, 1.0e3)];
    let fdtd = step_once(&[whole_grid(DomainType::FDTD)], &sources);
    let pstd = step_once(&[whole_grid(DomainType::PSTD)], &sources);
    let hybrid = step_once(&[whole_grid(DomainType::Hybrid)], &sources);

    for (name, fields) in [("FDTD", &fdtd), ("PSTD", &pstd), ("Hybrid", &hybrid)] {
        let p = pressure_at(fields, src);
        assert!(
            p.abs() > 1.0e2,
            "{name} region must keep the injected source, got p = {p}"
        );
    }
    // Deep in the Hybrid region the blend is pure PSTD, so it must equal the
    // PSTD-region result exactly once the source reaches both sub-solvers.
    assert_eq!(pressure_at(&hybrid, src), pressure_at(&pstd, src));
}

#[test]
fn every_source_is_injected_and_superposes() {
    let a = (4, 6, 6);
    let b = (8, 6, 6);
    let region = [whole_grid(DomainType::FDTD)];
    let only_a = step_once(&region, &[point_source(a, 1.0e3)]);
    let only_b = step_once(&region, &[point_source(b, 2.0e3)]);
    let both = step_once(&region, &[point_source(a, 1.0e3), point_source(b, 2.0e3)]);

    // The propagator is linear in the initial state, so injecting both
    // sources must give the sum of the single-source solutions.
    let p_idx = UnifiedFieldType::Pressure.index();
    for (idx, value) in both.index_axis::<3>(0, p_idx).unwrap().indexed_iter() {
        let [i, j, k] = idx;
        let expected = only_a[[p_idx, i, j, k]] + only_b[[p_idx, i, j, k]];
        assert!(
            (value - expected).abs() <= 1.0e-9 * expected.abs().max(1.0),
            "superposition broken at {idx:?}: {value} vs {expected}"
        );
    }
    assert!(pressure_at(&both, b).abs() > 1.0e2, "second source dropped");
}

#[test]
fn velocity_source_drives_its_own_component() {
    let src = (6, 6, 6);
    let (x, y, z) = (src.0 as f64 * DX, src.1 as f64 * DX, src.2 as f64 * DX);
    let source: Arc<dyn Source> = Arc::new(SimpleCustomSource::new(
        vec![(x, y, z)],
        vec![1.0],
        Arc::new(ConstantSignal(1.0e-3)),
        SourceField::VelocityX,
    ));
    let fields = step_once(&[whole_grid(DomainType::PSTD)], &[source]);
    let ux = fields
        .index_axis::<3>(0, UnifiedFieldType::VelocityX.index())
        .unwrap();
    assert!(
        ux.iter().any(|v| v.abs() > 1.0e-6),
        "velocity source must enter u_x"
    );
}

#[test]
fn update_reuses_source_mask_scratch_for_pressure_source() {
    let grid = Grid::new(6, 6, 6, DX, DX, DX).unwrap();
    let medium =
        HomogeneousMedium::from_minimal(DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM, &grid);
    let mut solver = solver_with(
        &grid,
        &medium,
        &[DomainRegion::new(
            (0, 0, 0),
            (6, 6, 6),
            DomainType::FDTD,
            1.0,
        )],
    );
    let before = solver.source_mask_scratch.as_ptr();
    let source: Arc<dyn Source> = Arc::new(PointSource::new(
        (1.0e-3, 2.0e-3, 3.0e-3),
        Arc::new(ConstantSignal(1.0)),
    ));
    let mut boundary =
        DomainPMLBoundary::new(DomainPmlConfig::default().with_thickness(1)).unwrap();
    let mut fields = Array4::<f64>::zeros((UnifiedFieldType::COUNT, grid.nx, grid.ny, grid.nz));

    solver
        .update(&mut fields, &medium, &[source], &mut boundary, 1.0e-8, 0.0)
        .unwrap();

    assert_eq!(solver.source_mask_scratch.as_ptr(), before);
    assert_eq!(solver.source_mask_scratch[[1, 2, 3]], 1.0);
    assert_eq!(
        solver.source_mask_scratch.iter().sum::<f64>(),
        1.0,
        "point-source mask must contain exactly one active cell"
    );
}

#[test]
fn construction_and_dynamic_update_decompose_the_callers_medium() {
    use crate::forward::hybrid::domain_decomposition::tests::{grid, layered};
    // #1422: `new` decomposed water instead of the caller's medium, and the
    // Dynamic update only adopted a map whose region count changed.
    let grid = grid();
    let medium = layered(&grid);
    let config = HybridConfig {
        decomposition_strategy: HybridDecompositionStrategy::Dynamic,
        validation: HybridValidationConfig {
            enable_validation: false,
            ..HybridValidationConfig::default()
        },
        ..HybridConfig::default()
    };
    let mut solver = HybridSolver::new(config, &grid, &medium).unwrap();
    let from_medium = solver.regions.clone();
    assert_eq!(from_medium[0].domain_type, DomainType::PSTD);
    assert_ne!(from_medium[1].domain_type, DomainType::PSTD);

    // A stale map with the same region count must still be replaced.
    for region in &mut solver.regions {
        region.domain_type = DomainType::FDTD;
    }
    let fields = Array4::<f64>::zeros((UnifiedFieldType::COUNT, grid.nx, grid.ny, grid.nz));
    solver.update_decomposition(&fields, &medium).unwrap();
    assert_eq!(solver.regions, from_medium);
}
