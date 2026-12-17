//! Decomposition regression tests for #1422: the region map reflects local
//! material jumps of the medium that is decomposed.

use super::{DomainDecomposer, DomainType};
use crate::hybrid::config::HybridDecompositionStrategy;
use kwavers_grid::Grid;
use kwavers_medium::heterogeneous::{HeterogeneousFactory, HeterogeneousMedium};
use kwavers_medium::HomogeneousMedium;

const DZ: f64 = 1.0e-3;

pub(crate) fn grid() -> Grid {
    // Two 32-cell partitioner blocks along z.
    Grid::new(8, 8, 64, DZ, DZ, DZ).unwrap()
}

/// Water for z < 40 cells, soft tissue (1050 kg/m³, 1540 m/s) above, so the
/// interface lies inside the upper block only.
pub(crate) fn layered(grid: &Grid) -> HeterogeneousMedium {
    let z_interface = 40.0 * DZ;
    HeterogeneousFactory::from_layers(
        grid,
        &[
            (-1.0, z_interface - 0.5 * DZ, 1500.0, 998.2, 0.0, 0.0),
            (z_interface - 0.5 * DZ, 1.0, 1540.0, 1050.0, 0.0, 0.0),
        ],
        1.0e6,
    )
}

fn types(medium: &dyn kwavers_medium::Medium) -> Vec<DomainType> {
    DomainDecomposer::new()
        .decompose(&grid(), medium, HybridDecompositionStrategy::Dynamic)
        .unwrap()
        .iter()
        .map(|r| r.domain_type)
        .collect()
}

#[test]
fn uniform_water_blocks_are_pstd() {
    // Before #1422 the summed global mean missed 998.2 by round-off, the
    // score landed at 0.69999999999979 < 0.7, and pure water was Hybrid.
    let grid = grid();
    let water = HomogeneousMedium::from_minimal(998.2, 1500.0, &grid);
    assert_eq!(types(&water), vec![DomainType::PSTD, DomainType::PSTD]);
}

#[test]
fn only_the_block_containing_the_interface_leaves_pstd() {
    // Homogeneity used to be measured against the global mean, so both
    // internally uniform layers scored 0.69 and every block was Hybrid.
    let grid = grid();
    let medium = layered(&grid);
    let classes = types(&medium);
    assert_eq!(classes[0], DomainType::PSTD, "uniform water block");
    assert_ne!(
        classes[1],
        DomainType::PSTD,
        "block with the water/tissue interface"
    );
}
