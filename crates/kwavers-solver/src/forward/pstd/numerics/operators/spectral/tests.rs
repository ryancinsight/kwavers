//! One `k_max` per PSTD solver (#1865).

use super::compute_k_operators;
use kwavers_grid::Grid;
use kwavers_math::fft::kspace_max_wavenumber;

#[test]
fn stored_k_max_is_the_gate_wavenumber() {
    // Odd x and a singleton z: the operators carry no z modes and only
    // (n − 1)/n · π/dx along x, so `π·‖1/d‖` over-counts both. The absorption
    // operators and the stability gate must see one value.
    let grid = Grid::new(9, 8, 1, 1.0e-3, 2.0e-3, 5.0e-4).unwrap();
    let (operators, k_max) = compute_k_operators(&grid);
    let gate = kspace_max_wavenumber([9, 8, 1], [1.0e-3, 2.0e-3, 5.0e-4]);
    assert_eq!(k_max, gate);
    assert_eq!(operators.k_max, gate);
}
