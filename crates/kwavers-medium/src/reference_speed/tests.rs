use super::reference_sound_speed;
use crate::heterogeneous::HeterogeneousMedium;
use crate::HomogeneousMedium;
use kwavers_grid::Grid;

#[test]
fn heterogeneous_reference_is_the_sampled_maximum() {
    let grid = Grid::new(4, 3, 2, 1e-3, 1e-3, 1e-3).unwrap();
    let mut medium = HeterogeneousMedium::new(4, 3, 2, false);
    medium.sound_speed.fill(1500.0);
    medium.density.fill(1000.0);
    medium.sound_speed[[3, 2, 1]] = 2800.0;
    assert_eq!(reference_sound_speed(&medium, &grid).unwrap(), 2800.0);
}

#[test]
fn homogeneous_reference_is_its_speed() {
    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).unwrap();
    let medium = HomogeneousMedium::new(1000.0, 1482.3, 0.0, 0.0, &grid);
    assert_eq!(reference_sound_speed(&medium, &grid).unwrap(), 1482.3);
}
