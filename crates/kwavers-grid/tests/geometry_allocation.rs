use kwavers_grid::geometry::{GeometricDomain, RectangularDomain, SphericalDomain};
use kwavers_grid::{CoordinateSystem, Grid};
use mnemosyne::counting::{measure, CountingAllocator};
use mnemosyne::Mnemosyne;
use tyche_core::Seed;

#[global_allocator]
static GLOBAL: CountingAllocator<Mnemosyne> = CountingAllocator::new(Mnemosyne);

#[test]
fn fixed_domains_allocate_only_their_output_matrix() {
    let ((rectangle, ball), construction_change) = measure(|| {
        let rectangle =
            RectangularDomain::new_3d(-1.0, 2.0, 3.0, 5.0, -4.0, -2.0).expect("valid cuboid");
        let ball = SphericalDomain::new_3d(1.0, -2.0, 3.0, 4.0).expect("valid ball");
        (rectangle, ball)
    });
    assert_eq!(construction_change.allocations, 0);
    assert_eq!(construction_change.reallocations, 0);

    assert_one_output_allocation(|| {
        rectangle
            .sample_interior(257, Seed::new(17))
            .expect("addressable rectangle output")
    });
    assert_one_output_allocation(|| {
        rectangle
            .sample_boundary(257, Seed::new(17))
            .expect("addressable rectangle boundary output")
    });
    assert_one_output_allocation(|| {
        ball.sample_interior(257, Seed::new(17))
            .expect("addressable ball output")
    });
    assert_one_output_allocation(|| {
        ball.sample_boundary(257, Seed::new(17))
            .expect("addressable ball output")
    });
}

fn assert_one_output_allocation<T>(operation: impl FnOnce() -> T) {
    let (output, change) = measure(operation);
    assert_eq!(change.allocations, 1);
    assert_eq!(change.reallocations, 0);
    std::hint::black_box(&output);
}

#[test]
fn dense_coordinates_allocate_only_the_three_outputs() {
    let mut grid = Grid::new(4, 3, 2, 0.2, 0.3, 0.4).expect("valid grid");
    grid.origin = [-1.0, 0.5, 2.0];
    let ((x, y, z), change) = measure(|| CoordinateSystem::generate_coordinate_arrays(&grid));
    assert_eq!(change.allocations, 3);
    assert_eq!(change.reallocations, 0);
    assert_eq!([x.shape(), y.shape(), z.shape()], [[4, 3, 2]; 3]);
    let expected = grid.indices_to_coordinates(3, 2, 1);
    assert_eq!(x[[3, 2, 1]].to_bits(), expected.0.to_bits());
    assert_eq!(y[[3, 2, 1]].to_bits(), expected.1.to_bits());
    assert_eq!(z[[3, 2, 1]].to_bits(), expected.2.to_bits());
}
