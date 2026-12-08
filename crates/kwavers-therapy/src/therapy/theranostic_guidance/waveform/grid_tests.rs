use super::*;

#[test]
fn padded_grid_keeps_distinct_focus_halo_and_travel_time_policies() {
    let nx = 8;
    let ny = 9;
    let step = 0.125;
    let times = Array2::from_shape_fn((nx, ny), |[x, y]| (10 * x + y) as f64);
    let midpoint = Point2 { x_m: 0.0, y_m: 0.0 };
    assert_eq!(focus_padded_cell(midpoint, nx, ny, step), (4, 4));
    assert_eq!(
        sample_travel_time(midpoint, &times, nx, ny, step).to_bits(),
        44.0_f64.to_bits()
    );
    let outside = Point2 {
        x_m: -1.0,
        y_m: 1.0,
    };
    assert_eq!(focus_padded_cell(outside, nx, ny, step), (0, 8));
    assert_eq!(point_to_padded_cell_2d(outside, nx, ny, step), (2, 6));
    assert!(sample_travel_time(outside, &times, nx, ny, step).is_infinite());
}
