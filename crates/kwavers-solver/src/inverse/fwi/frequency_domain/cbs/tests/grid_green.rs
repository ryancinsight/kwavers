use super::*;

#[test]
fn bli_support_extends_past_the_endpoint_samples() {
    use aequitas::systems::si::quantities::Length;
    use kwavers_transducer::transducers::ElementPosition;

    let spec = GridSpec::new((3, 1, 1), 0.125).unwrap();
    let point = ElementPosition {
        x: Length::from_base(0.1875),
        y: Length::from_base(0.0),
        z: Length::from_base(0.0),
    };
    let weights = bli_weights(spec, point, BliConfig::default()).unwrap();
    let pi = std::f64::consts::PI;
    let expected = [0.4 / pi, -2.0 / (3.0 * pi), 2.0 / pi];
    assert_eq!(weights.len(), 3);
    for (i, (entry, expected)) in weights.iter().zip(expected).enumerate() {
        assert_eq!(entry.linear_index, i);
        assert!((entry.weight - expected).abs() < 1.0e-15);
    }
}

#[test]
fn bli_weights_reject_invalid_public_grid_specs() {
    let point = GridSpec::new((1, 1, 1), 0.001).unwrap().center_at(0, 0, 0);
    for dimensions in [(0, 2, 3), (usize::MAX, 2, 1)] {
        let spec = GridSpec {
            dimensions,
            spacing_m: 0.001,
        };
        assert!(bli_weights(spec, point, BliConfig::default()).is_err());
    }
}

#[test]
fn bli_weights_collapse_to_single_on_grid_voxel() {
    let grid = GridSpec::new((3, 3, 3), 0.01).unwrap();
    let point = grid.center_at(1, 1, 1);
    let weights = bli_weights(grid, point, BliConfig::default()).unwrap();

    assert_eq!((weights.len()), 1);
    assert_eq!(weights[0].linear_index, grid.linear_index(1, 1, 1));
    assert_eq!(weights[0].weight, 1.0);
}

#[test]
fn dense_green_matches_shifted_outgoing_green_for_unit_point_source() {
    let grid = GridSpec::new((2, 1, 1), 0.01).unwrap();
    let source_index = grid.linear_index(0, 0, 0);
    let receiver_index = grid.linear_index(1, 0, 0);
    let source_density = [
        Complex64::new(1.0 / grid.cell_volume_m3(), 0.0),
        Complex64::new(0.0, 0.0),
    ];
    let potential = [0.0, 0.0];
    let solution = solve_volume_field(
        grid,
        3.0,
        &potential,
        &source_density,
        CbsConfig {
            max_iterations: 4,
            relative_tolerance: 1.0e-12,
        },
    )
    .unwrap();
    let shifted = super::super::green::shifted_wavenumber(3.0, solution.epsilon);
    let expected = shifted_outgoing_green(
        grid.center_at(0, 0, 0),
        grid.center_at(1, 0, 0),
        shifted,
        grid.min_distance_m(),
    );

    assert_eq!(source_index, 0);
    assert_eq!(receiver_index, 1);
    assert!((solution.field[receiver_index] - expected).norm() <= 1.0e-10);
}

#[test]
fn shifted_wavenumber_and_green_match_exp_minus_ikr_attenuation() {
    let grid = GridSpec::new((4, 1, 1), 0.01).unwrap();
    let shifted = super::super::green::shifted_wavenumber(10.0, 20.0);
    assert!(
        shifted.re > 0.0 && shifted.im < 0.0,
        "shifted wavenumber must lie in the 4th quadrant for e^{{-i k_s r}} decay, got {shifted}"
    );
    let src = grid.center_at(0, 0, 0);
    let near = grid.center_at(1, 0, 0);
    let far = grid.center_at(3, 0, 0);
    let g_near = shifted_outgoing_green(src, near, shifted, grid.min_distance_m());
    let g_far = shifted_outgoing_green(src, far, shifted, grid.min_distance_m());
    assert!(
        g_far.norm() * 0.03 < g_near.norm() * 0.01,
        "shifted outgoing Green must attenuate exponentially with distance"
    );
}

#[test]
fn shifted_green_adjoint_satisfies_inner_product_identity() {
    let grid = GridSpec::new((2, 2, 1), 0.01).unwrap();
    let x = [
        Complex64::new(0.5, -0.25),
        Complex64::new(-1.0, 0.75),
        Complex64::new(0.125, 0.5),
        Complex64::new(0.25, -0.875),
    ];
    let y = [
        Complex64::new(-0.5, 0.75),
        Complex64::new(0.25, 0.125),
        Complex64::new(1.0, -0.5),
        Complex64::new(-0.75, -0.25),
    ];
    let gx = apply_shifted_green(grid, 3.0, 0.2, &x);
    let ghy = apply_shifted_green_adjoint(grid, 3.0, 0.2, &y);
    let lhs = inner_product(&gx, &y);
    let rhs = inner_product(&x, &ghy);

    assert!(
        (lhs - rhs).norm() <= 1.0e-12 * lhs.norm().max(rhs.norm()).max(1.0),
        "lhs={lhs}, rhs={rhs}"
    );
}
