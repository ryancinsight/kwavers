use super::*;

/// ## Theorem
/// The k-Wave profile uses the per-axis damping scale and polynomial order.
#[test]
fn target_reflection_does_not_enter_the_profile() {
    let grid = Grid::new(32, 32, 32, 1e-4, 1e-4, 1e-4).expect("grid");
    let dt = 1e-8;

    let build = |r0: f64| {
        let config = CPMLConfig {
            target_reflection: r0,
            ..CPMLConfig::default()
        };
        CPMLProfiles::new(&config, &grid, SOUND_SPEED_WATER_SIM, dt).expect("profiles")
    };

    let loose = build(1e-3);
    let tight = build(1e-12);

    for (axis, (a, b)) in [
        (0, (&loose.sigma_x, &tight.sigma_x)),
        (1, (&loose.sigma_y, &tight.sigma_y)),
        (2, (&loose.sigma_z, &tight.sigma_z)),
    ] {
        assert_eq!(
            a.as_slice(),
            b.as_slice(),
            "sigma on axis {axis} must be independent of target_reflection"
        );
    }
    assert_eq!(loose.b_x.as_slice(), tight.b_x.as_slice());
    assert_eq!(loose.a_x.as_slice(), tight.a_x.as_slice());
    assert_eq!(loose.b_x_sgx.as_slice(), tight.b_x_sgx.as_slice());
    assert_eq!(loose.a_x_sgx.as_slice(), tight.a_x_sgx.as_slice());
}

#[test]
fn reflection_uses_realized_conductivity() {
    let dx = 0.001;
    let c = SOUND_SPEED_WATER_SIM;
    let mut config = CPMLConfig::default()
        .with_pml_size(4, 9, 0)
        .with_alpha_xyz(3.0, 1.0, 8.0);
    config.polynomial_order = 2.5;
    let profiles = CPMLProfiles::new(
        &config,
        &Grid::new(32, 32, 1, dx, dx, dx).expect("valid grid"),
        c,
        1e-7,
    )
    .expect("valid profile");

    for (dim, cells, wall_sigma) in [(0, 4.0, profiles.sigma_x[0]), (1, 9.0, profiles.sigma_y[0])] {
        // Collino–Tsogka round-trip attenuation through the continuous
        // polynomial using the wall conductivity produced by the kernel.
        let normal = (-2.0 * wall_sigma * (cells * dx) / ((2.5 + 1.0) * c)).exp();
        let estimate = config
            .theoretical_reflection_for_dimension(dim, 1.0, dx, c)
            .unwrap();
        assert!(
            (estimate - normal).abs() < 1e-12,
            "axis {dim}: profile predicts {normal:e}, got {estimate:e}"
        );
        let oblique = config
            .theoretical_reflection_for_dimension(dim, 0.5, dx, c)
            .unwrap();
        assert!((oblique - normal.sqrt()).abs() < 1e-12);
    }

    let expected_y = (-2.0_f64 * 9.0 / 3.5).exp();
    assert!((config.theoretical_reflection(1.0, dx, c) - expected_y).abs() < 1e-12);
    let prior = config.theoretical_reflection(1.0, dx, c);
    config.target_reflection = 1e-3;
    assert_eq!(config.theoretical_reflection(1.0, dx, c), prior);
}

#[test]
fn reflection_is_unattenuated_at_grazing_or_without_a_layer() {
    let config = CPMLConfig::default().with_pml_size(4, 9, 0);
    assert_eq!(config.theoretical_reflection(0.0, 0.001, 1500.0), 1.0);
    assert_eq!(
        config
            .theoretical_reflection_for_dimension(2, 1.0, 0.001, 1500.0)
            .unwrap(),
        1.0
    );
}
