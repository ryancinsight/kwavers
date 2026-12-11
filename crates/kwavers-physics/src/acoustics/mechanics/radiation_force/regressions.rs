use super::*;
use std::f64::consts::{FRAC_PI_4, PI, TAU};

#[test]
fn regular_derivative_has_a_removable_singularity_at_zero() {
    for n in 0..=6 {
        let expected = if n == 1 { 1.0 / 3.0 } else { 0.0 };
        assert_eq!(special::spherical_bessel_j_deriv(n, 0.0), expected);
        assert_eq!(
            special::spherical_bessel_j_deriv_complex(n, Complex64::default()),
            Complex64::new(expected, 0.0)
        );
    }
}

#[test]
fn lossless_scattering_is_unitary_at_one_wavelength_radius() {
    for model in [
        SphereModel::Rigid,
        SphereModel::PressureRelease,
        SphereModel::Fluid {
            density: 1200.0,
            sound_speed: Complex64::new(1350.0, 0.0),
        },
        glass(),
    ] {
        let s = scattering_coefficients(&model, &HostMedium::water(), TAU, 16).unwrap();
        for (n, sn) in s.into_iter().enumerate() {
            assert!(
                ((1.0 + 2.0 * sn).norm() - 1.0).abs() < 1e-12,
                "{model:?} n={n} S={sn}"
            );
        }
    }
}

fn glass() -> SphereModel {
    SphereModel::Elastic {
        density: 2500.0,
        longitudinal_speed: 5600.0,
        shear_speed: 3400.0,
    }
}

#[test]
fn regular_orders_survive_radial_nodes() {
    // Independent 85-digit Decimal series at the exact binary64 arguments,
    // 100 terms starting at x^n/(2n+1)!!, rounded once to binary64.
    let cases = [
        (
            PI,
            [
                3.8981718325193755e-17,
                std::f64::consts::FRAC_1_PI,
                0.3039635509270133,
                0.16546313031420165,
                0.06471630031847747,
                0.019935413383293576,
                0.005085730497215479,
                0.0011094844611976237,
                0.00021166759128202065,
                3.590561592858726e-05,
                5.485546590142097e-06,
                7.625619974569869e-07,
                9.726693008610753e-08,
                1.1463638671903497e-08,
                1.2557869783464555e-09,
                1.285142224043561e-10,
                1.2340794355942079e-11,
            ],
        ),
        (
            TAU,
            [
                -3.8981718325193755e-17,
                -0.15915494309189535,
                -0.0759908877317533,
                0.09868331602964633,
                0.1859324505594785,
                0.16764530125992766,
                0.10756491163864332,
                0.05490803481700172,
                0.02351836571017242,
                0.008724055838685147,
                0.0028626898900201633,
                0.0008437803385688213,
                0.00022602178062039842,
                5.5531752235387784e-05,
                1.2608346783643695e-05,
                2.6619884947893437e-06,
                5.253806657401262e-07,
            ],
        ),
        (
            3.0 * PI,
            [
                3.8981718325193755e-17,
                0.1061032953945969,
                0.033773727880779224,
                -0.08818577626504165,
                -0.09927133816134004,
                -0.006611368789304589,
                0.0915549699895838,
                0.13289706112273203,
                0.11995727201110172,
                0.08347659061497488,
                0.04832841368743407,
                0.024207292407057143,
                0.010746476742861368,
                0.004298622500417484,
                0.0015681696068333716,
                0.0005266284272399495,
                0.0001640177521042307,
            ],
        ),
    ];
    for (x, orders) in cases {
        for (n, expected) in orders.into_iter().enumerate() {
            let got = special::spherical_bessel_j(n, x);
            assert!(
                (got - expected).abs() <= 1e-12 * expected.abs(),
                "x={x} n={n} {got} vs {expected}"
            );
        }
    }
}

#[test]
fn regular_orders_cover_small_and_complex_arguments() {
    for (n, x, expected) in [
        (6, 0.0763, 1.4598058617519384e-12),
        (3, 0.0417, 6.905210312647469e-07),
        (2, 1e-80, 6.666666666666666e-162),
        (96, 1.0, 1.143812675283182e-180),
        (12, 4.493409457909064, 5.866990678789047e-06),
    ] {
        let got = special::spherical_bessel_j(n, x);
        assert!(
            (got / expected - 1.0).abs() < 1e-12,
            "n={n}, x={x}, got={got}"
        );
    }
    let z = Complex64::new(TAU, 1e-13);
    let j0 = z.sin() / z;
    let j1 = (j0 - z.cos()) / z;
    let expected = 3.0 * j1 / z - j0;
    assert!((special::spherical_bessel_j_complex(2, z) - expected).norm() < 1e-14);
    assert!((special::spherical_bessel_j_deriv(1, 1e-100) - 1.0 / 3.0).abs() < 1e-15);
}

#[test]
fn steered_vortex_on_three_mm_glass_sphere_is_finite() {
    use kwavers_source::phased_array::{wavenumber, PhaseLaw, PhasedArray};
    // Case B geometry from steered_vortex_array. Use the ideal outgoing
    // Green function of each element, not a replay of the PSTD grid.
    let host = HostMedium::water();
    let k = wavenumber(1e6, host.sound_speed);
    let centre = [0.0; 3];
    let axis = [0.0, 0.0, 1.0];
    let focus = [0.004, 0.0, 0.030];
    let array = PhasedArray::disc(centre, axis, 0.012, 0.0015);
    let law = PhaseLaw::new()
        .focusing(focus, k)
        .helical(1, centre, axis, [1.0, 0.0, 0.0]);
    let sources: Vec<_> = array
        .positions()
        .iter()
        .map(|&p| (p, law.phase(p)))
        .collect();
    assert_eq!(sources.len(), 197);
    let sampler = |offset: [f64; 3]| {
        sources
            .iter()
            .map(|(p, phase)| {
                let delta = |i: usize| focus[i] + offset[i] - p[i];
                let r = delta(0).hypot(delta(1)).hypot(delta(2));
                Complex64::from_polar(0.030 / r, k * r - phase)
            })
            .sum()
    };
    let beam =
        BeamShapeCoefficients::from_field_sampler(&sampler, 13.5 / k, k, 1.0, 16, 40, 48).unwrap();
    let result = radiation_force(&beam, &glass(), &host, 0.0015, TAU * 1e6).unwrap();
    assert!(result.force.iter().all(|f| f.is_finite()));
    assert!(result.axial_torque.is_finite() && result.absorbed_power.is_finite());
    assert!(result.scattered_power.is_finite() && result.scattered_power > 0.0);
    assert!(result.truncation_relative_change < 1e-6, "{result:?}");
}
#[test]
fn vortex_pressure_scales_field_linearly_and_observables_quadratically() {
    let model = SphereModel::Fluid {
        density: 1200.0,
        sound_speed: Complex64::new(1350.0, -50.0),
    };
    let run = |order, pressure| {
        let beam =
            BeamShapeCoefficients::bessel_vortex(order, FRAC_PI_4, 2000.0, pressure, 0.001, 8)
                .unwrap();
        let field = beam.evaluate([0.0005, 0.0, 0.0], 2000.0);
        let result = radiation_force(&beam, &model, &HostMedium::water(), 0.001, 3e6).unwrap();
        (
            field,
            [
                result.force[2],
                result.axial_torque,
                result.absorbed_power,
                result.scattered_power,
            ],
        )
    };
    for order in [-1, 1] {
        let (p, a) = run(order, 1.0);
        let (q, b) = run(order, 10.0);
        assert!((p.re - f64::from(order) * 0.331_911_893_175_029).abs() < 1e-12);
        assert!((q - 10.0 * p).norm() < 1e-12);
        for (low, high) in a.into_iter().zip(b) {
            assert!((high / low - 100.0).abs() < 1e-10);
        }
    }
}

#[test]
fn projection_rejects_unresolvable_radial_nodes() {
    for (n, kr) in [(0, PI), (0, TAU), (1, 4.493_409_457_909_064)] {
        let result = BeamShapeCoefficients::from_field_sampler(
            &|p| Complex64::from_polar(1.0, p[2]),
            kr,
            1.0,
            1.0,
            2,
            20,
            20,
        );
        assert!(
            matches!(result, Err(RadiationForceError::ProjectionSingular {n: degree, ..}) if degree == n),
            "{result:?}"
        );
    }
}

#[test]
fn projection_distinguishes_small_tails_from_nodes() {
    let beam = BeamShapeCoefficients::from_field_sampler(
        &|p| Complex64::from_polar(1.0, p[2]),
        0.5,
        1.0,
        1.0,
        12,
        28,
        28,
    )
    .unwrap();
    assert!(special::spherical_bessel_j(12, 0.5).abs() < f64::EPSILON);
    assert!((beam.get(0, 0).re - (4.0 * PI).sqrt()).abs() < 1e-12);
    let near = BeamShapeCoefficients::from_field_sampler(
        &|p| Complex64::from_polar(1.0, p[2]),
        PI + 1e-4,
        1.0,
        1.0,
        2,
        20,
        20,
    )
    .unwrap();
    assert!((near.get(0, 0) - (4.0 * PI).sqrt()).norm() < 1e-9);
}

#[test]
fn analytic_vortex_is_independent_of_sampling_radius() {
    for order in [-2, 0, 1, 3] {
        let make = |r| BeamShapeCoefficients::bessel_vortex(order, FRAC_PI_4, 1.0, 5.0, r, 10);
        assert_eq!(make(PI).unwrap(), make(1.0).unwrap());
        assert!(make(0.0).is_err());
    }
    assert!(BeamShapeCoefficients::bessel_vortex(1, f64::NAN, 1.0, 5.0, 1.0, 10).is_err());
}

#[test]
fn nonfinite_inputs_cannot_produce_successful_observables() {
    let model = SphereModel::Fluid {
        density: 1200.0,
        sound_speed: Complex64::new(1350.0, f64::NEG_INFINITY),
    };
    let host = HostMedium::water();
    let scatter = scattering_coefficients(&model, &host, 1.0, 2);
    let proj = BeamShapeCoefficients::from_field_sampler(
        &|_| Complex64::new(f64::NAN, 0.0),
        1.0,
        1.0,
        1.0,
        1,
        4,
        4,
    );
    let plane = BeamShapeCoefficients::plane_wave(4, f64::NAN);
    let result = radiation_force(&plane, &SphereModel::Rigid, &host, 1.0, 1500.0);
    assert!(matches!(
        scatter,
        Err(RadiationForceError::InvalidComplexSpeed { .. })
    ));
    assert!(matches!(proj, Err(RadiationForceError::NonFinite { .. })));
    assert!(matches!(result, Err(RadiationForceError::NonFinite { .. })));
    for beam in [
        BeamShapeCoefficients::standing_wave(4, 1.0, f64::NAN),
        BeamShapeCoefficients::plane_wave(4, f64::MAX),
    ] {
        assert!(matches!(
            radiation_force(&beam, &SphereModel::Rigid, &host, 1.0, 1500.0),
            Err(RadiationForceError::NonFinite { .. })
        ));
    }
    let zero = BeamShapeCoefficients::plane_wave(4, 0.0);
    let result = radiation_force(&zero, &SphereModel::Rigid, &host, 1.0, 1500.0).unwrap();
    assert_eq!(result.force, [0.0; 3]);
    assert_eq!(result.scattered_power, 0.0);
}
