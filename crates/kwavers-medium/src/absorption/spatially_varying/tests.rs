use super::*;
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_core::constants::thermodynamic::BODY_TEMPERATURE_K;
use kwavers_core::error::KwaversResult;
use kwavers_core::test_support::assert_rejects;
use leto::Array3;

#[test]
fn test_uniform_absorption() -> KwaversResult<()> {
    let absorption = SpatiallyVaryingAbsorption::uniform(10, 10, 10, 0.5, 1.1)?;

    let alpha = absorption.absorption_at_point(5, 5, 5, MHZ_TO_HZ);
    assert!((alpha - 0.5).abs() < 1e-10);

    Ok(())
}

#[test]
fn test_frequency_dependence() -> KwaversResult<()> {
    let absorption = SpatiallyVaryingAbsorption::uniform(5, 5, 5, 1.0, 1.5)?;

    let alpha_1mhz = absorption.absorption_at_point(0, 0, 0, MHZ_TO_HZ);
    let alpha_2mhz = absorption.absorption_at_point(0, 0, 0, 2.0 * MHZ_TO_HZ);

    let expected_ratio = 2.0_f64.powf(1.5);
    let actual_ratio = alpha_2mhz / alpha_1mhz;

    assert!((actual_ratio - expected_ratio).abs() < 1e-10);

    Ok(())
}

#[test]
fn test_spherical_inclusion() -> KwaversResult<()> {
    let mut absorption = SpatiallyVaryingAbsorption::uniform(20, 20, 20, 0.5, 1.0)?;

    absorption.add_spherical_inclusion((0.5, 0.5, 0.5), 0.3, 2.0, 1.5, 0.1, 0.1, 0.1);

    let alpha_center = absorption.absorption_at_point(5, 5, 5, MHZ_TO_HZ);
    assert!((alpha_center - 2.0).abs() < 1e-10);

    let alpha_far = absorption.absorption_at_point(15, 15, 15, MHZ_TO_HZ);
    assert!((alpha_far - 0.5).abs() < 1e-10);

    Ok(())
}

#[test]
fn test_compute_absorption_field() -> KwaversResult<()> {
    let absorption = SpatiallyVaryingAbsorption::uniform(8, 8, 8, 0.75, 1.1)?;

    let field = absorption.compute_absorption_field(2.0 * MHZ_TO_HZ);

    let expected = 0.75 * 2.0_f64.powf(1.1);
    for &val in field.iter() {
        assert!((val - expected).abs() < 1e-10);
    }

    Ok(())
}

#[test]
fn test_phase_velocity_field_kramers_kronig() -> KwaversResult<()> {
    let absorption = SpatiallyVaryingAbsorption::uniform(4, 4, 4, 0.75, 1.1)?;
    let c0_field = Array3::from_elem([4, 4, 4], 1540.0);

    let c = absorption.phase_velocity_field(MHZ_TO_HZ, &c0_field)?;
    assert_eq!(
        c,
        absorption.phase_velocity_field_with_speed_reference(MHZ_TO_HZ, 0.0, &c0_field)?
    );
    assert_eq!(
        absorption.phase_velocity_field_with_speed_reference(MHZ_TO_HZ, MHZ_TO_HZ, &c0_field)?,
        c0_field
    );
    for &val in c.iter() {
        assert!(
            (val - 1_541.789_429_8).abs() < 1e-8,
            "phase velocity should be ≈ 1541.79 m/s, got {val}"
        );
    }

    Ok(())
}

#[test]
fn voxel_phase_velocity_is_continuous_at_exponent_one() -> KwaversResult<()> {
    let alpha = Array3::from_shape_vec([2, 3, 1], vec![0.75, 0.75, 0.75, 1.2, 2.0, 0.4]).unwrap();
    let gamma =
        Array3::from_shape_vec([2, 3, 1], vec![0.999_998, 1.0, 1.000_002, 2.0, 1.5, 0.8]).unwrap();
    let c_ref = Array3::from_shape_vec(
        [2, 3, 1],
        vec![1540.0, 1540.0, 1540.0, 1560.0, 1480.0, 1500.0],
    )
    .unwrap();
    let absorption = SpatiallyVaryingAbsorption::new(alpha, gamma, MHZ_TO_HZ)?;

    let center =
        absorption.phase_velocity_field_with_speed_reference(MHZ_TO_HZ, MHZ_TO_HZ, &c_ref)?;
    assert_eq!(center, c_ref);

    // Reference values from the referenced slowness equation, including the
    // separate logarithmic expression at γ=1.
    for (frequency, expected) in [
        (
            0.5 * MHZ_TO_HZ,
            [
                1_539.875_091_068,
                1_539.875_091_155,
                1_539.875_091_241,
                1560.0,
                1_479.795_815_414,
                1_499.934_449_835,
            ],
        ),
        (
            2.0 * MHZ_TO_HZ,
            [
                1_540.124_929_025,
                1_540.124_929_111,
                1_540.124_929_198,
                1560.0,
                1_480.288_856_821,
                1_500.057_069_398,
            ],
        ),
    ] {
        let speeds =
            absorption.phase_velocity_field_with_speed_reference(frequency, MHZ_TO_HZ, &c_ref)?;
        for (&value, expected) in speeds.iter().zip(expected) {
            assert!(
                (value - expected).abs() < 1e-8,
                "got {value}, expected {expected}"
            );
        }
    }

    Ok(())
}

#[test]
fn voxel_phase_velocity_uses_configured_temperature_and_speed_reference() -> KwaversResult<()> {
    let temperature = Array3::from_shape_vec(
        [2, 1, 1],
        vec![BODY_TEMPERATURE_K, BODY_TEMPERATURE_K + 10.0],
    )
    .unwrap();
    let absorption = SpatiallyVaryingAbsorption::uniform(2, 1, 1, 0.75, 1.0)?
        .with_temperature_dependence(temperature, 0.01)?;
    let c_ref = Array3::from_elem([2, 1, 1], 1540.0);
    let speeds = absorption.phase_velocity_field_with_speed_reference(
        4.0 * MHZ_TO_HZ,
        2.0 * MHZ_TO_HZ,
        &c_ref,
    )?;
    let slowness_drop = |speed: f64| c_ref[[0, 0, 0]].recip() - speed.recip();
    let cold_drop = slowness_drop(speeds[[0, 0, 0]]);
    let hot_drop = slowness_drop(speeds[[1, 0, 0]]);
    assert!((speeds[[0, 0, 0]] - 1_540.124_929_111).abs() < 1e-8);
    assert!((hot_drop / cold_drop - 1.1).abs() < 1e-10);

    Ok(())
}

#[test]
fn voxel_phase_velocity_rejects_undefined_or_nonpositive_slowness() -> KwaversResult<()> {
    let c_ref = Array3::from_elem([1, 1, 1], 1540.0);
    let linear = SpatiallyVaryingAbsorption::uniform(1, 1, 1, 0.75, 1.0)?;
    let strong_loss = SpatiallyVaryingAbsorption::uniform(1, 1, 1, 1.0e6, 1.5)?;
    for result in [
        linear.phase_velocity_field(f64::NAN, &c_ref),
        linear.phase_velocity_field(MHZ_TO_HZ, &c_ref),
        linear.phase_velocity_field_with_speed_reference(MHZ_TO_HZ, 0.0, &c_ref),
        strong_loss.phase_velocity_field(2.0 * MHZ_TO_HZ, &c_ref),
    ] {
        assert_rejects(result, "must yield a finite, positive phase velocity");
    }

    Ok(())
}

#[test]
fn test_temperature_dependence() -> KwaversResult<()> {
    let absorption = SpatiallyVaryingAbsorption::uniform(5, 5, 5, 1.0, 1.0)?;

    let mut temp_field = Array3::from_elem([5, 5, 5], BODY_TEMPERATURE_K);
    temp_field[[2, 2, 2]] = 320.15;

    let absorption = absorption.with_temperature_dependence(temp_field, 0.01)?;

    let alpha_ref = absorption.absorption_at_point(0, 0, 0, MHZ_TO_HZ);
    let alpha_hot = absorption.absorption_at_point(2, 2, 2, MHZ_TO_HZ);

    let expected_ratio = 1.1;
    let actual_ratio = alpha_hot / alpha_ref;

    assert!((actual_ratio - expected_ratio).abs() < 1e-10);

    Ok(())
}

#[test]
fn test_validation() -> KwaversResult<()> {
    let good = SpatiallyVaryingAbsorption::uniform(3, 3, 3, 0.5, 1.2)?;
    good.validate().unwrap();

    let mut bad_alpha = Array3::from_elem([3, 3, 3], 0.5);
    bad_alpha[[1, 1, 1]] = -0.1;
    let bad =
        SpatiallyVaryingAbsorption::new(bad_alpha, Array3::from_elem([3, 3, 3], 1.0), MHZ_TO_HZ);
    assert_rejects(bad, "alpha_0_field contains negative or non-finite values");

    Ok(())
}

#[test]
fn test_statistics() -> KwaversResult<()> {
    let mut absorption = SpatiallyVaryingAbsorption::uniform(10, 10, 10, 1.0, 1.2)?;
    absorption.set_region(0..5, 0..5, 0..5, 0.5, 1.0)?;
    absorption.set_region(5..10, 5..10, 5..10, 2.0, 1.5)?;

    let stats = absorption.statistics();

    assert!((stats.alpha_0_min - 0.5).abs() < 1e-10);
    assert!((stats.alpha_0_max - 2.0).abs() < 1e-10);
    assert!((stats.gamma_min - 1.0).abs() < 1e-10);
    assert!((stats.gamma_max - 1.5).abs() < 1e-10);

    Ok(())
}
