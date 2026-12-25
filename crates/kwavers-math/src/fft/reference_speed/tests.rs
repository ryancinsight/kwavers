//! `c_ref` policy: the maximum of `c0`, refusing what a fold would hide.

use super::kspace_reference_speed;

#[test]
fn reference_speed_is_the_maximum_sample() {
    // k-Wave `kspaceFirstOrder*`: `c_ref = max(c0(:))` by default.
    let c0 = [1480.0_f64, 3200.0, 1540.0, 2900.0];
    assert_eq!(kspace_reference_speed(c0).unwrap(), 3200.0);
}

#[test]
fn uniform_field_gives_its_speed_exactly() {
    // The mean of 16³ cells of 1482.3 m/s lands one ulp below 1482.3; the
    // maximum does not round.
    let c0 = vec![1482.3_f64; 16 * 16 * 16];
    assert_eq!(kspace_reference_speed(c0).unwrap(), 1482.3);
}

#[test]
fn single_precision_samples_widen_without_loss() {
    let c0 = [1500.0_f32, 1540.5];
    assert_eq!(kspace_reference_speed(c0).unwrap(), 1540.5);
}

#[test]
fn nan_is_refused_wherever_it_sits() {
    // `f64::max` drops a NaN, so a fold returned the largest finite speed.
    for c0 in [
        [f64::NAN, 1500.0, 1600.0],
        [1500.0, f64::NAN, 1600.0],
        [1500.0, 1600.0, f64::NAN],
    ] {
        let err = kspace_reference_speed(c0).expect_err("NaN must be refused");
        assert!(err.to_string().contains("sound_speed"), "{err}");
    }
}

#[test]
fn infinite_zero_and_negative_speeds_are_refused() {
    for bad in [f64::INFINITY, f64::NEG_INFINITY, 0.0, -1500.0] {
        assert!(
            kspace_reference_speed([1500.0, bad]).is_err(),
            "{bad} must be refused"
        );
    }
}

#[test]
fn empty_field_is_refused() {
    assert!(kspace_reference_speed(std::iter::empty::<f64>()).is_err());
}

#[test]
fn shared_check_names_the_refused_field() {
    use super::finite_positive_maximum;
    assert_eq!(
        finite_positive_maximum("density", [998.0, 1050.0]).unwrap(),
        1050.0
    );
    for bad in [f64::NAN, f64::INFINITY, 0.0, -1000.0] {
        let err = finite_positive_maximum("density", [1000.0, bad]).unwrap_err();
        assert!(err.to_string().contains("density"), "{bad}: {err}");
    }
}

mod policy {
    //! k-Wave `medium.sound_speed_ref`: `'min'`, `'mean'`, `'max'` or a
    //! number, defaulting to `'max'` (`kspaceFirstOrder_inputChecking.m`).

    use super::super::ReferenceSoundSpeed;

    const C0: [f64; 4] = [1480.0, 3200.0, 1540.0, 2900.0];

    #[test]
    fn default_is_the_maximum() {
        assert_eq!(ReferenceSoundSpeed::default(), ReferenceSoundSpeed::Max);
    }

    #[test]
    fn each_policy_gives_its_documented_speed() {
        assert_eq!(ReferenceSoundSpeed::Min.resolve(C0).unwrap(), 1480.0);
        // (1480 + 3200 + 1540 + 2900) / 4 = 9120 / 4.
        assert_eq!(ReferenceSoundSpeed::Mean.resolve(C0).unwrap(), 2280.0);
        assert_eq!(ReferenceSoundSpeed::Max.resolve(C0).unwrap(), 3200.0);
        assert_eq!(
            ReferenceSoundSpeed::Value(1500.0).resolve(C0).unwrap(),
            1500.0
        );
    }

    #[test]
    fn mean_of_a_uniform_field_is_its_speed_exactly() {
        // A plain sum of 16³ copies of 1482.3 divided by the count lands one
        // ulp low; the mean about the first sample does not round.
        let c0 = vec![1482.3_f64; 16 * 16 * 16];
        assert_eq!(ReferenceSoundSpeed::Mean.resolve(c0).unwrap(), 1482.3);
    }

    #[test]
    fn every_policy_refuses_a_bad_sample() {
        for policy in [
            ReferenceSoundSpeed::Min,
            ReferenceSoundSpeed::Mean,
            ReferenceSoundSpeed::Max,
            ReferenceSoundSpeed::Value(1500.0),
        ] {
            for bad in [f64::NAN, f64::INFINITY, 0.0, -1500.0] {
                let err = policy.resolve([1500.0, bad]).unwrap_err();
                assert!(err.to_string().contains("sound_speed"), "{policy:?} {bad}");
            }
            assert!(policy.resolve(std::iter::empty::<f64>()).is_err());
        }
    }

    #[test]
    fn a_fixed_speed_must_be_finite_and_positive() {
        for bad in [f64::NAN, f64::INFINITY, 0.0, -1500.0] {
            let err = ReferenceSoundSpeed::Value(bad).resolve(C0).unwrap_err();
            assert!(err.to_string().contains("reference_sound_speed"), "{bad}");
        }
    }
}
