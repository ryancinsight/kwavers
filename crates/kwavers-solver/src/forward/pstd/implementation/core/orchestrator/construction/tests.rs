use crate::forward::pstd::config::PSTDConfig;
use crate::forward::pstd::PSTDSolver;
use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
use kwavers_core::error::KwaversError;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_source::GridSource;

fn construct(nt: usize) -> Result<PSTDSolver, KwaversError> {
    construct_with(PSTDConfig {
        nt,
        ..Default::default()
    })
}

fn construct_with(config: PSTDConfig) -> Result<PSTDSolver, KwaversError> {
    let grid = Grid::new(8, 8, 8, 1e-3, 1e-3, 1e-3).expect("valid 8^3 grid");
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.0,
        0.0,
        &grid,
    );
    PSTDSolver::new(config, grid, &medium, GridSource::new_empty())
}

#[test]
fn a_step_count_with_no_room_for_the_initial_record_is_rejected() {
    // `nt + 1` recorded states: `usize::MAX` overflowed and panicked here.
    let Err(KwaversError::InvalidInput(message)) = construct(usize::MAX) else {
        panic!("nt = usize::MAX must be rejected as invalid input");
    };
    assert!(message.contains("PSTDConfig.nt"), "{message}");
    assert!(message.contains(&usize::MAX.to_string()), "{message}");
}

#[test]
fn the_largest_representable_step_count_is_accepted() {
    // The boundary: one below the limit leaves exactly room for the extra record.
    construct(usize::MAX - 1).expect("nt = usize::MAX - 1 leaves room for nt + 1 records");
}

/// `f64` prints zero as `0`, negative zero as `-0`, and the non-finite
/// values as `NaN`, `inf` and `-inf`; the refusal carries that text.
#[test]
fn a_time_step_that_is_not_finite_and_positive_is_rejected() {
    for (dt, printed) in [
        (0.0, "0"),
        (-0.0, "-0"),
        (-1.0e-7, "-0.0000001"),
        (f64::NAN, "NaN"),
        (f64::INFINITY, "inf"),
        (f64::NEG_INFINITY, "-inf"),
    ] {
        let Err(KwaversError::InvalidInput(message)) = construct_with(PSTDConfig {
            dt,
            ..Default::default()
        }) else {
            panic!("dt = {dt} must be rejected as invalid input");
        };
        assert_eq!(
            message,
            format!("PSTDConfig.dt must be finite and positive; got {printed}")
        );
    }
}

/// The time step is checked before the step count, which the constructor
/// reads only when it sizes the recorder.
#[test]
fn the_time_step_is_checked_before_the_step_count() {
    let Err(KwaversError::InvalidInput(message)) = construct_with(PSTDConfig {
        nt: usize::MAX,
        dt: 0.0,
        ..Default::default()
    }) else {
        panic!("dt = 0 with nt = usize::MAX must be rejected as invalid input");
    };
    assert_eq!(message, "PSTDConfig.dt must be finite and positive; got 0");
}

#[test]
fn the_smallest_positive_time_step_is_accepted() {
    let solver = construct_with(PSTDConfig {
        dt: f64::MIN_POSITIVE,
        ..Default::default()
    })
    .expect("a finite positive dt passes the time step check");

    assert_eq!(solver.config.dt.to_bits(), f64::MIN_POSITIVE.to_bits());
}

/// `seed_ivp_from_pressure` reads `dt` again, after the constructor
/// checked it. Only code of this crate can change `config`, and the check
/// the seeding runs is the constructor's, with the same message.
#[test]
fn seeding_the_initial_velocity_refuses_a_time_step_that_is_not_finite_and_positive() {
    let mut solver =
        construct_with(PSTDConfig::default()).expect("the default configuration builds");
    solver.config.dt = 0.0;

    let Err(KwaversError::InvalidInput(message)) = solver.seed_ivp_from_pressure() else {
        panic!("a zero dt must be rejected as invalid input");
    };

    assert_eq!(message, "PSTDConfig.dt must be finite and positive; got 0");
}

#[test]
fn reset_for_source_matches_fresh_solver_across_sources_and_nt() {
    use crate::forward::pstd::config::PowerLawDispersion;
    use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
    use kwavers_source::SourceMode;
    use leto::{Array2, Array3};

    let grid = Grid::new(12, 12, 12, 1e-3, 1e-3, 1e-3).expect("valid 12^3 grid");
    let medium = HomogeneousMedium::new(
        DENSITY_WATER_NOMINAL,
        SOUND_SPEED_WATER_SIM,
        0.5,
        1.1,
        &grid,
    );
    let make_source = |pos: [usize; 3], nt: usize| {
        let mut p_mask = Array3::from_elem([12, 12, 12], 0.0);
        p_mask[pos] = 1.0;
        let sig = Array2::from_shape_fn(
            [1, nt],
            |[_, t]| {
                if t < 6 {
                    (t as f64 * 0.5).sin()
                } else {
                    0.0
                }
            },
        );
        GridSource {
            p_mask: Some(p_mask),
            p_signal: Some(sig),
            p_mode: SourceMode::Additive,
            ..Default::default()
        }
    };
    let config = PSTDConfig {
        dt: 2e-7,
        nt: 10,
        absorption_mode: AbsorptionMode::PowerLaw {
            alpha_coeff: Some(0.5),
            alpha_power: 1.1,
        },
        power_law_dispersion: PowerLawDispersion::Omitted,
        ..Default::default()
    };

    let mut reused = PSTDSolver::new(
        config.clone(),
        grid.clone(),
        &medium,
        make_source([4, 5, 6], 10),
    )
    .expect("initial solver builds");
    for _ in 0..10 {
        reused.step_forward().expect("first run step succeeds");
    }

    let second_nt = 14;
    let second_src = make_source([7, 4, 5], second_nt);
    reused
        .reset_for_source(second_src.clone(), second_nt)
        .expect("reset_for_source succeeds");
    let mut fresh = PSTDSolver::new(
        PSTDConfig {
            nt: second_nt,
            ..config
        },
        grid,
        &medium,
        second_src,
    )
    .expect("fresh solver builds");

    for _ in 0..second_nt {
        reused.step_forward().expect("reused step succeeds");
        fresh.step_forward().expect("fresh step succeeds");
    }

    let max_diff = reused
        .fields
        .p
        .iter()
        .zip(fresh.fields.p.iter())
        .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()));
    assert!(
        max_diff < 1e-13,
        "reset_for_source diverged from fresh solver: max_diff={max_diff:e}"
    );
    assert_eq!(reused.config.nt, second_nt);
}

mod reset;
