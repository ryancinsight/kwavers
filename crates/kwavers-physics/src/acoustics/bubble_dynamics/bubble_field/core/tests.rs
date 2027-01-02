use leto::Array3;

use crate::acoustics::bubble_dynamics::bubble_state::{BubbleParameters, BubbleState};

use super::BubbleField;

#[test]
fn test_single_bubble_no_coupling() {
    let params = BubbleParameters::default();
    let mut field = BubbleField::new((10, 10, 10), params.clone());
    field.add_center_bubble(&params);

    let pressure = Array3::<f64>::zeros((10, 10, 10));
    let dp_dt = Array3::<f64>::zeros((10, 10, 10));

    field.update(&pressure, &dp_dt, 1e-8, 0.0);
    assert_eq!(field.bubbles.len(), 1);
}

#[test]
fn test_two_bubble_coupling_at_equilibrium() {
    let params = BubbleParameters::default();
    let mut field = BubbleField::with_spacing((20, 10, 10), params.clone(), (1e-6, 1e-6, 1e-6));

    field.add_bubble(5, 5, 5, BubbleState::new(&params));
    field.add_bubble(15, 5, 5, BubbleState::new(&params));

    let corrections = field.secondary_pressures();
    for &(_, val) in &corrections {
        assert!(val.is_finite(), "Correction must be finite, got {val}");
    }
}

#[test]
fn test_coupling_threshold_skips_distant_bubbles() {
    let params = BubbleParameters {
        r0: 1e-6,
        ..Default::default()
    };

    let mut field = BubbleField::with_spacing((20, 10, 10), params.clone(), (1e-3, 1e-3, 1e-3));
    field.coupling_threshold = 0.01;

    let mut s1 = BubbleState::new(&params);
    s1.wall_velocity = 1.0;
    s1.wall_acceleration = 1e6;

    field.add_bubble(0, 5, 5, s1);
    field.add_bubble(10, 5, 5, BubbleState::new(&params));

    let corrections = field.secondary_pressures();
    for &(_, val) in &corrections {
        assert_eq!(val, 0.0, "Distant bubble coupling should be skipped");
    }
}

#[test]
fn test_nonzero_coupling_within_threshold() {
    let params = BubbleParameters {
        r0: 1e-6,
        ..Default::default()
    };

    let mut field = BubbleField::with_spacing((10, 10, 10), params.clone(), (1e-6, 1e-6, 1e-6));
    field.coupling_threshold = 0.01;

    let mut s1 = BubbleState::new(&params);
    s1.radius = 1e-6;
    s1.wall_velocity = 5.0;
    s1.wall_acceleration = 1e8;

    field.add_bubble(0, 5, 5, s1);
    field.add_bubble(5, 5, 5, BubbleState::new(&params));

    let corrections = field.secondary_pressures();
    let corr_at_j = correction_at(&corrections, (5, 5, 5));
    assert!(
        corr_at_j.abs() > 0.0,
        "Correction must be non-zero for coupled bubbles within threshold"
    );
    assert!(corr_at_j.is_finite());
}

fn correction_at(corrections: &[((usize, usize, usize), f64)], pos: (usize, usize, usize)) -> f64 {
    let matches: Vec<f64> = corrections
        .iter()
        .filter(|&&(p, _)| p == pos)
        .map(|&(_, v)| v)
        .collect();
    assert_eq!(matches.len(), 1, "one correction per bubble at {pos:?}");
    matches[0]
}

/// Cloud of `n` coupled bubbles on a 1 µm lattice with distinct wall motion.
fn coupled_cloud(n: usize) -> BubbleField {
    let params = BubbleParameters {
        r0: 1e-6,
        ..Default::default()
    };
    let mut field = BubbleField::with_spacing((8, 8, 8), params.clone(), (1e-6, 1e-6, 1e-6));
    field.coupling_threshold = 0.01;
    for b in 0..n {
        let mut state = BubbleState::new(&params);
        state.radius = 1e-6 * (1.0 + 0.1 * b as f64);
        state.wall_velocity = 0.5 * b as f64 - 1.0;
        state.wall_acceleration = 1e7 * (b as f64 + 1.0);
        field.add_bubble(b % 8, (3 * b) % 8, (5 * b) % 8, state);
    }
    field
}

/// The flat-source pair sum reproduces the direct Brennen (1995, Eq. 3.78)
/// monopole sum `Σ_{i≠j} ρ_L (R_i² R̈_i + 2 R_i Ṙ_i²) / d_ij`, evaluated here
/// independently from the map for every receiver.
#[test]
fn secondary_pressures_match_direct_pair_sum() {
    let field = coupled_cloud(8);
    let corrections = field.secondary_pressures();
    assert_eq!(corrections.len(), field.bubbles.len());

    let (dx, dy, dz) = field.grid_spacing;
    for &pos_j in field.bubbles.keys() {
        let mut expected = 0.0;
        for (&pos_i, s) in &field.bubbles {
            if pos_i == pos_j {
                continue;
            }
            let d = ((pos_i.0 as f64 - pos_j.0 as f64) * dx).hypot(
                ((pos_i.1 as f64 - pos_j.1 as f64) * dy)
                    .hypot((pos_i.2 as f64 - pos_j.2 as f64) * dz),
            );
            if s.radius / d < field.coupling_threshold {
                continue;
            }
            let r = s.radius;
            expected += field.rho_liquid
                * (r * r * s.wall_acceleration + 2.0 * r * s.wall_velocity * s.wall_velocity)
                / d;
        }
        let got = correction_at(&corrections, pos_j);
        assert!(expected != 0.0, "cloud must be coupled at {pos_j:?}");
        assert!(
            (got - expected).abs() <= 1e-12 * expected.abs(),
            "{pos_j:?}: {got} vs {expected}"
        );
    }
}

/// History is time-major with one column per tracked bubble, columns keep
/// their bubble across steps, and a bubble added after the first step
/// neither enters nor shifts the recorded columns.
#[test]
fn history_columns_stay_with_their_bubbles() {
    let mut field = coupled_cloud(5);
    let pressure = Array3::<f64>::zeros((8, 8, 8));
    let dp_dt = Array3::<f64>::zeros((8, 8, 8));

    field.update(&pressure, &dp_dt, 1e-9, 0.0);
    let mut tracked = field.history_positions.clone();
    tracked.sort_unstable();
    assert_eq!(tracked, field.history_positions, "ascending grid order");
    assert_eq!(field.history_positions.len(), 5);

    let params = field.bubble_parameters.clone();
    field.add_bubble(7, 7, 7, BubbleState::new(&params));
    for step in 1..4 {
        field.update(&pressure, &dp_dt, 1e-9, step as f64 * 1e-9);
    }

    assert_eq!(field.time_history.len(), 4);
    assert_eq!(field.radius_history.n_steps(), 4);
    assert_eq!(field.temperature_history.n_steps(), 4);
    assert_eq!(field.radius_history.n_sensors(), 5);
    assert!(!field.history_positions.contains(&(7, 7, 7)));

    let last_radius = field.radius_history.step(3).expect("four steps");
    let last_temperature = field.temperature_history.step(3).expect("four steps");
    for (s, pos) in field.history_positions.iter().enumerate() {
        let state = &field.bubbles[pos];
        assert_eq!(last_radius[s].to_bits(), state.radius.to_bits(), "{pos:?}");
        assert_eq!(
            last_temperature[s].to_bits(),
            state.temperature.to_bits(),
            "{pos:?}"
        );
    }

    let removed = field.history_positions[0];
    field.bubbles.remove(&removed);
    field.update(&pressure, &dp_dt, 1e-9, 4e-9);
    assert!(field.radius_history.step(4).expect("five steps")[0].is_nan());
}
