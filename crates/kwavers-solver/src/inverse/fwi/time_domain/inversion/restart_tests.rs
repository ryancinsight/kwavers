//! Force failed Leto proposals independently of any particular wavefield.

use super::*;
use crate::inverse::fwi::time_domain::search::TrialObjective;

fn run(g: f64, objective: &mut TrialObjective<'_>) -> (Option<AcceptedStep>, LbfgsMemory) {
    let model = Array3::from_elem((1, 1, 1), 1501.0);
    let gradient = Array3::from_elem(model.shape(), 2.0);
    let start = SearchStart {
        model: &model,
        gradient: &gradient,
        objective: 1.0,
    };
    let mut memory = LbfgsMemory::new(2);
    assert!(memory.push(vec![2.0], vec![1.0]));
    let step = search_with_restart(&start, &mut memory, 2, &[g], 1.0, |p, alpha| {
        armijo_backtrack(
            &start,
            p,
            alpha,
            MAX_LINE_SEARCH,
            &FwiProcessor::apply_model_constraints,
            objective,
        )
    })
    .expect("search");
    (step, memory)
}

#[test]
fn uphill_or_zero_smoothed_direction_retries_the_full_gradient() {
    for g in [-1.0, 0.0] {
        let (step, memory) = run(g, &mut |m| {
            assert_eq!(m[[0, 0, 0]], 1500.0);
            Ok(Some(0.0))
        });
        assert!(memory.is_empty());
        assert_eq!(step.expect("recovered").objective, 0.0);
    }
}

#[test]
fn exhausted_search_restarts_at_physical_scale() {
    let mut calls = 0;
    let (step, memory) = run(1e6, &mut |m| {
        calls += 1;
        Ok(Some((m[[0, 0, 0]] - 1500.0).powi(2)))
    });
    assert_eq!(calls, MAX_LINE_SEARCH + 1);
    assert!(memory.is_empty());
    assert_eq!(step.expect("recovered").model[[0, 0, 0]], 1500.0);
}

#[test]
fn failed_recovery_stops_and_successful_proposal_keeps_history() {
    let mut calls = 0;
    let (step, memory) = run(1.0, &mut |_| {
        calls += 1;
        Ok(None)
    });
    assert!(step.is_none() && memory.is_empty());
    assert_eq!(calls, 2 * MAX_LINE_SEARCH);
    let (step, memory) = run(0.5, &mut |_| Ok(Some(0.0)));
    assert!(step.is_some());
    assert_eq!(memory.len(), 1);
}
