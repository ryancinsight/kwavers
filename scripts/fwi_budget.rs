
// CI appends this identical, test-only probe to each revision's lbfgs fixture.
// Replaying each prefix exposes a stalled solve without instrumenting the optimizer.
#[test]
#[ignore = "hosted release comparison"]
fn fwi_budget_probe() {
    let (grid, geometry, mut parameters, truth, initial) = build_problem(60.0);
    let engine = match std::env::var("FWI_ENGINE").as_deref() {
        Ok("solver") => FwiEngine::Solver,
        Ok("exact") => FwiEngine::SecondOrderSelfAdjoint,
        _ => panic!("unknown FWI engine"),
    };
    parameters.max_iterations = std::env::var("FWI_BUDGET")
        .expect("budget")
        .parse()
        .expect("integer budget");
    let processor = FwiProcessor::new(parameters).with_engine(engine);
    let data = processor
        .generate_synthetic_data(&truth, &geometry, &grid)
        .expect("observations");
    let objective = |model| {
        processor
            .compute_objective(model, &data, &geometry, &grid)
            .expect("objective")
    };
    let initial_value = objective(&initial);
    let start = std::time::Instant::now();
    let result = processor
        .invert_lbfgs(&data, &initial, &geometry, &grid, 6)
        .expect("inversion");
    let seconds = start.elapsed().as_secs_f64();
    let relative = objective(&result) / initial_value;
    assert!(relative.is_finite() && relative < 1.0);
    eprintln!("FWI_SAMPLE {relative:e} {seconds:e}");
}
