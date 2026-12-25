use super::ElasticPinnLoopConfig;

fn scheduler_model() -> super::ElasticPINN2D<coeus_core::MoiraiBackend> {
    use crate::inverse::pinn::elastic_2d::Config;
    use coeus_autograd::Var;
    use coeus_tensor::Tensor;

    let mut model = super::ElasticPINN2D::new(&Config {
        hidden_layers: vec![4],
        ..Config::default()
    })
    .unwrap();
    // Zero weights make the PDE residual and its parameter gradient zero while
    // the nonzero boundary target keeps the output bias gradient nonzero.
    let backend = coeus_core::MoiraiBackend::default();
    let parameters: Vec<_> = model
        .parameters()
        .iter()
        .map(|parameter| {
            Var::new(
                Tensor::zeros_on(parameter.tensor.shape(), &backend).unwrap(),
                true,
            )
            .unwrap()
        })
        .collect();
    model.load_parameters(&parameters);
    model
}

fn scheduler_training_data() -> super::TrainingData<coeus_core::MoiraiBackend> {
    use super::super::super::loss::data::{BoundaryData, CollocationData, InitialData};
    use coeus_autograd::Var;
    use coeus_tensor::Tensor;

    let backend = coeus_core::MoiraiBackend::default();
    let make = |values: &[f32]| {
        Var::new(
            Tensor::from_slice_on([1, values.len()], values, &backend).unwrap(),
            false,
        )
        .unwrap()
    };
    let zero = || make(&[0.0]);
    super::TrainingData {
        collocation: CollocationData {
            x: zero(),
            y: zero(),
            t: zero(),
            source_x: None,
            source_y: None,
        },
        boundary: BoundaryData {
            x: zero(),
            y: zero(),
            t: zero(),
            boundary_type: vec![],
            values: make(&[1.0, -1.0]),
        },
        initial: InitialData {
            x: zero(),
            y: zero(),
            displacement: make(&[1.0, -1.0]),
            velocity: make(&[0.0, 0.0]),
        },
        observations: None,
    }
}

fn assert_output_bias(
    model: &super::ElasticPINN2D<coeus_core::MoiraiBackend>,
    data: &super::TrainingData<coeus_core::MoiraiBackend>,
    positive_bias: f32,
) {
    let output = model
        .forward(&data.boundary.x, &data.boundary.y, &data.boundary.t)
        .unwrap();
    assert_eq!(output.tensor.as_slice().len(), 2);
    for (&actual, expected) in output
        .tensor
        .as_slice()
        .iter()
        .zip([positive_bias, -positive_bias])
    {
        assert!(
            (actual - expected).abs() < 2e-6,
            "actual {actual}, expected {expected}"
        );
    }
}

#[test]
fn training_uses_each_scheduled_rate_in_the_backend() {
    use super::{train_pinn, ElasticPINN2D, LRScheduler, OptimizerAlgorithm, PINNOptimizer};

    let data = scheduler_training_data();
    let config = ElasticPinnLoopConfig {
        max_epochs: 1,
        convergence_tolerance: 0.0,
        convergence_window: 2,
        log_every: 1,
        checkpoint_every: 1,
    };
    for algorithm in [
        OptimizerAlgorithm::SGD,
        OptimizerAlgorithm::SGDMomentum,
        OptimizerAlgorithm::Adam,
        OptimizerAlgorithm::AdamW,
    ] {
        let mut model = scheduler_model();
        let mut optimizer = match algorithm {
            OptimizerAlgorithm::SGD => PINNOptimizer::sgd(&model, 0.02, 0.0),
            OptimizerAlgorithm::SGDMomentum => PINNOptimizer::sgd_momentum(&model, 0.02, 0.0, 0.9),
            OptimizerAlgorithm::Adam => PINNOptimizer::adam(&model, 0.02, 0.0, 0.9, 0.999, 1e-8),
            OptimizerAlgorithm::AdamW => PINNOptimizer::adamw(&model, 0.02, 0.01, 0.9, 0.999, 1e-8),
        }
        .unwrap();
        let mut scheduler = LRScheduler::step_decay(0.01, 0.0, 1);
        let parameters = |model: &ElasticPINN2D<_>| -> Vec<f32> {
            model
                .parameters()
                .iter()
                .flat_map(|p| p.tensor.as_slice().iter().copied())
                .collect()
        };
        let initial = parameters(&model);
        let first = train_pinn(&mut model, &data, &mut optimizer, &mut scheduler, &config).unwrap();
        let updated = parameters(&model);
        assert_eq!(first.learning_rates, [0.01]);
        // The fixture's displacement losses give an initial output-bias
        // gradient [-15, 15]. Adam/AdamW normalize it on their first step.
        assert_output_bias(
            &model,
            &data,
            match algorithm {
                OptimizerAlgorithm::SGD | OptimizerAlgorithm::SGDMomentum => 0.15,
                OptimizerAlgorithm::Adam | OptimizerAlgorithm::AdamW => 0.01,
            },
        );
        assert_ne!(
            updated, initial,
            "{algorithm:?}: the first epoch must update weights"
        );

        let stopped =
            train_pinn(&mut model, &data, &mut optimizer, &mut scheduler, &config).unwrap();
        assert_eq!(stopped.learning_rates, [0.0]);
        assert_eq!(
            parameters(&model),
            updated,
            "{algorithm:?}: a zero scheduled rate must leave weights unchanged"
        );
        assert_eq!(optimizer.learning_rate, 0.0);
    }
}

#[test]
fn cosine_schedule_for_training_uses_the_configured_horizon() {
    use super::{train_pinn, LRScheduler, PINNOptimizer};

    let mut model = scheduler_model();
    let mut optimizer = PINNOptimizer::sgd(&model, 0.01, 0.0).unwrap();
    let mut scheduler = LRScheduler::cosine_annealing(0.01, 0.002);
    let config = ElasticPinnLoopConfig {
        max_epochs: 4,
        convergence_tolerance: 0.0,
        convergence_window: 2,
        log_every: 1,
        checkpoint_every: 1,
    };
    let data = scheduler_training_data();
    let metrics = train_pinn(&mut model, &data, &mut optimizer, &mut scheduler, &config).unwrap();
    assert_eq!(metrics.epochs_completed, 4);
    assert!((metrics.learning_rates[2] - 0.006).abs() < 1e-12);
    assert_eq!(scheduler.get_lr(), 0.002);

    let resumed_config = ElasticPinnLoopConfig {
        max_epochs: 10,
        ..config
    };
    let more = train_pinn(
        &mut model,
        &data,
        &mut optimizer,
        &mut scheduler,
        &resumed_config,
    )
    .unwrap();
    let quarter_turn = 0.004 * 0.5_f32.sqrt();
    let original_rates = [0.01, 0.006 + quarter_turn, 0.006, 0.006 - quarter_turn];
    let expected_bias = original_rates
        .into_iter()
        .chain([0.002; 10])
        .fold(0.0, |bias, rate| bias + rate * 15.0 * (1.0 - bias));
    assert_output_bias(&model, &data, expected_bias);
    assert_eq!(more.learning_rates, [0.002; 10]);
    assert_eq!(scheduler.get_lr(), 0.002);
}

#[test]
fn changing_rate_preserves_momentum_between_training_calls() {
    use super::{train_pinn, LRScheduler, PINNOptimizer};

    let mut model = scheduler_model();
    let mut optimizer = PINNOptimizer::sgd_momentum(&model, 0.02, 0.0, 0.9).unwrap();
    let mut scheduler = LRScheduler::step_decay(0.01, 0.5, 1);
    let data = scheduler_training_data();
    let config = ElasticPinnLoopConfig {
        max_epochs: 1,
        convergence_tolerance: 0.0,
        convergence_window: 2,
        log_every: 1,
        checkpoint_every: 1,
    };

    train_pinn(&mut model, &data, &mut optimizer, &mut scheduler, &config).unwrap();
    assert_output_bias(&model, &data, 0.15);
    let second = train_pinn(&mut model, &data, &mut optimizer, &mut scheduler, &config).unwrap();
    assert_eq!(second.learning_rates, [0.005]);
    // b = 0.15 - 0.005 * (0.9 * (-15) + 15 * (0.15 - 1)).
    // Reinitializing the optimizer would instead give b = 0.21375.
    assert_output_bias(&model, &data, 0.28125);
}

#[test]
fn managed_resume_after_manual_tick_uses_bound_cosine_horizon() {
    use super::{train_pinn, LRScheduler, PINNOptimizer};

    let mut model = scheduler_model();
    let mut optimizer = PINNOptimizer::sgd(&model, 0.01, 0.0).unwrap();
    let mut scheduler = LRScheduler::cosine_annealing(0.01, 0.002);
    let data = scheduler_training_data();
    let early_stop = ElasticPinnLoopConfig {
        max_epochs: 4,
        convergence_tolerance: f64::MAX,
        convergence_window: 2,
        log_every: 1,
        checkpoint_every: 1,
    };
    let first = train_pinn(
        &mut model,
        &data,
        &mut optimizer,
        &mut scheduler,
        &early_stop,
    )
    .unwrap();
    assert_eq!(first.epochs_completed, 2);
    assert!((scheduler.get_lr() - 0.006).abs() < 1e-12);
    scheduler.step(None);
    assert_eq!(scheduler.epoch, 3);
    let resume = ElasticPinnLoopConfig {
        max_epochs: 1,
        ..early_stop
    };
    let rate = 0.006 - 0.004 * 0.5_f64.sqrt();
    let more = train_pinn(&mut model, &data, &mut optimizer, &mut scheduler, &resume).unwrap();
    assert!((more.learning_rates[0] - rate).abs() < 1e-12);
    let before = 0.15 + (0.006 + 0.004 * 0.5_f32.sqrt()) * 15.0 * 0.85;
    assert_output_bias(&model, &data, before + rate as f32 * 15.0 * (1.0 - before));
    assert_eq!(scheduler.get_lr(), 0.002);

    scheduler.step_with_horizon(None, 10);
    assert!((scheduler.get_lr() - 0.006).abs() < 1e-12);
    let more = train_pinn(&mut model, &data, &mut optimizer, &mut scheduler, &resume).unwrap();
    assert_eq!(more.learning_rates, [0.002]);
    let before = before + rate as f32 * 15.0 * (1.0 - before);
    assert_output_bias(&model, &data, before + 0.002 * 15.0 * (1.0 - before));
    assert_eq!(scheduler.get_lr(), 0.002);
}

#[test]
fn manually_advanced_cosine_rejects_an_unbound_optimizer_without_mutating_state() {
    use super::{train_pinn, KwaversError, LRScheduler, PINNOptimizer};

    let data = scheduler_training_data();
    let config = ElasticPinnLoopConfig {
        max_epochs: 1,
        convergence_tolerance: 0.0,
        convergence_window: 2,
        log_every: 1,
        checkpoint_every: 1,
    };
    for horizon in [Some(4), None] {
        let mut model = scheduler_model();
        let mut optimizer = PINNOptimizer::sgd_momentum(&model, 0.02, 0.0, 0.9).unwrap();
        let mut scheduler = LRScheduler::cosine_annealing(0.01, 0.002);
        match horizon {
            Some(horizon) => scheduler.step_with_horizon(None, horizon),
            None => scheduler.step(None),
        }
        let rate = scheduler.get_lr();

        let no_updates = ElasticPinnLoopConfig {
            max_epochs: 0,
            ..config
        };
        let metrics = train_pinn(
            &mut model,
            &data,
            &mut optimizer,
            &mut scheduler,
            &no_updates,
        )
        .unwrap();
        assert_eq!(metrics.epochs_completed, 0);

        let result = train_pinn(&mut model, &data, &mut optimizer, &mut scheduler, &config);
        assert!(
            matches!(result, Err(KwaversError::InvalidInput(_))),
            "{result:?}"
        );
        assert_eq!(scheduler.epoch, 1);
        assert_eq!(scheduler.get_lr(), rate);
        assert_eq!(optimizer.learning_rate, 0.02);
        assert_output_bias(&model, &data, 0.0);

        let mut fresh = LRScheduler::cosine_annealing(0.01, 0.002);
        train_pinn(&mut model, &data, &mut optimizer, &mut fresh, &config).unwrap();
        assert_output_bias(&model, &data, 0.15);
    }
}

/// End-to-end `train_pinn` regression test for #1465:
/// - Forward problem with non-water material config and microsecond ultrasound
///   time window `t ∈ [0, 1e-6]` must stay finite and not clamp `dt_ic` to `1e-5`.
/// - Inverse problem must backpropagate non-zero finite gradients into
///   `model.lambda`, `model.mu`, and `model.rho`.
#[test]
fn train_pinn_forward_microsecond_and_inverse_material_gradients() {
    use super::super::super::loss::data::{BoundaryData, CollocationData, InitialData};
    use super::{train_pinn, ElasticPINN2D, LRScheduler, PINNOptimizer};
    use crate::inverse::pinn::elastic_2d::Config;
    use coeus_autograd::Var;
    use coeus_tensor::Tensor;

    let backend = coeus_core::MoiraiBackend::default();
    let make = |rows: usize, cols: usize, values: &[f32]| {
        Var::new(
            Tensor::from_slice_on([rows, cols], values, &backend).unwrap(),
            false,
        )
        .unwrap()
    };

    let data = super::TrainingData {
        collocation: CollocationData {
            x: make(3, 1, &[0.001, 0.002, 0.003]),
            y: make(3, 1, &[0.001, 0.003, 0.002]),
            t: make(3, 1, &[0.0, 5.0e-7, 1.0e-6]),
            source_x: None,
            source_y: None,
        },
        boundary: BoundaryData {
            x: make(2, 1, &[0.0, 0.004]),
            y: make(2, 1, &[0.0, 0.004]),
            t: make(2, 1, &[0.0, 1.0e-6]),
            boundary_type: vec![],
            values: make(2, 2, &[0.0, 0.0, 0.0, 0.0]),
        },
        initial: InitialData {
            x: make(2, 1, &[0.001, 0.003]),
            y: make(2, 1, &[0.002, 0.002]),
            displacement: make(2, 2, &[0.0, 0.0, 0.0, 0.0]),
            velocity: make(2, 2, &[1.0, -0.5, 0.5, 0.0]),
        },
        observations: None,
    };

    let loop_cfg = ElasticPinnLoopConfig {
        max_epochs: 2,
        convergence_tolerance: 0.0,
        convergence_window: 2,
        log_every: 1,
        checkpoint_every: 1,
    };

    // Forward problem with non-water solid parameters (steel-like).
    let fwd_cfg = Config {
        hidden_layers: vec![8],
        ..Config::forward_problem(1.15e11, 7.7e10, 7850.0)
    };
    let mut fwd_model = ElasticPINN2D::new(&fwd_cfg).unwrap();
    let mut fwd_opt = PINNOptimizer::adam(&fwd_model, 1e-3, 0.0, 0.9, 0.999, 1e-8).unwrap();
    let mut fwd_sched = LRScheduler::constant(1e-3);
    let fwd_metrics = train_pinn(
        &mut fwd_model,
        &data,
        &mut fwd_opt,
        &mut fwd_sched,
        &loop_cfg,
    )
    .unwrap();
    assert_eq!(fwd_metrics.epochs_completed, 2);
    assert!(fwd_metrics.total_loss.iter().all(|v| v.is_finite()));

    // Inverse problem with trainable λ, μ, ρ.
    let inv_cfg = Config {
        hidden_layers: vec![8],
        ..Config::inverse_problem(2.25e9, 5.0e8, 1000.0)
    };
    let mut inv_model = ElasticPINN2D::new(&inv_cfg).unwrap();
    let mut inv_opt = PINNOptimizer::adam(&inv_model, 1e-3, 0.0, 0.9, 0.999, 1e-8).unwrap();
    let mut inv_sched = LRScheduler::constant(1e-3);
    let inv_metrics = train_pinn(
        &mut inv_model,
        &data,
        &mut inv_opt,
        &mut inv_sched,
        &loop_cfg,
    )
    .unwrap();
    assert_eq!(inv_metrics.epochs_completed, 2);
    assert!(inv_metrics.total_loss.iter().all(|v| v.is_finite()));
    for (name, param) in [
        ("lambda", inv_model.lambda.as_ref()),
        ("mu", inv_model.mu.as_ref()),
        ("rho", inv_model.rho.as_ref()),
    ] {
        let g = param.unwrap().grad().unwrap().as_slice()[0];
        assert!(
            g.is_finite() && g != 0.0,
            "inverse parameter {name} expected finite non-zero grad after train_pinn, got {g}"
        );
    }
}
