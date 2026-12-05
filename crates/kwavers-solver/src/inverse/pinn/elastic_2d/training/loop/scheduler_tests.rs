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

    let more = train_pinn(&mut model, &data, &mut optimizer, &mut scheduler, &config).unwrap();
    assert_eq!(more.learning_rates, [0.002; 4]);
    assert_eq!(scheduler.get_lr(), 0.002);
}
