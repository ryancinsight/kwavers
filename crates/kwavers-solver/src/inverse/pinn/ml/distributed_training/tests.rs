use super::*;

type TestBackend = coeus_core::MoiraiBackend;

fn unique_checkpoint_dir(test_name: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("invariant: system clock is after UNIX_EPOCH")
        .as_nanos();
    std::env::temp_dir().join(format!("kwavers_{test_name}_{nanos}"))
}

#[test]
fn test_distributed_trainer_creation() {
    let config = DistributedTrainingConfig::default();
    let base_config = crate::inverse::pinn::ml::PinnConfig2D::default();
    let geometry = crate::inverse::pinn::ml::WaveGeometry2D::rectangular(0.0, 1.0, 0.0, 1.0);

    let result = DistributedPinnTrainer::<TestBackend>::new(config, base_config, geometry);

    match result {
        Ok(trainer) => {
            assert_eq!(trainer.config.num_gpus, 1);
            assert!(trainer.multi_gpu_manager.is_none());
        }
        Err(_) => {
            // Expected on systems without proper GPU support
        }
    }
}

#[test]
fn test_checkpoint_manager() {
    let checkpoint_dir = unique_checkpoint_dir("checkpoint_manager");
    let manager = CheckpointManager {
        checkpoint_dir: checkpoint_dir.clone(),
        max_checkpoints: 3,
    };

    manager
        .ensure_checkpoint_dir()
        .expect("checkpoint directory creation should succeed");
    assert!(manager.checkpoint_dir.exists());
    assert_eq!(manager.list_checkpoints().unwrap(), Vec::<usize>::new());

    std::fs::remove_dir_all(checkpoint_dir).expect("checkpoint test directory cleanup");
}

#[test]
fn test_checkpoint_save_load_round_trip() {
    let checkpoint_dir = unique_checkpoint_dir("checkpoint_round_trip");
    let config = DistributedTrainingConfig {
        checkpoint_config: CheckpointConfig {
            directory: checkpoint_dir.display().to_string(),
            max_checkpoints: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let base_config = crate::inverse::pinn::ml::PinnConfig2D::default();
    let geometry = crate::inverse::pinn::ml::WaveGeometry2D::rectangular(0.0, 1.0, 0.0, 1.0);

    let mut trainer =
        DistributedPinnTrainer::<TestBackend>::new(config.clone(), base_config.clone(), geometry)
            .expect("default single-device distributed trainer should construct");
    trainer.coordinator.training_state.current_epoch = 7;
    trainer.coordinator.training_state.global_metrics.total_loss = vec![1.25, 0.75];

    trainer
        .save_checkpoint()
        .expect("checkpoint save should write state");
    assert_eq!(trainer.coordinator.training_state.last_checkpoint, 7);
    assert_eq!(
        trainer
            .coordinator
            .checkpoint_manager
            .list_checkpoints()
            .unwrap(),
        vec![7]
    );

    let geometry = crate::inverse::pinn::ml::WaveGeometry2D::rectangular(0.0, 1.0, 0.0, 1.0);
    let mut restored = DistributedPinnTrainer::<TestBackend>::new(config, base_config, geometry)
        .expect("restore target trainer should construct");
    restored
        .load_checkpoint(7)
        .expect("checkpoint load should restore saved state");

    assert_eq!(restored.coordinator.training_state.current_epoch, 7);
    assert_eq!(restored.coordinator.training_state.last_checkpoint, 7);
    assert_eq!(
        restored
            .coordinator
            .training_state
            .global_metrics
            .total_loss,
        vec![1.25, 0.75]
    );

    std::fs::remove_dir_all(checkpoint_dir).expect("checkpoint test directory cleanup");
}

#[test]
fn test_gradient_aggregation_config() {
    let config = DistributedTrainingConfig {
        gradient_aggregation: GradientAggregation::Weighted {
            weights: vec![0.6, 0.4],
        },
        ..Default::default()
    };

    match config.gradient_aggregation {
        GradientAggregation::Weighted { weights } => {
            assert_eq!((weights.len()), 2);
            assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        }
        _ => panic!("Expected weighted aggregation"),
    }
}

/// Regression test for #1470: `DistributedPinnTrainer` must honor configured
/// `learning_rate`, `loss_weights`, and `with_wave_speed`, and keep replicas
/// synchronized after each epoch via FedAvg.
#[test]
fn test_distributed_trainer_honors_config_and_syncs_replicas() {
    use crate::inverse::pinn::ml::{LossWeights2D, PinnConfig2D, WaveGeometry2D};

    let config = DistributedTrainingConfig {
        num_gpus: 1,
        ..Default::default()
    };
    let base_config = PinnConfig2D {
        hidden_layers: vec![8],
        learning_rate: 0.0,
        loss_weights: LossWeights2D {
            data: 2.0,
            pde: 0.0,
            boundary: 0.0,
            initial: 0.0,
        },
        ..Default::default()
    };
    let geometry = WaveGeometry2D::rectangular(0.0, 1.0, 0.0, 1.0);
    let mut trainer = DistributedPinnTrainer::<TestBackend>::new(config, base_config, geometry)
        .unwrap()
        .with_wave_speed(343.0);
    // Add a second CPU replica directly to exercise sharding + FedAvg sync
    // without requiring multi-GPU hardware discovery.
    let second_replica = trainer.coordinator.model_replicas[0].clone();
    trainer.coordinator.model_replicas.push(second_replica);
    trainer
        .coordinator
        .training_state
        .gpu_metrics
        .push(trainer.coordinator.training_state.gpu_metrics[0].clone());

    let initial_p0 = trainer.coordinator.model_replicas[0].parameters()[0]
        .tensor
        .as_slice()
        .to_vec();

    let colloc = vec![
        (0.1, 0.2, 0.0),
        (0.3, 0.4, 0.1),
        (0.5, 0.6, 0.2),
        (0.7, 0.8, 0.3),
    ];
    let bc = vec![(0.0, 0.0, 0.0)];
    let ic = vec![(0.5, 0.5, 0.0)];
    let targets = vec![1.0, 0.5, -0.5, -1.0];

    let state = trainer.train(1, &colloc, &bc, &ic, &targets).unwrap();
    assert_eq!(state.current_epoch, 1);
    assert_eq!(state.global_metrics.total_loss.len(), 1);
    // With only data_weight=2.0, total_loss should equal 2.0 * data_loss.
    let tl = state.global_metrics.total_loss[0];
    let dl = state.global_metrics.data_loss[0];
    assert!(
        (tl - 2.0 * dl).abs() < 1e-5 * (tl.abs() + 1.0),
        "expected total_loss={tl} ≈ 2.0 * data_loss={dl}"
    );
    // With learning_rate=0.0, weights must not move.
    let after_p0 = trainer.coordinator.model_replicas[0].parameters()[0]
        .tensor
        .as_slice()
        .to_vec();
    assert_eq!(initial_p0, after_p0);
    // Both replicas must stay synchronized after training.
    let after_p1 = trainer.coordinator.model_replicas[1].parameters()[0]
        .tensor
        .as_slice()
        .to_vec();
    assert_eq!(after_p0, after_p1);
    assert_eq!(trainer.wave_speed, 343.0);
}
