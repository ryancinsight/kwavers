//! Learning rate scheduling for PINN training
//!
//! This module provides learning rate schedulers to adjust the learning rate
//! during training for improved convergence.

/// Learning rate scheduler configurations
#[derive(Debug, Clone)]
pub enum ElasticPinnLrScheduler {
    /// Constant learning rate
    Constant,
    /// Exponential decay: lr = initial_lr * decay_rate^epoch
    Exponential { decay_rate: f64 },
    /// Step decay: multiply by factor every step_size epochs
    Step { factor: f64, step_size: usize },
    /// Cosine annealing: decay to the minimum rate over the training horizon
    CosineAnnealing { lr_min: f64 },
    /// Reduce on plateau: reduce LR when loss stops improving
    ReduceOnPlateau {
        factor: f64,
        patience: usize,
        threshold: f64,
    },
}

/// Learning rate scheduler
///
/// Adjusts learning rate during training based on configured schedule.
#[derive(Debug, Clone)]
pub struct LRScheduler {
    /// Initial learning rate
    pub initial_lr: f64,
    /// Current learning rate
    pub current_lr: f64,
    /// Scheduler configuration
    pub scheduler: ElasticPinnLrScheduler,
    /// Current epoch
    pub epoch: usize,
    /// Best loss (for ReduceOnPlateau)
    pub best_loss: f64,
    /// Epochs without improvement (for ReduceOnPlateau)
    pub plateau_count: usize,
}

impl LRScheduler {
    const STANDALONE_COSINE_HORIZON: usize = 1_000;

    /// Create new scheduler
    #[must_use]
    pub fn new(initial_lr: f64, scheduler: ElasticPinnLrScheduler) -> Self {
        Self {
            initial_lr,
            current_lr: initial_lr,
            scheduler,
            epoch: 0,
            best_loss: f64::INFINITY,
            plateau_count: 0,
        }
    }

    /// Create constant learning rate scheduler
    #[must_use]
    pub fn constant(lr: f64) -> Self {
        Self::new(lr, ElasticPinnLrScheduler::Constant)
    }

    /// Create exponential decay scheduler
    #[must_use]
    pub fn exponential(lr: f64, decay_rate: f64) -> Self {
        Self::new(lr, ElasticPinnLrScheduler::Exponential { decay_rate })
    }

    /// Create step decay scheduler
    #[must_use]
    pub fn step_decay(lr: f64, factor: f64, step_size: usize) -> Self {
        Self::new(lr, ElasticPinnLrScheduler::Step { factor, step_size })
    }

    /// Create cosine annealing scheduler
    #[must_use]
    pub fn cosine_annealing(lr: f64, lr_min: f64) -> Self {
        Self::new(lr, ElasticPinnLrScheduler::CosineAnnealing { lr_min })
    }

    /// Create reduce-on-plateau scheduler
    #[must_use]
    pub fn reduce_on_plateau(lr: f64, factor: f64, patience: usize, threshold: f64) -> Self {
        Self::new(
            lr,
            ElasticPinnLrScheduler::ReduceOnPlateau {
                factor,
                patience,
                threshold,
            },
        )
    }

    /// Get current learning rate
    #[must_use]
    pub fn get_lr(&self) -> f64 {
        self.current_lr
    }

    /// Step the scheduler using the standalone cosine horizon of 1,000 epochs.
    ///
    /// Updates learning rate based on epoch and optionally loss value.
    /// In a managed run, a manual step advances the epoch but its standalone
    /// rate is replaced by the managed horizon's rate when training resumes.
    ///
    /// # Arguments
    ///
    /// * `loss` - Current loss value (for ReduceOnPlateau)
    pub fn step(&mut self, loss: Option<f64>) {
        self.step_with_horizon(loss, Self::STANDALONE_COSINE_HORIZON);
    }

    pub(super) fn rate_for_horizon(&self, horizon: usize) -> f64 {
        let ElasticPinnLrScheduler::CosineAnnealing { lr_min } = self.scheduler else {
            return self.current_lr;
        };
        if self.epoch >= horizon {
            return lr_min;
        }
        if self.epoch == 0 {
            return self.current_lr;
        }
        let phase = std::f64::consts::PI * (self.epoch as f64 / horizon as f64);
        lr_min + (self.initial_lr - lr_min) * 0.5 * (1.0 + phase.cos())
    }

    /// Advance to the next epoch and update its learning rate.
    ///
    /// For cosine annealing, `max_epochs` is the total epoch count at which
    /// the rate reaches its minimum. Each call computes its rate from the
    /// supplied horizon and clamps it to the minimum at and beyond that epoch.
    pub fn step_with_horizon(&mut self, loss: Option<f64>, max_epochs: usize) {
        self.epoch += 1;

        match &self.scheduler {
            ElasticPinnLrScheduler::Constant => {
                // No change
            }
            ElasticPinnLrScheduler::Exponential { decay_rate } => {
                self.current_lr = self.initial_lr * decay_rate.powf(self.epoch as f64);
            }
            ElasticPinnLrScheduler::Step { factor, step_size } => {
                if self.epoch.is_multiple_of(*step_size) {
                    self.current_lr *= factor;
                }
            }
            ElasticPinnLrScheduler::CosineAnnealing { .. } => {
                self.current_lr = self.rate_for_horizon(max_epochs);
            }
            ElasticPinnLrScheduler::ReduceOnPlateau {
                factor,
                patience,
                threshold,
            } => {
                if let Some(current_loss) = loss {
                    if current_loss < self.best_loss - threshold {
                        self.best_loss = current_loss;
                        self.plateau_count = 0;
                    } else {
                        self.plateau_count += 1;
                        if self.plateau_count >= *patience {
                            self.current_lr *= factor;
                            self.plateau_count = 0;
                            tracing::info!(
                                "ReduceOnPlateau: reducing LR to {:.6e}",
                                self.current_lr
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_scheduler() {
        let mut scheduler = LRScheduler::constant(0.01);
        assert_eq!(scheduler.get_lr(), 0.01);

        scheduler.step(None);
        assert_eq!(scheduler.get_lr(), 0.01); // Should remain constant
    }

    #[test]
    fn test_exponential_scheduler() {
        let mut scheduler = LRScheduler::exponential(0.01, 0.9);
        assert_eq!(scheduler.get_lr(), 0.01);

        scheduler.step(None);
        assert!(scheduler.get_lr() < 0.01); // Should decay
    }

    #[test]
    fn test_step_scheduler() {
        let mut scheduler = LRScheduler::step_decay(0.01, 0.5, 2);
        assert_eq!(scheduler.get_lr(), 0.01);

        scheduler.step(None);
        assert_eq!(scheduler.get_lr(), 0.01); // No change on step 1

        scheduler.step(None);
        assert_eq!(scheduler.get_lr(), 0.005); // Reduced on step 2
    }

    #[test]
    fn test_reduce_on_plateau() {
        let mut scheduler = LRScheduler::reduce_on_plateau(0.01, 0.5, 2, 0.001);

        // Initial loss
        scheduler.step(Some(1.0));
        assert_eq!(scheduler.get_lr(), 0.01);

        // No improvement
        scheduler.step(Some(1.0));
        scheduler.step(Some(1.0)); // Plateau reached
        assert_eq!(scheduler.get_lr(), 0.005); // Should reduce LR
    }

    #[test]
    fn standalone_cosine_steps_use_the_supplied_horizon() {
        let mut schedule = LRScheduler::cosine_annealing(0.01, 0.002);
        for _ in 0..4 {
            schedule.step_with_horizon(None, 4);
        }
        assert_eq!(schedule.get_lr(), 0.002);

        schedule.step_with_horizon(None, 10);
        assert_eq!(schedule.epoch, 5);
        assert!((schedule.get_lr() - 0.006).abs() < 1e-12);
        for _ in 5..11 {
            schedule.step_with_horizon(None, 10);
        }
        assert_eq!(schedule.get_lr(), 0.002);

        schedule.step(None);
        let expected = 0.006 + 0.004 * (std::f64::consts::PI * 12.0 / 1_000.0).cos();
        assert!((schedule.get_lr() - expected).abs() < 1e-12);
    }
}
