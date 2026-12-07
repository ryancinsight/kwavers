use super::BatchIterator;
use kwavers_core::error::{KwaversError, KwaversResult};
use rand::distributions::Open01;
use rand::prelude::*;

/// Adaptive sampling strategy: how collocation points are selected.
#[derive(Debug, Clone, PartialEq)]
pub enum ElasticAdaptiveSamplingStrategy {
    Uniform,
    /// `p_i ∝ r_i^α`, `keep_ratio` fraction of old points retained.
    ResidualWeighted {
        alpha: f64,
        keep_ratio: f64,
    },
    ImportanceThreshold {
        threshold: f64,
        top_k_ratio: f64,
    },
    Hybrid {
        uniform_ratio: f64,
        alpha: f64,
    },
}

impl Default for ElasticAdaptiveSamplingStrategy {
    fn default() -> Self {
        ElasticAdaptiveSamplingStrategy::ResidualWeighted {
            alpha: 1.0,
            keep_ratio: 0.0,
        }
    }
}

/// Adaptive collocation point sampler with mini-batching.
#[derive(Debug)]
pub struct AdaptiveSampler {
    pub strategy: ElasticAdaptiveSamplingStrategy,
    pub n_points: usize,
    pub batch_size: usize,
    rng: StdRng,
    current_indices: Vec<usize>,
}

impl AdaptiveSampler {
    pub fn new(
        strategy: ElasticAdaptiveSamplingStrategy,
        n_points: usize,
        batch_size: usize,
    ) -> Self {
        Self::with_seed(strategy, n_points, batch_size, 42)
    }

    pub fn with_seed(
        strategy: ElasticAdaptiveSamplingStrategy,
        n_points: usize,
        batch_size: usize,
        seed: u64,
    ) -> Self {
        Self {
            strategy,
            n_points,
            batch_size,
            rng: StdRng::seed_from_u64(seed),
            current_indices: (0..n_points).collect(),
        }
    }

    /// Select exactly `n_points` distinct candidate indices and update the batch pool.
    ///
    /// Where there are too few eligible weighted or threshold candidates,
    /// fill the remaining slots uniformly from the unused candidates.
    ///
    /// # Errors
    /// Returns `InvalidInput` for an empty candidate pool or when the requested
    /// sample is larger than the pool.
    pub fn resample(&mut self, residuals: &[f64]) -> KwaversResult<Vec<usize>> {
        let n_candidates = residuals.len();
        if n_candidates == 0 {
            return Err(KwaversError::InvalidInput(
                "No candidate points for resampling".into(),
            ));
        }
        if self.n_points > n_candidates {
            return Err(KwaversError::InvalidInput(format!(
                "Requested {} points but only {} candidates available",
                self.n_points, n_candidates
            )));
        }

        let mut selected = Vec::with_capacity(self.n_points);
        match self.strategy {
            ElasticAdaptiveSamplingStrategy::Uniform => {}
            ElasticAdaptiveSamplingStrategy::ResidualWeighted { alpha, keep_ratio } => {
                let n_new = ((1.0 - keep_ratio) * self.n_points as f64) as usize;
                let n_keep = self.n_points.saturating_sub(n_new);
                if n_keep > 0 {
                    selected.extend(
                        self.current_indices
                            .iter()
                            .copied()
                            .filter(|&index| index < n_candidates)
                            .choose_multiple(&mut self.rng, n_keep),
                    );
                }
                self.extend_weighted_sample(residuals, alpha, &mut selected);
            }
            ElasticAdaptiveSamplingStrategy::ImportanceThreshold {
                threshold,
                top_k_ratio,
            } => {
                let mut candidates: Vec<_> = residuals
                    .iter()
                    .map(|residual| residual.abs())
                    .enumerate()
                    .filter(|&(_, magnitude)| magnitude >= threshold)
                    .collect();
                candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
                let k = ((top_k_ratio * candidates.len() as f64) as usize)
                    .max(self.n_points)
                    .min(candidates.len());
                candidates[..k].shuffle(&mut self.rng);
                selected.extend(
                    candidates
                        .into_iter()
                        .take(k.min(self.n_points))
                        .map(|(i, _)| i),
                );
            }
            ElasticAdaptiveSamplingStrategy::Hybrid {
                uniform_ratio,
                alpha,
            } => {
                let n_uniform =
                    ((uniform_ratio * self.n_points as f64) as usize).min(self.n_points);
                if n_uniform > 0 {
                    selected.extend((0..n_candidates).choose_multiple(&mut self.rng, n_uniform));
                }
                self.extend_weighted_sample(residuals, alpha, &mut selected);
            }
        }

        let missing = self.n_points - selected.len();
        if missing > 0 {
            let fill = Self::unselected_indices(n_candidates, &selected)
                .choose_multiple(&mut self.rng, missing);
            selected.extend(fill);
        }
        self.current_indices = selected.clone();
        Ok(selected)
    }

    fn unselected_indices(n_candidates: usize, selected: &[usize]) -> impl Iterator<Item = usize> {
        let mut available = vec![true; n_candidates];
        for &index in selected {
            available[index] = false;
        }
        available
            .into_iter()
            .enumerate()
            .filter_map(|(index, unused)| unused.then_some(index))
    }

    fn extend_weighted_sample(&mut self, residuals: &[f64], alpha: f64, selected: &mut Vec<usize>) {
        let n_weighted = self.n_points - selected.len();
        if n_weighted == 0 {
            return;
        }
        // Compare weighted random keys in log space. Normalizing the weights
        // would multiply every log key by the same factor and cannot change ranks.
        let mut keys: Vec<_> = Self::unselected_indices(residuals.len(), selected)
            .map(|index| (index, residuals[index].abs().powf(alpha)))
            .filter(|&(_, weight)| weight > 0.0)
            .map(|(index, weight)| {
                let u: f64 = self.rng.sample(Open01);
                (index, u.ln() / weight)
            })
            .collect();
        keys.sort_by(|a, b| b.1.total_cmp(&a.1));
        selected.extend(keys.into_iter().take(n_weighted).map(|(index, _)| index));
    }

    pub fn iter_batches(&mut self) -> BatchIterator {
        let mut indices = self.current_indices.clone();
        indices.shuffle(&mut self.rng);
        let batch_size = if self.batch_size == 0 {
            indices.len()
        } else {
            self.batch_size
        };
        BatchIterator::new(indices, batch_size)
    }

    pub fn current_indices(&self) -> &[usize] {
        &self.current_indices
    }

    pub fn n_batches(&self) -> usize {
        let n = self.current_indices.len();
        if self.batch_size == 0 {
            usize::from(n != 0)
        } else {
            n.div_ceil(self.batch_size)
        }
    }
}
