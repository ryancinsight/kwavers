use super::*;
// Canonical type was renamed `SamplingStrategy` → `ElasticAdaptiveSamplingStrategy`;
// alias keeps these tests reading against the public name.
use super::ElasticAdaptiveSamplingStrategy as SamplingStrategy;

#[test]
fn test_adaptive_sampler_creation() {
    let sampler = AdaptiveSampler::new(SamplingStrategy::Uniform, 100, 32);
    assert_eq!(sampler.n_points, 100);
    assert_eq!(sampler.batch_size, 32);
}

#[test]
fn test_uniform_sampling() {
    let mut sampler = AdaptiveSampler::new(SamplingStrategy::Uniform, 50, 0);
    let residuals = vec![1.0; 100];
    let indices = sampler.resample(&residuals).unwrap();
    assert_eq!((indices.len()), 50);
    assert!(indices.iter().all(|&i| i < 100));
}

#[test]
fn test_residual_weighted_sampling() {
    let mut sampler = AdaptiveSampler::with_seed(
        SamplingStrategy::ResidualWeighted {
            alpha: 1.0,
            keep_ratio: 0.0,
        },
        50,
        0,
        42,
    );
    let mut residuals = vec![0.01; 100];
    for r in residuals.iter_mut().take(10) {
        *r = 100.0;
    }
    let indices = sampler.resample(&residuals).unwrap();
    assert_eq!((indices.len()), 50);
    assert!(indices.iter().all(|&i| i < 100));
    let high_residual_count = indices.iter().filter(|&&i| i < 10).count();
    assert!(high_residual_count > 0);
}

#[test]
fn test_batch_iterator() {
    let mut sampler = AdaptiveSampler::new(SamplingStrategy::Uniform, 100, 32);
    let batches: Vec<Vec<usize>> = sampler.iter_batches().collect();
    assert_eq!((batches.len()), 4);
    assert_eq!(batches[0].len(), 32);
    assert_eq!(batches[1].len(), 32);
    assert_eq!(batches[2].len(), 32);
    assert_eq!(batches[3].len(), 4);
    let all_indices: std::collections::HashSet<usize> =
        batches.iter().flat_map(|b| b.iter().copied()).collect();
    assert_eq!((all_indices.len()), 100);
}

#[test]
fn test_importance_threshold() {
    let mut sampler = AdaptiveSampler::new(
        SamplingStrategy::ImportanceThreshold {
            threshold: 1.0,
            top_k_ratio: 0.5,
        },
        20,
        0,
    );
    let mut residuals = vec![0.1; 100];
    for r in residuals.iter_mut().take(40) {
        *r = 2.0;
    }
    let indices = sampler.resample(&residuals).unwrap();
    assert_eq!((indices.len()), 20);
    assert!(indices.iter().all(|&i| i < 40));
}

#[test]
fn test_hybrid_sampling() {
    let mut sampler = AdaptiveSampler::new(
        SamplingStrategy::Hybrid {
            uniform_ratio: 0.5,
            alpha: 1.0,
        },
        100,
        0,
    );
    let mut residuals = vec![0.1; 200];
    for r in residuals.iter_mut().take(20) {
        *r = 10.0;
    }
    let indices = sampler.resample(&residuals).unwrap();
    assert_eq!((indices.len()), 100);
    let high_residual_count = indices.iter().filter(|&&i| i < 20).count();
    assert!(high_residual_count > 10);
    assert!(indices.iter().any(|&i| i >= 100));
}

#[test]
fn test_n_batches() {
    let sampler1 = AdaptiveSampler::new(SamplingStrategy::Uniform, 100, 32);
    assert_eq!(sampler1.n_batches(), 4);

    let sampler2 = AdaptiveSampler::new(SamplingStrategy::Uniform, 100, 0);
    assert_eq!(sampler2.n_batches(), 1);

    let sampler3 = AdaptiveSampler::new(SamplingStrategy::Uniform, 100, 25);
    assert_eq!(sampler3.n_batches(), 4);
}

fn assert_sampling_state(sampler: &mut AdaptiveSampler, indices: &[usize], n_candidates: usize) {
    use std::collections::HashSet;

    let selected: HashSet<_> = indices.iter().copied().collect();
    assert_eq!(indices.len(), sampler.n_points);
    assert_eq!(selected.len(), sampler.n_points);
    assert!(indices.iter().all(|&i| i < n_candidates));
    assert_eq!(sampler.current_indices(), indices);

    let n_batches = sampler.n_batches();
    let batches: Vec<_> = sampler.iter_batches().collect();
    assert_eq!(batches.len(), n_batches);
    let batched: Vec<_> = batches.into_iter().flatten().collect();
    assert_eq!(batched.len(), indices.len());
    assert_eq!(batched.into_iter().collect::<HashSet<_>>(), selected);
}

#[test]
fn sparse_residuals_and_thresholds_fill_the_full_sample() {
    let mut residuals = vec![0.0; 1000];
    residuals[..30].fill(-2.0);
    for strategy in [
        SamplingStrategy::ResidualWeighted {
            alpha: 1.0,
            keep_ratio: 0.0,
        },
        SamplingStrategy::ImportanceThreshold {
            threshold: 1.5,
            top_k_ratio: 0.5,
        },
    ] {
        let mut sampler = AdaptiveSampler::new(strategy, 200, 32);
        let indices = sampler.resample(&residuals).unwrap();
        assert!((0..30).all(|i| indices.contains(&i)));
        assert_sampling_state(&mut sampler, &indices, residuals.len());
    }
}

#[test]
fn retained_indices_are_excluded_from_new_draws_and_stay_in_range() {
    let mut sampler = AdaptiveSampler::new(
        SamplingStrategy::ResidualWeighted {
            alpha: 1.0,
            keep_ratio: 0.5,
        },
        10,
        4,
    );

    let mut residuals = vec![0.0; 60];
    residuals[..10].fill(1.0);
    let first = sampler.resample(&residuals).unwrap();
    assert!(first.iter().all(|&i| i < 10));
    assert_sampling_state(&mut sampler, &first, residuals.len());

    residuals[..10].fill(0.0);
    residuals[50..].fill(1.0);
    let second = sampler.resample(&residuals).unwrap();
    assert_eq!(second.iter().filter(|&&i| i >= 50).count(), 5);
    assert_sampling_state(&mut sampler, &second, residuals.len());

    let third = sampler.resample(&[1.0; 10]).unwrap();
    assert_sampling_state(&mut sampler, &third, 10);
}

#[test]
fn hybrid_samples_without_replacement_and_fills_zero_weight_budget() {
    let mut sampler = AdaptiveSampler::new(
        SamplingStrategy::Hybrid {
            uniform_ratio: 0.5,
            alpha: 1.0,
        },
        500,
        64,
    );
    for residual in [1.0, 0.0] {
        let indices = sampler.resample(&vec![residual; 1000]).unwrap();
        assert_sampling_state(&mut sampler, &indices, 1000);
    }
}

#[test]
fn all_zero_weights_and_empty_threshold_use_uniform_fallback() {
    for strategy in [
        SamplingStrategy::ResidualWeighted {
            alpha: 1.0,
            keep_ratio: 0.0,
        },
        SamplingStrategy::ImportanceThreshold {
            threshold: 2.0,
            top_k_ratio: 0.5,
        },
    ] {
        let mut sampler = AdaptiveSampler::new(strategy, 20, 0);
        let indices = sampler.resample(&[0.0; 30]).unwrap();
        assert_sampling_state(&mut sampler, &indices, 30);
    }
}

#[test]
fn uniform_resampling_updates_batches_including_an_empty_sample() {
    let mut sampler = AdaptiveSampler::new(SamplingStrategy::Uniform, 30, 8);
    let indices = sampler.resample(&[1.0; 60]).unwrap();
    assert_sampling_state(&mut sampler, &indices, 60);

    sampler.n_points = 0;
    sampler.batch_size = 0;
    let empty = sampler.resample(&[1.0; 60]).unwrap();
    assert_sampling_state(&mut sampler, &empty, 60);
}
