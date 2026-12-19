//! Prepared sparse temporal channels; independent of solver normalization.
use crate::Source;
use aequitas::systems::si::{quantities::Time, units::Second};
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;
use std::collections::BTreeMap;

const EPS: f64 = 1e-12;

/// A channel uses the original logical mask's geometry and a typed delay.
#[derive(Debug)]
pub struct TemporalChannel {
    pub delay: Time<f64>,
    pub weight: f64,
    pub cells: Vec<[usize; 3]>,
}

#[derive(Debug)]
struct Row {
    cell: [usize; 3],
    mask: f64,
    start: usize,
    end: usize,
    value: f64,
    active: bool,
}

/// Sparse aperture topology and reusable channel/voxel buffers.
#[derive(Debug)]
pub struct PreparedChannels {
    delays: Vec<Time<f64>>,
    samples: Vec<f64>,
    rows: Vec<Row>,
    terms: Vec<(usize, f64)>,
}

fn invalid(message: &str) -> KwaversError {
    KwaversError::InvalidInput(message.to_owned())
}

impl PreparedChannels {
    /// Prepare and validate against the original logical mask.
    /// # Errors
    /// Invalid timing, weights, indices or mask disagreement.
    pub fn new(
        channels: Vec<TemporalChannel>,
        mask: &Array3<f64>,
        hard: bool,
    ) -> KwaversResult<Self> {
        let mut delays = Vec::new();
        let mut map = BTreeMap::<[usize; 3], Vec<(usize, f64)>>::new();
        let shape = mask.shape();
        for channel in channels {
            if !channel.delay.in_unit::<Second>().is_finite() || !channel.weight.is_finite() {
                return Err(invalid("non-finite temporal channel"));
            }
            if channel.weight == 0.0 || channel.cells.is_empty() {
                continue;
            }
            if hard && channel.weight < 0.0 {
                return Err(invalid(
                    "signed weights on delayed hard boundaries are unsupported",
                ));
            }
            let index = delays.len();
            delays.push(channel.delay);
            for cell in channel.cells {
                if (0..3).any(|axis| cell[axis] >= shape[axis]) {
                    return Err(invalid("temporal channel cell outside grid"));
                }
                map.entry(cell).or_default().push((index, channel.weight));
            }
        }
        let mut rows = Vec::with_capacity(map.len());
        let mut terms = Vec::new();
        for (cell, entries) in map {
            let combined = entries.iter().fold(0.0, |sum, &(_, w)| sum + w);
            if !combined.is_finite() || combined != mask[cell] {
                return Err(invalid("temporal channels disagree with logical mask"));
            }
            let start = terms.len();
            terms.extend(entries);
            rows.push(Row {
                cell,
                mask: combined,
                start,
                end: terms.len(),
                value: 0.0,
                active: false,
            });
        }
        for (cell, &weight) in mask.indexed_iter() {
            if !weight.is_finite()
                || (weight != 0.0 && rows.binary_search_by_key(&cell, |r| r.cell).is_err())
            {
                return Err(invalid("missing or invalid temporal channel"));
            }
        }
        let samples = vec![0.0; delays.len()];
        Ok(Self {
            delays,
            samples,
            rows,
            terms,
        })
    }

    /// Evaluate once per live channel; negative time is owned by the Signal.
    /// # Errors
    /// Rejects nonfinite shifted times, amplitudes and assembled values.
    pub fn sample(&mut self, source: &dyn Source, time: Time<f64>) -> KwaversResult<bool> {
        let mut any = false;
        for (slot, &delay) in self.samples.iter_mut().zip(&self.delays) {
            let shifted = (time - delay).in_unit::<Second>();
            if !shifted.is_finite() {
                return Err(invalid("non-finite shifted source time"));
            }
            let amplitude = source.amplitude(shifted);
            if !amplitude.is_finite() {
                return Err(invalid("non-finite temporal amplitude"));
            }
            *slot = if amplitude.abs() < EPS {
                0.0
            } else {
                amplitude
            };
            any |= *slot != 0.0;
        }
        for row in &mut self.rows {
            row.value = 0.0;
            row.active = false;
            for &(channel, weight) in &self.terms[row.start..row.end] {
                let amplitude = self.samples[channel];
                row.value += amplitude * weight;
                row.active |= amplitude != 0.0;
            }
            if !row.value.is_finite() {
                return Err(invalid("non-finite temporal voxel contribution"));
            }
        }
        Ok(any)
    }

    /// Apply the solver's original logical normalization once.
    pub fn add_into(&self, field: &mut Array3<f64>, scale: f64) {
        for row in &self.rows {
            if row.active {
                field[row.cell] += row.value * scale;
            }
        }
    }

    /// Hard pressure: normalize by local static positive weight, not active weight.
    pub fn assign_boundary(&self, field: &mut Array3<f64>) {
        for row in &self.rows {
            if row.active && row.mask > 0.0 {
                field[row.cell] = row.value / row.mask;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_grid::Grid;
    use kwavers_signal::{NullSignal, Signal};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct Pulse {
        calls: AtomicUsize,
        signal: NullSignal,
    }

    impl Source for Pulse {
        fn create_mask(&self, grid: &Grid) -> Array3<f64> {
            grid.array_zeros()
        }

        fn amplitude(&self, time: f64) -> f64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if (1.0..4.0).contains(&time) {
                1.0
            } else {
                0.0
            }
        }

        fn positions(&self) -> Vec<(f64, f64, f64)> {
            Vec::new()
        }

        fn signal(&self) -> &dyn Signal {
            &self.signal
        }
    }

    fn channels() -> Vec<TemporalChannel> {
        vec![
            TemporalChannel {
                delay: Time::from_unit::<Second>(0.0),
                weight: 1.0,
                cells: vec![[1, 0, 1], [2, 0, 1]],
            },
            TemporalChannel {
                delay: Time::from_unit::<Second>(2.0),
                weight: 2.0,
                cells: vec![[2, 0, 1], [3, 0, 1]],
            },
        ]
    }

    fn mask() -> Array3<f64> {
        let mut mask = Array3::zeros([5, 4, 4]);
        mask[[1, 0, 1]] = 1.0;
        mask[[2, 0, 1]] = 3.0;
        mask[[3, 0, 1]] = 2.0;
        mask
    }

    #[test]
    fn overlap_preserves_additive_and_hard_boundary_contracts() {
        let pulse = Pulse {
            calls: AtomicUsize::new(0),
            signal: NullSignal::new(),
        };
        let mut plan = PreparedChannels::new(channels(), &mask(), true).unwrap();
        for (step, expected) in [0.0, 1.0, 1.0, 3.0, 2.0, 2.0, 0.0, 0.0]
            .into_iter()
            .enumerate()
        {
            plan.sample(&pulse, Time::from_unit::<Second>(step as f64))
                .unwrap();
            let mut additive = Array3::from_elem([5, 4, 4], 5.0);
            let mut hard = additive.clone();
            plan.add_into(&mut additive, 1.0);
            plan.assign_boundary(&mut hard);
            plan.assign_boundary(&mut hard);
            assert_eq!(additive[[2, 0, 1]], 5.0 + expected);
            assert_eq!(
                hard[[2, 0, 1]],
                if expected == 0.0 { 5.0 } else { expected / 3.0 }
            );
            assert_eq!(hard[[0, 0, 0]], 5.0);
            assert_eq!(pulse.calls.load(Ordering::Relaxed), (step + 1) * 2);
        }
    }

    #[test]
    fn rejects_missing_geometry_and_invalid_delays() {
        let mut wrong = mask();
        wrong[[0, 0, 0]] = 1.0;
        assert!(PreparedChannels::new(channels(), &wrong, false).is_err());
        let mut invalid_channels = channels();
        invalid_channels[1].delay = Time::from_unit::<Second>(f64::NAN);
        assert!(PreparedChannels::new(invalid_channels, &mask(), false).is_err());
    }

    #[test]
    fn silent_channels_do_not_change_unexcited_boundary_cells() {
        let pulse = Pulse {
            calls: AtomicUsize::new(0),
            signal: NullSignal::new(),
        };
        // The delayed channel samples before pulse start; denominator stays static.
        let mut plan = PreparedChannels::new(channels(), &mask(), true).unwrap();
        plan.sample(&pulse, Time::from_unit::<Second>(1.0)).unwrap();
        let mut hard = Array3::from_elem([5, 4, 4], 5.0);
        plan.assign_boundary(&mut hard);
        assert_eq!(hard[[2, 0, 1]], 1.0 / 3.0);
        assert_eq!(hard[[3, 0, 1]], 5.0);
    }

    #[test]
    #[ignore = "host injection microbenchmark; run in release mode with --ignored --nocapture"]
    fn sparse_temporal_injection_benchmark() {
        use std::{hint::black_box, time::Instant};
        let shape = [128, 128, 128];
        let mut mask = Array3::zeros(shape);
        let cells: Vec<_> = (0..96)
            .flat_map(|x| (0..96).map(move |z| [x, 64, z]))
            .collect();
        for &cell in &cells {
            mask[cell] = 1.0;
        }
        let mut plan = PreparedChannels::new(
            vec![TemporalChannel {
                delay: Time::from_unit::<Second>(0.25),
                weight: 1.0,
                cells,
            }],
            &mask,
            false,
        )
        .unwrap();
        let pulse = Pulse {
            calls: AtomicUsize::new(0),
            signal: NullSignal::new(),
        };
        let mut sparse = Array3::zeros(shape);
        let mut dense = sparse.clone();
        let start = Instant::now();
        for _ in 0..500 {
            plan.sample(&pulse, Time::from_unit::<Second>(2.0)).unwrap();
            plan.add_into(black_box(&mut sparse), 1.0);
        }
        let sparse_time = start.elapsed();
        let start = Instant::now();
        for _ in 0..500 {
            for (dst, &weight) in black_box(&mut dense).iter_mut().zip(mask.iter()) {
                *dst += weight;
            }
        }
        let dense_time = start.elapsed();
        assert_eq!(sparse, dense);
        eprintln!("sparse {sparse_time:?}; dense {dense_time:?}; 500 steps");
    }
}
