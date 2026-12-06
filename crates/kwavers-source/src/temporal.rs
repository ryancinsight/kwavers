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
    pub fn new(channels: Vec<TemporalChannel>, mask: &Array3<f64>, hard: bool) -> KwaversResult<Self> {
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
                return Err(invalid("signed weights on delayed hard boundaries are unsupported"));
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
            rows.push(Row { cell, mask: combined, start, end: terms.len(), value: 0.0, active: false });
        }
        for (cell, &weight) in mask.indexed_iter() {
            if !weight.is_finite() || (weight != 0.0 && rows.binary_search_by_key(&cell, |r| r.cell).is_err()) {
                return Err(invalid("missing or invalid temporal channel"));
            }
        }
        let samples = vec![0.0; delays.len()];
        Ok(Self { delays, samples, rows, terms })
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
            *slot = if amplitude.abs() < EPS { 0.0 } else { amplitude };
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
