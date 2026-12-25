//! Crank–Nicolson march of the axisymmetric parabolic diffraction term.
//!
//! One step of `Δz` solves `(I − σL) p⁺ = (I + σL) p` with `σ = i Δz/(4 k₀)` and
//! the radial Laplacian `L` on cell centres `r = (i + ½) Δr`. The matrices depend
//! on neither the field nor the retarded time, so they are factored once per
//! step size. Every time sample is then its own tridiagonal solve, so blocks of
//! [`SAMPLES`] of them march in parallel.

use kwavers_core::constants::numerical::TWO_PI;
use kwavers_math::fft::Complex64;
use leto::Array2;
use moirai_parallel::{for_each_chunk_mut_enumerated_with, Adaptive};

use super::CylindricalKZKConfig;

/// Time samples in a block. One radius of a block is 1 KiB.
const SAMPLES: usize = 64;

/// The zero field beyond both ends of the radius.
const BEYOND: [Complex64; SAMPLES] = [Complex64::new(0.0, 0.0); SAMPLES];

/// One radial row of `I + σL` and of the factored `I − σL`.
#[derive(Debug)]
struct Row {
    /// `I + σL`: the inner, own and outer neighbour.
    explicit: [Complex64; 3],
    /// `I − σL`: the inner neighbour before elimination.
    lower: Complex64,
    /// Inverse of the pivot that elimination leaves.
    inverse_pivot: Complex64,
    /// Outer neighbour divided by the pivot.
    upper: Complex64,
}

#[derive(Debug)]
pub(super) struct RadialCrankNicolson {
    step_size: f64,
    k0: f64,
    rows: Vec<Row>,
    /// The advanced field as `[block][radius][sample]`.
    advanced: Vec<Complex64>,
}

impl RadialCrankNicolson {
    pub(super) fn new(config: &CylindricalKZKConfig, radii: &[f64], step_size: f64) -> Self {
        let dr2 = config.dr * config.dr;
        let k0 = TWO_PI * config.frequency / config.c0;
        let sigma = Complex64::new(0.0, step_size / (4.0 * k0));
        let zero = Complex64::default();
        let one = Complex64::new(1.0, 0.0);
        let last = radii.len() - 1;
        let mut previous_upper = zero;
        let rows = radii
            .iter()
            .enumerate()
            .map(|(i, &r)| {
                let ratio = config.dr / (2.0 * r);
                // The innermost cell has no inner face, and the field ends beyond the last.
                let inner = if i == 0 { 0.0 } else { (1.0 - ratio) / dr2 };
                let outer = if i == last { 0.0 } else { (1.0 + ratio) / dr2 };
                let (inner, own, outer) = (sigma * inner, sigma * (-2.0 / dr2), sigma * outer);
                let lower = -inner;
                let inverse_pivot = one / (one - own - lower * previous_upper);
                previous_upper = -outer * inverse_pivot;
                Row {
                    explicit: [inner, one + own, outer],
                    lower,
                    inverse_pivot,
                    upper: previous_upper,
                }
            })
            .collect();
        Self {
            step_size,
            k0,
            rows,
            advanced: vec![zero; radii.len() * config.nt],
        }
    }

    /// Whether the factors hold for this step and the configured frequency.
    pub(super) fn matches(&self, config: &CylindricalKZKConfig, step_size: f64) -> bool {
        self.step_size == step_size && self.k0 == TWO_PI * config.frequency / config.c0
    }

    /// Advance the field `[nr, nt]` by one step.
    pub(super) fn apply(&mut self, field: &mut Array2<Complex64>) {
        let [nr, nt] = field.shape();
        let rows = &self.rows;
        let values = field
            .as_slice_mut()
            .expect("invariant: cylindrical KZK pressure is standard-layout");
        let source: &[Complex64] = values;
        for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(
            &mut self.advanced,
            nr * SAMPLES,
            |index, block| {
                let width = block.len() / nr;
                // The samples of this block at radius `i`, before the step.
                let before = |i: usize| match source.chunks_exact(nt).nth(i) {
                    Some(series) => &series[index * SAMPLES..][..width],
                    None => &BEYOND[..width],
                };
                let mut inner = &BEYOND[..width];
                for (i, row) in rows.iter().enumerate() {
                    let (solved, rest) = block.split_at_mut(i * width);
                    let solved = solved.rchunks_exact(width).next().unwrap_or(&BEYOND);
                    let (own, outer) = (before(i), before(i + 1));
                    let [to_inner, to_own, to_outer] = row.explicit;
                    for ((((value, &own), &inner), &outer), &solved) in rest[..width]
                        .iter_mut()
                        .zip(own)
                        .zip(inner)
                        .zip(outer)
                        .zip(solved)
                    {
                        let explicit = to_own * own + to_inner * inner + to_outer * outer;
                        *value = (explicit - row.lower * solved) * row.inverse_pivot;
                    }
                    inner = own;
                }
                for (i, row) in rows.iter().enumerate().rev().skip(1) {
                    let (current, solved) = block[i * width..].split_at_mut(width);
                    for (value, &solved) in current.iter_mut().zip(&solved[..width]) {
                        *value -= row.upper * solved;
                    }
                }
            },
        );
        let advanced = &self.advanced;
        for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(values, nt, |i, series| {
            for (index, samples) in series.chunks_mut(SAMPLES).enumerate() {
                let start = index * SAMPLES * nr + i * samples.len();
                samples.copy_from_slice(&advanced[start..][..samples.len()]);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(I + factor·L) p` at one point, from the finite-volume Laplacian on
    /// cell centres `r = (i + ½) Δr` with a zero field beyond the last cell.
    fn operator(
        field: &Array2<Complex64>,
        dr: f64,
        factor: Complex64,
        i: usize,
        t: usize,
    ) -> Complex64 {
        let [nr, _] = field.shape();
        let at = |i: usize| {
            if i < nr {
                field[[i, t]]
            } else {
                Complex64::default()
            }
        };
        let centre = (i as f64 + 0.5) * dr;
        let (inner_face, outer_face) = (i as f64 * dr, (i + 1) as f64 * dr);
        let mut flux = (at(i + 1) - at(i)) * outer_face;
        if i > 0 {
            flux -= (at(i) - at(i - 1)) * inner_face;
        }
        at(i) + factor * flux * (1.0 / (centre * dr * dr))
    }

    #[test]
    fn a_step_solves_the_crank_nicolson_equation() {
        let config = CylindricalKZKConfig {
            nr: 40,
            nt: 2 * SAMPLES + 9,
            dr: 3.0e-4,
            ..CylindricalKZKConfig::default()
        };
        let radii: Vec<f64> = (0..config.nr)
            .map(|i| (i as f64 + 0.5) * config.dr)
            .collect();
        let before = Array2::from_shape_fn([config.nr, config.nt], |[i, t]| {
            let phase = (i * i + 7 * t) as f64;
            Complex64::new(phase.sin(), phase.cos())
        });
        for step_size in [2.5e-4, -2.5e-4, 4.0e-3] {
            let mut after = before.clone();
            let mut march = RadialCrankNicolson::new(&config, &radii, step_size);
            march.apply(&mut after);
            let k0 = TWO_PI * config.frequency / config.c0;
            let sigma = Complex64::new(0.0, step_size / (4.0 * k0));
            for i in 0..config.nr {
                for t in 0..config.nt {
                    let left = operator(&after, config.dr, -sigma, i, t);
                    let right = operator(&before, config.dr, sigma, i, t);
                    assert!(
                        (left - right).norm() <= 1.0e-12,
                        "step {step_size}, ({i}, {t}): {left:?} and {right:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn factors_hold_for_one_step_size_and_frequency() {
        let config = CylindricalKZKConfig::default();
        let march = RadialCrankNicolson::new(&config, &[0.5 * config.dr, 1.5 * config.dr], 1e-4);
        assert!(march.matches(&config, 1e-4));
        assert!(!march.matches(&config, 2e-4));
        let higher = CylindricalKZKConfig {
            frequency: 2.0 * config.frequency,
            ..config
        };
        assert!(!march.matches(&higher, 1e-4));
    }
}
