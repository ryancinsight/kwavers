use super::filter::{kuji_filter_trace, KujiFilterShape};
use eunomia::FloatElement;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array2, ArrayView2};
use tyche_sampling::{HermesSampler, Seed, SplitMix64, StandardNormal};

/// Pure-noise asymptote of the mean-of-ratios reduction statistic
/// (Build 15 / WS-C): with noise-only channel RF the reduction
/// reads ≈ 2.40 linear, independent of the RF content. Any
/// measured reduction within a few percent of this value carries
/// essentially no RF information.
pub const KUJI_PURE_NOISE_REDUCTION_ASYMPTOTE: f64 = 2.40;

/// In-band SNR headroom of the Kuji experiment's own noise floor
/// [dB, power] relative to the tissue 1P echo in the HP band
/// (WS-C bound from Kuji Figs. 8/9: the effective floor sits
/// ≈ 33 dB below the tissue echo and ~10 dB below the measured
/// in-band 3P residual, so the paper's ~31 dB tissue reduction is
/// physics-limited, not floor-limited).
pub const KUJI_EXPERIMENT_INBAND_SNR_DB: f64 = 33.0;

/// Declared physical noise floor for the corrected Kuji metric.
///
/// # The failure this prevents (Build 15 / WS-C)
///
/// Build 14's B1 added white noise at `σ = 1e-3 × max|channel RF|`
/// — nominally "−60 dB". But `max|RF|` is the direct / slab-top
/// arrival, while the ROI in-band tissue echo is only
/// `3.5 × 10⁻⁶ × max|RF|`: the imposed DAS-level in-band SNR was
/// ≈ **−23 dB** (noise ≈ 14× the signal), and B1's headline
/// reductions (2.44–2.50) sat on the statistic's pure-noise
/// asymptote ([`KUJI_PURE_NOISE_REDUCTION_ASYMPTOTE`], 2.40) at
/// every PNP — they carried essentially no RF information.
/// Removing the noise on the same RF, the tissue reduction is
/// 99.7 linear (40.0 dB) at 0.26 MPa / fc 3.0 MHz: the imposed
/// floor accounted for ≥ 100 % of the tissue-side gap at low PNP.
///
/// The invariant is therefore the **in-band SNR relative to the
/// tissue-echo level** — never a raw σ relative to `max|RF|`.
/// In B1's normalisation, the floor that reproduces the paper's
/// tissue target is `σ* ≈ 4.8 × 10⁻⁶ × max|RF|` (≈ 200× below
/// B1's σ), and the experiment's own floor
/// ([`KUJI_EXPERIMENT_INBAND_SNR_DB`]) leaves ≈ 33 dB of in-band
/// headroom.
///
/// The default for every metric entry point in this module remains
/// **no added noise** (the pre-Build-15 behaviour); a floor is
/// applied only when the caller constructs one of these and calls
/// [`add_declared_noise_to_rf`] on the channel RF before
/// beamforming.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeclaredNoiseFloor {
    /// In-band SNR [dB, power] of the added noise relative to the
    /// tissue-echo level supplied to
    /// [`add_declared_noise_to_rf`]. Positive = noise below the
    /// echo. The experiment's floor corresponds to ≈ +33 dB;
    /// B1's accidental floor was ≈ −23 dB at DAS level.
    pub inband_snr_db: f64,
    /// Seed of the deterministic Tyche `StandardNormal` counter stream.
    /// Use a distinct seed per phase record so the three phases
    /// carry independent noise, as a physical receiver does.
    pub seed: u64,
}

/// Per-channel in-band noise RMS [same units as the RF] for a
/// declared in-band SNR relative to the tissue-echo in-band RMS:
/// `σ = echo_rms · 10^(−SNR/20)`.
#[must_use]
pub fn inband_noise_sigma(tissue_echo_rms_inband: f64, inband_snr_db: f64) -> f64 {
    tissue_echo_rms_inband * 10f64.powf(-inband_snr_db / 20.0)
}

// Use the owned output as scratch. A channel is the sample coordinate and
// time is the draw coordinate, so only channels may share a Tyche fill.
fn fill_white(seed: Seed, data: &mut [f64], samples: usize) {
    let mut column = [0.0; 32];
    let mut first = 0_u64;
    for tile in data.chunks_mut(samples.saturating_mul(column.len())) {
        let channels = tile.len() / samples;
        if channels < 16 {
            for (channel, row) in (first..).zip(tile.chunks_exact_mut(samples)) {
                for (draw, value) in (0_u64..).zip(row) {
                    *value = StandardNormal::<f64, SplitMix64>::at(seed, channel, draw);
                }
            }
        } else {
            let values = &mut column[..channels];
            for (t, draw) in (0..samples).zip(0_u64..) {
                HermesSampler::<f64, SplitMix64>::fill_normal(seed, first, draw, values)
                    .expect("channel indices fit in the owned RF array");
                for (row, &value) in tile.chunks_exact_mut(samples).zip(values.iter()) {
                    row[t] = value;
                }
            }
        }
        first += channels as u64;
    }
}

/// Add a [`DeclaredNoiseFloor`] to one phase's channel RF, before
/// beamforming (spec step 4's "caller's declared noise model").
///
/// White Gaussian noise is generated per channel, passed through
/// the same Kuji high-pass (+ optional probe band) the metric
/// applies, and scaled so its **in-band RMS equals
/// [`inband_noise_sigma`]** for the caller-supplied tissue-echo
/// in-band RMS — the SNR is therefore a property of the band the
/// metric reads, not of the trace maximum. The input RF is not
/// modified; the noised copy is returned.
///
/// # Errors
/// [`KwaversError::InvalidInput`] on empty RF or a non-positive
/// tissue-echo level; propagates filter errors.
pub fn add_declared_noise_to_rf(
    rf: ArrayView2<'_, f64>,
    dt_s: f64,
    fc_hz: f64,
    shape: KujiFilterShape,
    probe_band: bool,
    tissue_echo_rms_inband: f64,
    floor: &DeclaredNoiseFloor,
) -> KwaversResult<Array2<f64>> {
    let [n_rows, n_samples] = rf.shape();
    if n_rows == 0 || n_samples == 0 || tissue_echo_rms_inband <= 0.0 {
        return Err(KwaversError::InvalidInput(
            "kuji_metric: noise floor needs non-empty RF and a positive tissue-echo level"
                .to_owned(),
        ));
    }
    let sigma = inband_noise_sigma(tissue_echo_rms_inband, floor.inband_snr_db);
    let seed = Seed::new(floor.seed);
    let mut out = Array2::zeros([n_rows, n_samples]);
    let data = out.as_slice_mut().expect("new RF array is row-major");
    fill_white(seed, data, n_samples);
    for (e, row) in data.chunks_exact_mut(n_samples).enumerate() {
        let banded = kuji_filter_trace(row, dt_s, fc_hz, shape, probe_band)?;
        let rms = (banded.iter().map(|v| v * v).sum::<f64>() / f64::from_count(n_samples)).sqrt();
        if rms <= 0.0 {
            return Err(KwaversError::InvalidInput(
                "kuji_metric: band-limited noise stream has zero RMS".to_owned(),
            ));
        }
        let scale = sigma / rms;
        for t in 0..n_samples {
            row[t] = rf[[e, t]] + scale * banded[t];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_noise_matches_legacy_addresses_through_tiles_and_tails() {
        use tyche_core::{
            Seed as OldSeed, SplitMix64 as OldAlgorithm, StandardNormal as OldNormal,
        };
        for key in [0, 42, u64::MAX] {
            for channels in [1, 15, 16, 31, 32, 33, 63, 71] {
                let mut values = vec![f64::NAN; channels * 37];
                fill_white(Seed::new(key), &mut values, 37);
                for (index, value) in values.iter().enumerate() {
                    let expected = OldNormal::<f64, OldAlgorithm>::at(
                        OldSeed::new(key),
                        (index / 37) as u64,
                        (index % 37) as u64,
                    );
                    assert_eq!(value.to_bits(), expected.to_bits());
                }
            }
        }
    }

    /// Tyche's `StandardNormal` counter stream is deterministic for a fixed
    /// `(seed, channel, draw)` address and produces distinct draws across
    /// channels and seeds.
    #[test]
    fn noise_stream_matches_tyche_standard_normal_contract() {
        let seed = Seed::new(42);
        let other_seed = Seed::new(43);
        let draw0_ch0 = StandardNormal::<f64, SplitMix64>::at(seed, 0, 0);
        let draw0_ch0_repeat = StandardNormal::<f64, SplitMix64>::at(seed, 0, 0);
        let draw0_ch1 = StandardNormal::<f64, SplitMix64>::at(seed, 1, 0);
        let draw0_other = StandardNormal::<f64, SplitMix64>::at(other_seed, 0, 0);
        assert_eq!(draw0_ch0, draw0_ch0_repeat);
        assert_ne!(draw0_ch0, draw0_ch1);
        assert_ne!(draw0_ch0, draw0_other);
        assert!(draw0_ch0.is_finite());
    }
}
