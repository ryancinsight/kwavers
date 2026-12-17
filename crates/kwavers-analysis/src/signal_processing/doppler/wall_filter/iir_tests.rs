//! IIR wall-filter tests (#1821): steady-state start, bilinear response and
//! a clutter-plus-flow Kasai oracle.

use super::*;
use eunomia::Complex64;
use leto::Array3;
use std::f64::consts::PI;

const PRF: f64 = 4.0e3;

fn iir_wall_filter(cutoff: f64) -> WallFilter {
    let cfg = WallFilterConfig {
        filter_type: WallFilterType::IIR {
            cutoff_frequency: Frequency::from_base(cutoff),
        },
    };
    WallFilter::new(cfg, Frequency::from_base(PRF))
}

fn ensemble(samples: impl Iterator<Item = Complex64>) -> Array3<Complex64> {
    let samples: Vec<Complex64> = samples.collect();
    let mut iq = Array3::<Complex64>::zeros((samples.len(), 1, 1));
    for (n, &v) in samples.iter().enumerate() {
        iq[[n, 0, 0]] = v;
    }
    iq
}

/// Kasai lag-one phase `arg Σ conj(y_n)·y_{n+1}` (Kasai et al. 1985,
/// IEEE Trans. Sonics Ultrason. 32(3), eq. 12).
fn kasai_phase(y: &Array3<Complex64>) -> f64 {
    let n = y.shape()[0];
    let r1 = (0..n - 1)
        .map(|k| y[[k, 0, 0]].conj() * y[[k + 1, 0, 0]])
        .sum::<Complex64>();
    r1.im.atan2(r1.re)
}

/// Stationary clutter is the steady state the filter starts in, so a
/// constant ensemble is cancelled at every pulse, not only asymptotically.
#[test]
fn wall_filter_iir_constant_ensemble_outputs_zero() {
    let c = Complex64::new(2.0, -1.0);
    let iq = Array3::from_elem((8, 2, 3), c);
    let out = iir_wall_filter(100.0).apply(&iq.view()).unwrap();
    for v in out.iter() {
        assert!(v.norm() < 1e-12, "clutter leaked: {v}");
    }
}

/// Bilinear first-order Butterworth: half power at f_c and unity gain at
/// PRF/2 (Oppenheim & Schafer 2009, §7.2). The previous `α = exp(−2π f_c/PRF)`
/// design gave −5.9 dB at f_c and −3.2 dB at PRF/2 for f_c = 0.1·PRF.
#[test]
fn wall_filter_iir_has_half_power_at_cutoff_and_unity_nyquist_gain() {
    let cutoff = 0.1 * PRF;
    let n = 4096;
    for (frequency, expected) in [(cutoff, 0.5), (0.5 * PRF, 1.0)] {
        let phase = 2.0 * PI * frequency / PRF;
        let iq = ensemble((0..n).map(|k| Complex64::from_polar(1.0, phase * k as f64)));
        let out = iir_wall_filter(cutoff).apply(&iq.view()).unwrap();
        let tail = n / 2..n;
        let power =
            tail.clone().map(|k| out[[k, 0, 0]].norm_sqr()).sum::<f64>() / tail.len() as f64;
        assert!(
            (power - expected).abs() < 1e-9,
            "f = {frequency} Hz: power gain {power}, expected {expected}"
        );
    }
}

/// Kasai oracle: one scatterer with phase step φ per pulse under stationary
/// clutter 40 dB above it. Zero-state filtering left the clutter step
/// transient in the ensemble and reported 0.7 % of φ (#1821); the steady-state
/// start leaves only the blood signal's own start-up bias (a few per cent at
/// N = 16, larger for short ensembles).
#[test]
fn wall_filter_iir_recovers_kasai_phase_under_strong_clutter() {
    let clutter = Complex64::from_polar(100.0, 0.3);
    for (pulses, phi, bound) in [
        (16, PI / 2.0, 0.05),
        (16, PI / 4.0, 0.05),
        (10, PI / 2.0, 0.08),
    ] {
        let iq =
            ensemble((0..pulses).map(|k| Complex64::from_polar(1.0, phi * k as f64) + clutter));
        let out = iir_wall_filter(0.1 * PRF).apply(&iq.view()).unwrap();
        let estimate = kasai_phase(&out);
        assert!(
            ((estimate - phi) / phi).abs() < bound,
            "N = {pulses}, φ = {phi}: Kasai phase {estimate}"
        );
    }
}

/// IIR high-pass: alternating Nyquist-frequency input passes through with gain.
///
/// For x`N` = (-1)^n · c, the difference x`N` − x[n-1] alternates with
/// magnitude 2|c|, producing a response near the HPF passband.
#[test]
fn wall_filter_iir_alternating_input_is_passed() {
    let prf = 4.0e3_f64;
    let cfg = WallFilterConfig {
        filter_type: WallFilterType::IIR {
            cutoff_frequency: Frequency::from_base(100.0),
        },
    };
    let wf = WallFilter::new(cfg, Frequency::from_base(prf));
    let a = Complex64::new(1.0, 0.0);
    let ensemble = 16;
    let mut iq = Array3::<Complex64>::zeros((ensemble, 1, 1));
    for n in 0..ensemble {
        iq[[n, 0, 0]] = if n.is_multiple_of(2) { a } else { -a };
    }
    let out = wf.apply(&iq.view()).unwrap();
    let dc_input_energy: f64 = iq.iter().map(|v| v.norm_sqr()).sum();
    let out_energy: f64 = out.iter().map(|v| v.norm_sqr()).sum();
    // For a Nyquist-frequency input through a HPF the steady-state gain
    // is large (>0.5 of input energy). The transient samples may be even
    // larger because of the leading edge.
    assert!(
        out_energy > 0.5 * dc_input_energy,
        "IIR should pass Nyquist input: in={dc_input_energy:.3}, out={out_energy:.3}"
    );
}
