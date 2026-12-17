//! `MatchingLayer::transmission_coefficient` accounts for the layer (#1792
//! item 6): three-medium normal-incidence transmission at `kd = π/2`,
//! `T = 4Z₁Z₃ / (Z₂ + Z₁Z₃/Z₂)²` (Kinsler et al. 2000, §6.3).

use super::MatchingLayer;

const PZT_5H: f64 = 34.5; // MRayl
const TISSUE: f64 = 1.5; // MRayl

fn layer(acoustic_impedance: f64) -> MatchingLayer {
    MatchingLayer {
        acoustic_impedance,
        thickness: 0.6e-3,
        num_layers: 1,
    }
}

/// The geometric-mean λ/4 layer cancels the reflection at the design
/// frequency; the bare PZT-5H/tissue interface transmits only ≈ 0.16, which
/// the previous implementation returned for every layer.
#[test]
fn optimal_quarter_wave_layer_transmits_all_power() {
    let matched = MatchingLayer::quarter_wave(3.0e6, PZT_5H, TISSUE);
    let t = matched.transmission_coefficient(PZT_5H, TISSUE);
    assert!((t - 1.0).abs() < 1e-12, "T = {t}");
}

#[test]
fn transmission_depends_on_layer_impedance() {
    for z2 in [2.0, 5.0, 7.19, 12.0, 30.0] {
        let expected = 4.0 * PZT_5H * TISSUE / (z2 + PZT_5H * TISSUE / z2).powi(2);
        let t = layer(z2).transmission_coefficient(PZT_5H, TISSUE);
        assert!((t - expected).abs() < 1e-12, "Z₂ = {z2}: {t} vs {expected}");
    }
}

/// A layer with the piezo's own impedance is no transformer: the bare
/// interface `4Z₁Z₃/(Z₁+Z₃)²` is recovered.
#[test]
fn layer_matching_the_piezo_reduces_to_the_bare_interface() {
    let bare = 4.0 * PZT_5H * TISSUE / (PZT_5H + TISSUE).powi(2);
    let t = layer(PZT_5H).transmission_coefficient(PZT_5H, TISSUE);
    assert!((t - bare).abs() < 1e-12, "{t} vs {bare}");
    assert_eq!(layer(5.0).transmission_coefficient(PZT_5H, 0.0), 0.0);
}
