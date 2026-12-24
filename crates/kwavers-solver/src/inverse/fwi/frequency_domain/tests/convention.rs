use super::super::acquisition::RingAcquisition;
use super::*;

/// Every continuous forward operator must share the outgoing monopole sign
/// `p = +e^{ikr} / (4πr)` of the single-scatter Born operator. A periodic
/// spectral CBS solve differs from free space by its image sources, so the
/// oracle here is the normalized complex correlation with the Born data: it
/// is near `+1` when the conventions agree and near `-1` when the CBS source
/// enters with the opposite sign (the state after #2055 flipped the dense
/// Green operator into the spectral `(∇² + k₀² + iε)⁻¹` convention).
#[test]
fn spectral_cbs_prediction_shares_born_monopole_sign() {
    let array = MultiRowRingArray::new(
        8,
        1,
        Length::from_unit::<Meter>(0.01),
        Length::from_unit::<Meter>(0.0),
    )
    .expect("ring array");
    let model = Array3::from_elem([8, 8, 8], SOUND_SPEED_WATER_SIM);
    let born = Config {
        spacing_m: 0.005,
        forward_operator: Arc::new(SingleScatterBornOperator),
        ..Config::default()
    };
    let spectral = Config {
        spacing_m: 0.005,
        forward_operator: Arc::new(SpectralConvergentBornOperator {
            iterations: 12,
            relative_tolerance: 1.0e-12,
            absorbing_boundary: AbsorbingBoundary::disabled(),
        }),
        ..Config::default()
    };

    let born_data =
        simulate_frequency_observation(&model, &RingAcquisition::new(&array), 250_000.0, &born)
            .expect("born");
    let spectral_data =
        simulate_frequency_observation(&model, &RingAcquisition::new(&array), 250_000.0, &spectral)
            .expect("spectral cbs");
    let norm = |data: &Array2<Complex64>| data.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    let correlation = born_data
        .iter()
        .zip(spectral_data.iter())
        .map(|(&lhs, &rhs)| lhs * rhs.conj())
        .sum::<Complex64>()
        / (norm(&born_data) * norm(&spectral_data));

    // Measured: +0.64 with matching conventions, -0.64 with the flipped source.
    assert!(
        correlation.re > 0.5,
        "spectral CBS and Born must share the monopole sign, correlation={correlation}"
    );
}
