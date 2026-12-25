use super::super::acquisition::RingAcquisition;
use super::super::HelmholtzForwardOperator;
use super::*;

/// Normalized complex correlation `Σ born·conj(cbs) / (‖born‖·‖cbs‖)` between
/// the single-scatter Born data and the data of `operator` for a homogeneous
/// water model on an 8³ grid with an 8-element ring at 250 kHz.
fn born_correlation(operator: Arc<dyn HelmholtzForwardOperator>) -> Complex64 {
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
    let cbs = Config {
        spacing_m: 0.005,
        forward_operator: operator,
        ..Config::default()
    };

    let born_data =
        simulate_frequency_observation(&model, &RingAcquisition::new(&array), 250_000.0, &born)
            .expect("born");
    let cbs_data =
        simulate_frequency_observation(&model, &RingAcquisition::new(&array), 250_000.0, &cbs)
            .expect("cbs");
    let norm = |data: &Array2<Complex64>| data.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    born_data
        .iter()
        .zip(cbs_data.iter())
        .map(|(&lhs, &rhs)| lhs * rhs.conj())
        .sum::<Complex64>()
        / (norm(&born_data) * norm(&cbs_data))
}

/// Every continuous forward operator must share the outgoing monopole sign
/// `p = +e^{ikr} / (4πr)` of the single-scatter Born operator. A periodic
/// spectral CBS solve differs from free space by its image sources, so the
/// oracle here is the normalized complex correlation with the Born data: it
/// is near `+1` when the conventions agree and near `-1` when the CBS source
/// enters with the opposite sign (the state after #2055 flipped the dense
/// Green operator into the spectral `(∇² + k₀² + iε)⁻¹` convention).
#[test]
fn spectral_cbs_prediction_shares_born_monopole_sign() {
    let correlation = born_correlation(Arc::new(SpectralConvergentBornOperator {
        iterations: 12,
        relative_tolerance: 1.0e-12,
        absorbing_boundary: AbsorbingBoundary::disabled(),
    }));

    // Measured: +0.64 with matching conventions, -0.64 with the flipped source.
    assert!(
        correlation.re > 0.5,
        "spectral CBS and Born must share the monopole sign, correlation={correlation}"
    );
}

/// The PSTD operator without a temporal transfer is the time-discrete
/// counterpart of the spectral operator: its Green symbol `1/(D + iε)` tends
/// to `1/(k₀² + iε − |k|²)` as `Δt → 0`, so it must take the same `q = −S`
/// source (Osnabrugge et al. 2016, Eq. 1) and share the Born monopole sign.
#[test]
fn pstd_cbs_without_temporal_transfer_shares_born_monopole_sign() {
    let correlation = born_correlation(Arc::new(PstdSpectralConvergentBornOperator {
        iterations: 12,
        relative_tolerance: 1.0e-12,
        time_step_s: 1.0e-8,
        temporal_transfer: None,
        absorbing_boundary: AbsorbingBoundary::disabled(),
    }));

    // Measured: +0.64 with q = −κS, −0.64 with the former q = +κS.
    assert!(
        correlation.re > 0.5,
        "PSTD CBS without temporal transfer and Born must share the monopole sign, \
         correlation={correlation}"
    );
}
