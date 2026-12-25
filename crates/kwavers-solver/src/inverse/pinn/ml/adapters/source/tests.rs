//! Tests for [`PinnAcousticSource`] adapter.

use super::*;
use kwavers_core::constants::numerical::MHZ_TO_HZ;
use kwavers_signal::waveform::SineWave;
use kwavers_source::{CompositeSource, PointSource};

#[test]
fn test_point_source_adapter() {
    let signal = Arc::new(SineWave::new(MHZ_TO_HZ, 1.0, 0.0));
    let position = (0.01, 0.02, 0.03);
    let domain_source = PointSource::new(position, signal);

    let pinn_source = PinnAcousticSource::from_domain_source(&domain_source, 0.0)
        .expect("Should adapt successfully");

    assert_eq!(pinn_source.position, position);
    assert_eq!(pinn_source.source_class, PinnSourceClass::Monopole);
    assert!((pinn_source.frequency - MHZ_TO_HZ).abs() < 1e-6);
    assert!((pinn_source.amplitude - 1.0).abs() < 1e-6);
}

#[test]
fn composite_multi_position_classifies_as_distributed_via_visitor() {
    // Regression: a multi-position composite must classify as `Distributed`
    // through the `Source::for_each_position` count path, not fall back to the
    // allocating `positions()` collection or mis-classify as a monopole.
    let signal = Arc::new(SineWave::new(MHZ_TO_HZ, 1.0, 0.0));
    let composite = CompositeSource::new(vec![
        Box::new(PointSource::new((0.01, 0.02, 0.03), signal.clone())),
        Box::new(PointSource::new((0.02, 0.02, 0.03), signal)),
    ]);

    let pinn_source = PinnAcousticSource::from_domain_source(&composite, 0.0)
        .expect("Composite source should adapt");

    assert_eq!(pinn_source.source_class, PinnSourceClass::Distributed);
    assert_eq!(pinn_source.position, (0.01, 0.02, 0.03));
    assert!(
        pinn_source.focal_properties.is_none(),
        "composite of point sources has no focal properties"
    );
}

#[test]
fn test_source_term_coefficient() {
    let pinn_source = PinnAcousticSource {
        position: (0.0, 0.0, 0.0),
        source_class: PinnSourceClass::Monopole,
        frequency: MHZ_TO_HZ, // 1 MHz
        amplitude: 100.0,
        phase: 0.0,
        focal_properties: None,
    };

    let coeff_t0 = pinn_source.source_term_coefficient(0.0);
    assert!((coeff_t0 - 100.0).abs() < 1e-6);

    let t_quarter = 0.25 / MHZ_TO_HZ; // quarter period at 1 MHz
    let coeff_quarter = pinn_source.source_term_coefficient(t_quarter);
    assert!(coeff_quarter.abs() < 1e-6);
}

#[test]
fn test_is_near_position() {
    let pinn_source = PinnAcousticSource {
        position: (0.0, 0.0, 0.0),
        source_class: PinnSourceClass::Monopole,
        frequency: MHZ_TO_HZ, // 1 MHz
        amplitude: 1.0,
        phase: 0.0,
        focal_properties: None,
    };

    assert!(pinn_source.is_near_position(0.0, 0.0, 0.0, 1e-3));
    assert!(pinn_source.is_near_position(0.0005, 0.0, 0.0, 1e-3));
    assert!(!pinn_source.is_near_position(0.002, 0.0, 0.0, 1e-3));
}

#[test]
fn test_adapt_multiple_sources() {
    let signal1 = Arc::new(SineWave::new(MHZ_TO_HZ, 1.0, 0.0));
    let signal2 = Arc::new(SineWave::new(2.0 * MHZ_TO_HZ, 2.0, 0.0));

    let source1: Arc<dyn Source> = Arc::new(PointSource::new((0.0, 0.0, 0.0), signal1));
    let source2: Arc<dyn Source> = Arc::new(PointSource::new((0.01, 0.0, 0.0), signal2));

    let sources = vec![source1, source2];
    let pinn_sources = adapt_sources(&sources, 0.0).expect("Should adapt all sources");

    assert_eq!((pinn_sources.len()), 2);
    assert!((pinn_sources[0].frequency - MHZ_TO_HZ).abs() < 1e-6);
    assert!((pinn_sources[1].frequency - 2.0 * MHZ_TO_HZ).abs() < 1e-6);
}

#[test]
fn test_focal_properties_extraction() {
    use kwavers_source::wavefront::gaussian::{GaussianConfig, GaussianSource};

    let signal = Arc::new(SineWave::new(MHZ_TO_HZ, 1.0, 0.0));
    let config = GaussianConfig {
        focal_point: (0.0, 0.0, 0.05),
        waist_radius: 1e-3,
        wavelength: 1.5e-3,
        direction: (0.0, 0.0, 1.0),
        ..Default::default()
    };
    let gaussian_source = GaussianSource::new(config, signal);

    let pinn_source = PinnAcousticSource::from_domain_source(&gaussian_source, 0.0)
        .expect("Should adapt Gaussian source");

    let focal_props = pinn_source
        .focal_properties
        .expect("Gaussian source should have focal properties");

    assert!(
        (focal_props.focal_length - 0.05).abs() < 1e-3,
        "Focal length should be ~5cm, got {}",
        focal_props.focal_length
    );
    assert!(
        (focal_props.spot_size - 1e-3).abs() < 1e-6,
        "Spot size should be 1mm, got {}",
        focal_props.spot_size
    );
    // Both are derived quantities, not flags. For a Gaussian beam the adapter
    // must carry through F# = z_R / w0 = pi * w0 / lambda, which for
    // w0 = 1 mm and lambda = 1.5 mm is pi/1.5; a `None`-to-`Some` adapter
    // filling in a default would satisfy the old existence check.
    let f_number = focal_props.f_number.expect("F-number should be available");
    let expected_f_number = std::f64::consts::PI * 1e-3 / 1.5e-3;
    assert!(
        (f_number - expected_f_number).abs() < 1e-9,
        "f/# must be pi*w0/lambda = {expected_f_number}, got {f_number}"
    );
    let focal_gain = focal_props
        .focal_gain
        .expect("Focal gain should be available");
    assert!(
        focal_gain.is_finite() && focal_gain > 0.0,
        "focal gain must be a positive finite concentration factor, got {focal_gain}"
    );
}

#[test]
fn test_unfocused_source_no_focal_properties() {
    let signal = Arc::new(SineWave::new(MHZ_TO_HZ, 1.0, 0.0));
    let point_source = PointSource::new((0.0, 0.0, 0.0), signal);

    let pinn_source = PinnAcousticSource::from_domain_source(&point_source, 0.0)
        .expect("Should adapt point source");

    assert!(
        pinn_source.focal_properties.is_none(),
        "Point source should not have focal properties"
    );
}

#[test]
fn test_tone_burst_peak_amplitude_windowed_and_delayed() {
    use kwavers_signal::pulse::ToneBurst;

    // Hann-windowed 5-cycle 1 MHz tone burst starting at t = 0:
    // Old t_peak = 1/(4f) sampled at sin^2(pi/(4N)) ~= 0.024 instead of ~1.0.
    let burst = Arc::new(ToneBurst::new(MHZ_TO_HZ, 5.0, 0.0, 1.0));
    let source = PointSource::new((0.0, 0.0, 0.0), burst);
    let pinn = PinnAcousticSource::from_domain_source(&source, 0.0).expect("adapt tone burst");
    assert!(
        pinn.amplitude > 0.9,
        "expected peak amplitude near 1.0 for Hann tone burst, got {}",
        pinn.amplitude
    );

    // Delayed burst starting at t = 10 us, sampled at t = 10 us:
    // Sampling only [0, duration] would miss the burst entirely and return 0.0.
    let start_time = 10.0e-6;
    let delayed = Arc::new(ToneBurst::new(MHZ_TO_HZ, 5.0, start_time, 2.5));
    let delayed_source = PointSource::new((0.0, 0.0, 0.0), delayed);
    let pinn_delayed = PinnAcousticSource::from_domain_source(&delayed_source, start_time)
        .expect("adapt delayed tone burst");
    assert!(
        pinn_delayed.amplitude > 2.25,
        "expected peak amplitude near 2.5 for delayed tone burst, got {}",
        pinn_delayed.amplitude
    );
}

#[test]
fn test_delayed_pulse_tail_gaussian_and_chirp_peak_amplitude() {
    use kwavers_signal::frequency_sweep::LinearChirp;
    use kwavers_signal::pulse::{GaussianPulse, ToneBurst};

    // Delayed 5-cycle 1 MHz tone burst on [10 us, 15 us], sampled inside its falling tail
    // (14.5 us): forward-only sampling [14.5 us, 19.5 us] misses the peak (~0.24 instead of ~2.5).
    let start_time = 10.0e-6;
    let duration = 5.0 / MHZ_TO_HZ;
    let tail_time = start_time + 0.9 * duration;
    let delayed = Arc::new(ToneBurst::new(MHZ_TO_HZ, 5.0, start_time, 2.5));
    let delayed_source = PointSource::new((0.0, 0.0, 0.0), delayed);
    let pinn_tail = PinnAcousticSource::from_domain_source(&delayed_source, tail_time)
        .expect("adapt delayed tone burst at tail");
    assert!(
        pinn_tail.amplitude > 2.25,
        "expected peak amplitude near 2.5 when sampling in tail, got {}",
        pinn_tail.amplitude
    );

    // Gaussian pulse centered at 20 us, sampled past center at center + 2*tau:
    // forward-only sampling misses the peak at 20 us.
    let center_time = 20.0e-6;
    let pulse_width = 5.0e-6;
    let q_factor = 2.0;
    let tau = pulse_width / q_factor;
    let gauss = Arc::new(
        GaussianPulse::new(MHZ_TO_HZ, center_time, pulse_width, 3.0).with_q_factor(q_factor),
    );
    let gauss_source = PointSource::new((0.0, 0.0, 0.0), gauss);
    let pinn_gauss =
        PinnAcousticSource::from_domain_source(&gauss_source, center_time + 2.0 * tau)
            .expect("adapt gaussian pulse past peak");
    assert!(
        pinn_gauss.amplitude > 2.7,
        "expected peak amplitude near 3.0 for Gaussian pulse sampled past peak, got {}",
        pinn_gauss.amplitude
    );

    // Multi-cycle LinearChirp (1 -> 5 MHz over 100 us, ~300 cycles):
    // fixed 256 samples would alias below Nyquist; adaptive sampling recovers ~2.0.
    let chirp = Arc::new(LinearChirp::new(MHZ_TO_HZ, 5.0 * MHZ_TO_HZ, 100.0e-6, 2.0));
    let chirp_source = PointSource::new((0.0, 0.0, 0.0), chirp);
    let pinn_chirp =
        PinnAcousticSource::from_domain_source(&chirp_source, 50.0e-6).expect("adapt chirp");
    assert!(
        pinn_chirp.amplitude > 1.8,
        "expected peak amplitude near 2.0 for linear chirp, got {}",
        pinn_chirp.amplitude
    );
}
