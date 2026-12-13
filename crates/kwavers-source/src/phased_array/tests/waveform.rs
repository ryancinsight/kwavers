//! Drive-waveform ramp shape.

use super::*;

#[test]
fn waveform_ramp_matches_the_campaign_shape() {
    let wave = DriveWaveform::new(1.0e6, 0.02).with_ramp_periods(6.0);
    assert_close(wave.ramp(0.0), 0.0, 1e-15, "ramp start");
    assert_close(wave.ramp(3.0e-6), 0.5, 1e-12, "ramp midpoint (3 of 6 us)");
    assert_close(wave.ramp(6.0e-6), 1.0, 1e-15, "ramp end");
    assert_close(wave.ramp(20.0e-6), 1.0, 1e-15, "ramp after end");
    // No-ramp waveform samples the bare sinusoid.
    let bare = DriveWaveform::new(1.0e6, 2.0);
    assert_close(
        bare.sample(0.25e-6, 0.0),
        2.0,
        1e-12,
        "quarter-period sample",
    );
    assert_close(
        bare.sample(0.0, PI / 2.0),
        2.0,
        1e-12,
        "phase offset sample",
    );
}
