//! Default-run coverage of the Stage 2 image pipeline on synthesized point
//! sources; needs no external data.

use crate::{contrasts, linspace, N_ELEM, N_SAMPLES};
use kwavers_analysis::signal_processing::triplet_pulse::{
    combine_methods, envelope_das, triplet_pulse_contrast, ImageRoi, TripletPulseGeometry,
};
use kwavers_core::error::KwaversError;
use leto::Array2;

/// Absolute error bound on the peak of a unit point-source image.
///
/// The envelope is a forward FFT, a spectral mask and an inverse FFT of a
/// length-`N_SAMPLES` row, followed by a magnitude. A radix FFT's relative
/// 2-norm error grows as `c * eps * log2(N)` (Higham, *Accuracy and
/// Stability of Numerical Algorithms*, 2nd ed., section 24.1); with
/// `log2(1800) < 11`, two transforms and the magnitude, `c = 8` bounds the
/// per-sample error, and the 32-element mean cannot exceed its largest
/// term. Only the unit image uses this bound: amplitudes in the test are
/// powers of two, so scaling is exact in binary floating point and every
/// scaled image equals the unit image times its amplitude bit for bit.
const UNIT_PEAK_ROUNDOFF: f64 = 8.0 * 11.0 * f64::EPSILON;

/// Relative bound for `20 * log10(x / y)` against an independently written
/// evaluation of the same expression: one division, one `log10` (faithfully
/// rounded, under 1 ulp) and one scaling by 20 accumulate under 4 ulp of the
/// result; 8 ulp leaves a factor-2 margin.
const DB_ULPS: f64 = 8.0 * f64::EPSILON;

/// Sample position `n` as a float; the record length fits `u16`.
fn sample_value(n: usize) -> f64 {
    f64::from(u16::try_from(n).expect("invariant: the record length fits u16"))
}

/// RF of an ideal point scatterer at `(sx, sy)`: `amplitude` on every
/// receiver at the sample nearest its exact two-way delay (transmit path
/// from the array centre, receive path to the element).
fn point_source_rf(
    geometry: &TripletPulseGeometry,
    sx: f64,
    sy: f64,
    amplitude: f64,
) -> Array2<f64> {
    let mut rf = Array2::zeros([N_ELEM, N_SAMPLES]);
    for (e, &x_el) in geometry.element_x_m.iter().enumerate() {
        let dx = sx - x_el;
        let dy = sy - geometry.element_depth_m;
        let d_rx = dx.hypot(dy) / geometry.sound_speed_m_s;
        let delay_samples = (geometry.transmit_delay_s(sx, sy) + d_rx) / geometry.dt_s;
        let sample = (0..N_SAMPLES)
            .min_by(|&a, &b| {
                (sample_value(a) - delay_samples)
                    .abs()
                    .total_cmp(&(sample_value(b) - delay_samples).abs())
            })
            .expect("invariant: the record has samples");
        assert!(
            (sample_value(sample) - delay_samples).abs() <= 0.5,
            "point source delay outside the record"
        );
        rf[[e, sample]] = amplitude;
    }
    rf
}

/// Mean and max of `image` over the pixels selected by `inside`, summed
/// row-major.
fn mean_max_where(
    image: &Array2<f64>,
    xs: &[f64],
    ys: &[f64],
    inside: impl Fn(f64, f64) -> bool,
) -> (f64, f64) {
    let (mut sum, mut max, mut count) = (0.0, f64::NEG_INFINITY, 0_u32);
    for (iy, &y) in ys.iter().enumerate() {
        for (ix, &x) in xs.iter().enumerate() {
            if inside(x, y) {
                let v = image[[iy, ix]];
                sum += v;
                max = max.max(v);
                count += 1;
            }
        }
    }
    (sum / f64::from(count), max)
}

/// Combine -> envelope DAS -> contrast on point sources, against values that
/// follow from the definitions.
///
/// A unit point source on a grid pixel peaks at 1 there (every receiver
/// contributes envelope 1 at its exact sample), and the envelope is
/// positively homogeneous. Phases 0 / 120 / 240 / 180 carry amplitudes
/// 4 / 2 / 0 / 12 of one bubble source, so 1P = 4, PI = (4 + 12) / 2 = 8 and
/// 3P = (4 + 2 + 0) / 3 = 2: powers of two, hence images equal the unit
/// image scaled by `a` exactly. The tissue baseline is the unit image of a
/// source inside the tissue band. With `B` and `M` the bubble-disk mean and
/// max and `T` the tissue-band mean of the unit images (recomputed here from
/// the ROI definitions): `mean_db = 20 log10(a B / T)` and
/// `max_db = 20 log10(a M / T)`.
#[test]
fn contrast_pipeline_on_point_sources() {
    let geometry = TripletPulseGeometry::stage1().expect("geometry");
    let xs = linspace(5.0e-3, 33.0e-3, 57);
    let ys = linspace(12.0e-3, 36.0e-3, 49);
    // Grid pixels (lateral index, depth index) of the two sources.
    let (bubble_xy, tissue_xy) = ((xs[28], ys[16]), (xs[50], ys[16]));

    let phase = |amplitude: f64| point_source_rf(&geometry, bubble_xy.0, bubble_xy.1, amplitude);
    let methods = combine_methods(
        phase(4.0).view(),
        phase(2.0).view(),
        phase(0.0).view(),
        phase(12.0).view(),
    )
    .expect("combine");
    let images = [
        envelope_das(methods.one_pulse.view(), &geometry, &xs, &ys).expect("DAS 1P"),
        envelope_das(methods.pulse_inversion.view(), &geometry, &xs, &ys).expect("DAS PI"),
        envelope_das(methods.triplet_pulse.view(), &geometry, &xs, &ys).expect("DAS 3P"),
    ];
    let unit = |xy: (f64, f64)| {
        envelope_das(
            point_source_rf(&geometry, xy.0, xy.1, 1.0).view(),
            &geometry,
            &xs,
            &ys,
        )
        .expect("DAS unit source")
    };
    let (unit_bubble, baseline) = (unit(bubble_xy), unit(tissue_xy));

    // ROI definitions of the prototype, restated: disk r = 2 mm about
    // (19.2, 20) mm; band 28..=33 mm lateral, |y - 20 mm| <= 2 mm.
    let in_disk =
        |x: f64, y: f64| (x - 19.2e-3).powi(2) + (y - 20.0e-3).powi(2) <= (2.0e-3_f64).powi(2);
    let in_band =
        |x: f64, y: f64| (28.0e-3..=33.0e-3).contains(&x) && (y - 20.0e-3).abs() <= 2.0e-3;
    let (disk_mean, disk_max) = mean_max_where(&unit_bubble, &xs, &ys, in_disk);
    let (band_mean, _) = mean_max_where(&baseline, &xs, &ys, in_band);
    assert!(
        (disk_max - 1.0).abs() <= UNIT_PEAK_ROUNDOFF,
        "unit source peak {disk_max}"
    );
    assert!(band_mean > 0.0 && disk_mean > 0.0);

    let expected_peak = [4.0, 8.0, 2.0];
    let got = contrasts(
        &images,
        &[baseline.clone(), baseline.clone(), baseline.clone()],
        &xs,
        &ys,
    );
    for (i, name) in ["1P", "PI", "3P"].iter().enumerate() {
        let a = expected_peak[i];
        assert_eq!(got[i].bubble_max, a * disk_max, "{name} bubble max");
        assert_eq!(got[i].bubble_mean, a * disk_mean, "{name} bubble mean");
        assert_eq!(got[i].tissue_mean, band_mean, "{name} tissue mean");
        for (label, got_db, expected_db) in [
            (
                "max",
                got[i].max_db,
                20.0 * (a * disk_max / band_mean).log10(),
            ),
            (
                "mean",
                got[i].mean_db,
                20.0 * (a * disk_mean / band_mean).log10(),
            ),
        ] {
            assert!(
                (got_db - expected_db).abs() <= DB_ULPS * expected_db.abs().max(1.0),
                "{name} {label} {got_db} dB vs {expected_db} dB"
            );
        }
    }
    // PI = 8 against 3P = 2 differ by exactly a factor 4 = 12.04 dB.
    let spread = got[1].max_db - got[2].max_db;
    assert!(
        (spread - 20.0 * 4.0_f64.log10()).abs() <= 2.0 * DB_ULPS * got[1].max_db.abs().max(1.0),
        "PI-3P spread {spread} dB"
    );

    // A baseline of the wrong grid shape and an ROI with no pixel are typed
    // input errors, not silent NaN images.
    let short = Array2::zeros([ys.len() - 1, xs.len()]);
    let (disk, band) = (ImageRoi::bubble_disk(), ImageRoi::tissue_band());
    let shape_err = triplet_pulse_contrast(images[0].view(), short.view(), &xs, &ys, &disk, &band)
        .expect_err("baseline shape must be checked");
    assert!(
        matches!(shape_err, KwaversError::InvalidInput(_)),
        "{shape_err:?}"
    );
    let off_grid = ImageRoi::Disk {
        center_x_m: 1.0,
        center_y_m: 1.0,
        radius_m: 1.0e-3,
    };
    let roi_err = triplet_pulse_contrast(
        images[0].view(),
        baseline.view(),
        &xs,
        &ys,
        &off_grid,
        &band,
    )
    .expect_err("empty ROI must be rejected");
    assert!(
        matches!(roi_err, KwaversError::InvalidInput(_)),
        "{roi_err:?}"
    );
}
