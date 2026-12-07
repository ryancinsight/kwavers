//! Default-run coverage of the Stage 2 image pipeline on synthesized point
//! sources; needs no external data.

use crate::{contrasts, linspace, N_ELEM, N_SAMPLES};
use eunomia::convert::IntegerTarget;
use eunomia::FloatElement;
use kwavers_analysis::signal_processing::triplet_pulse::{
    combine_methods, envelope_das, triplet_pulse_contrast, ImageRoi, TripletPulseGeometry,
};
use kwavers_core::error::KwaversError;
use leto::Array2;
use std::f64::consts::PI;

/// Unit roundoff of `f64`.
const U: f64 = f64::EPSILON / 2.0;

/// Ceiling `C` on one FFT's max-norm error, `max_k |X_k - X_k^exact| <=
/// C * log2(N) * u * ||x||_1`: the ratio ceiling asserted by apollo-fft's
/// `twiddle_accuracy_gate` (powers of two to 2^18 and the mixed-radix lengths
/// 36..=2048, 1800 itself not among them). Assumed here for the forward and,
/// scaled by `1/N`, the inverse transform of the 1800-sample record.
const TRANSFORM_CEILING: f64 = 8.0;

/// Upper bound on `log2(N_SAMPLES)`; the record has an even length below 2^11.
const LOG2_LEN_CEIL: f64 = 11.0;
const _: () = assert!(N_SAMPLES < 1 << 11 && N_SAMPLES % 2 == 0);

/// Absolute error bound between a computed unit-source pixel and its
/// closed-form value (first order in `u`; the `O(u^2)` remainder, about
/// 1e-28, is far below the margin `log2(1800) < 11` leaves).
///
/// One receiver row is a unit impulse, `||x||_1 = 1`. Its envelope is the
/// magnitude of the analytic signal: forward FFT, mask with 0 / 1 / 2 (exact),
/// inverse FFT.
/// * Forward: every bin has `|X_k| = 1` and error `<= C L u`, `L = 11`.
/// * Mask: the inverse transform's input `Y` has `||Y||_1 <= N` and a per-bin
///   error `<= 2 C L u` on fewer than `N / 2` bins, so it carries
///   `<= C L u` into each sample after the `1 / N` scaling.
/// * Inverse: its own rounding adds `<= C L u ||Y||_1 / N <= C L u`.
/// * Magnitude: `sqrt(re^2 + im^2)` rounds `<= 2u` beyond the triangle
///   inequality `| |a + e| - |a| | <= |e|`.
///
/// A receiver term is therefore within `2 C L u + 2u = 178u`. A pixel sums
/// `N_ELEM` terms recursively, adding `(N_ELEM - 1) u` of relative summation
/// error to a mean of terms `<= 1` (the division by `N_ELEM = 32` is exact).
/// The closed-form oracle evaluates `(2 / N) / tan(pi d / N)` per term, within
/// `3u` (the argument's `2u` error times the cotangent slope is `<= 1.3u` on
/// the largest term `0.64`, plus two roundings of a value below `0.64`), and
/// sums `N_ELEM` of them with the same summation error. Total
/// `(2 C L + 2 + 3 + 2 (N_ELEM - 1)) u = 243u`, about `2.7e-14`.
fn pixel_roundoff() -> f64 {
    let summation = f64::from_count(N_ELEM - 1);
    (2.0 * TRANSFORM_CEILING * LOG2_LEN_CEIL + 2.0 + 3.0 + 2.0 * summation) * U
}

/// Relative bound for `20 * log10(x / y)` against an independently written
/// evaluation of the same expression: one division, one `log10` (faithfully
/// rounded, under 1 ulp) and one scaling by 20 accumulate under 4 ulp of the
/// result; 8 ulp leaves a factor-2 margin.
const DB_ULPS: f64 = 8.0 * f64::EPSILON;

/// Lateral position of the transmit point source: the array centre,
/// restated from the element positions.
fn array_centre_x_m(geometry: &TripletPulseGeometry) -> f64 {
    let (first, last) = geometry
        .element_x_m
        .first()
        .zip(geometry.element_x_m.last())
        .expect("invariant: the geometry has elements");
    0.5 * (first + last)
}

/// Two-way delay, in samples, from the array-centre transmit through the
/// point `(x, y)` to a receiver at `x_el`.
fn two_way_delay_samples(geometry: &TripletPulseGeometry, (x, y): (f64, f64), x_el: f64) -> f64 {
    let dy = y - geometry.element_depth_m;
    let d_tx = (x - array_centre_x_m(geometry)).hypot(dy);
    let d_rx = (x - x_el).hypot(dy);
    (d_tx + d_rx) / geometry.sound_speed_m_s / geometry.dt_s
}

/// Sample nearest `delay_samples`, or `None` outside the record.
fn nearest_sample(delay_samples: f64) -> Option<usize> {
    usize::try_from_rounded(delay_samples.round())
        .ok()
        .filter(|&sample| sample < N_SAMPLES)
}

/// Sample at which a source at `source` arrives at every receiver.
fn arrival_samples(geometry: &TripletPulseGeometry, source: (f64, f64)) -> Vec<usize> {
    geometry
        .element_x_m
        .iter()
        .map(|&x_el| {
            nearest_sample(two_way_delay_samples(geometry, source, x_el))
                .expect("invariant: the point source arrives inside the record")
        })
        .collect()
}

/// RF of an ideal point scatterer at `source`: `amplitude` on every receiver
/// at the sample nearest its exact two-way delay.
fn point_source_rf(
    geometry: &TripletPulseGeometry,
    source: (f64, f64),
    amplitude: f64,
) -> Array2<f64> {
    let mut rf = Array2::zeros([N_ELEM, N_SAMPLES]);
    for (e, sample) in arrival_samples(geometry, source).into_iter().enumerate() {
        rf[[e, sample]] = amplitude;
    }
    rf
}

/// Envelope of a unit impulse `offset` samples away from the impulse, for an
/// even record length `N`.
///
/// The analytic signal of `delta[n]` has real part `delta[n]` and imaginary
/// part `(2 / N) cot(pi n / N)` at odd `n`, zero at even `n` (sum of
/// `sin(2 pi m n / N)` over `m = 1..N/2`, Marple 1999), so the magnitude is 1
/// at the impulse, 0 at even offsets and `|(2 / N) cot(pi n / N)|` at odd
/// ones.
fn impulse_envelope(offset: usize) -> f64 {
    let len = f64::from_count(N_SAMPLES);
    match offset {
        0 => 1.0,
        even if even.is_multiple_of(2) => 0.0,
        odd => (2.0 / len / (PI * f64::from_count(odd) / len).tan()).abs(),
    }
}

/// Envelope-DAS image of a unit point source, from the definitions: each
/// pixel averages, over receivers, the impulse envelope at the pixel's
/// nearest sample relative to the source's arrival sample (0 outside the
/// record).
fn expected_unit_image(
    geometry: &TripletPulseGeometry,
    source: (f64, f64),
    xs: &[f64],
    ys: &[f64],
) -> Array2<f64> {
    let arrivals = arrival_samples(geometry, source);
    let mut image = Array2::zeros([ys.len(), xs.len()]);
    for (iy, &y) in ys.iter().enumerate() {
        for (ix, &x) in xs.iter().enumerate() {
            let mut sum = 0.0;
            for (&x_el, &arrival) in geometry.element_x_m.iter().zip(&arrivals) {
                if let Some(sample) = nearest_sample(two_way_delay_samples(geometry, (x, y), x_el))
                {
                    sum += impulse_envelope(arrival.abs_diff(sample));
                }
            }
            image[[iy, ix]] = sum / f64::from_count(N_ELEM);
        }
    }
    image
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
/// A unit point source on a grid pixel gives a closed-form image
/// ([`expected_unit_image`]): 1 at the source pixel, where every receiver
/// contributes envelope 1 at its exact sample, and the impulse tails of the
/// analytic signal elsewhere. The envelope is positively homogeneous. Phases
/// 0 / 120 / 240 / 180 carry amplitudes 4 / 2 / 0 / 12 of one bubble source,
/// so the combined amplitudes are 1P = 4, PI = (4 + 12) / 2 = 8 and
/// 3P = (4 + 2 + 0) / 3 = 2. Each is exact and a power of two, hence the
/// image of a method equals the unit image scaled by `a` bit for bit. The
/// tissue baseline is the unit image of a source inside the tissue band. With
/// `B` and `M` the bubble-disk mean and max and `T` the tissue-band mean of
/// the unit images (recomputed here from the ROI definitions):
/// `mean_db = 20 log10(a B / T)` and `max_db = 20 log10(a M / T)`.
#[test]
fn contrast_pipeline_on_point_sources() {
    let geometry = TripletPulseGeometry::stage1().expect("geometry");
    let xs = linspace(5.0e-3, 33.0e-3, 57);
    let ys = linspace(12.0e-3, 36.0e-3, 49);
    // Grid pixels (lateral index, depth index) of the two sources.
    let (bubble_xy, tissue_xy) = ((xs[28], ys[16]), (xs[50], ys[16]));

    let phase = |amplitude: f64| point_source_rf(&geometry, bubble_xy, amplitude);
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
            point_source_rf(&geometry, xy, 1.0).view(),
            &geometry,
            &xs,
            &ys,
        )
        .expect("DAS unit source")
    };
    let (unit_bubble, baseline) = (unit(bubble_xy), unit(tissue_xy));
    for (name, image, source) in [
        ("bubble", &unit_bubble, bubble_xy),
        ("tissue", &baseline, tissue_xy),
    ] {
        let expected = expected_unit_image(&geometry, source, &xs, &ys);
        for iy in 0..ys.len() {
            for ix in 0..xs.len() {
                let (got, want) = (image[[iy, ix]], expected[[iy, ix]]);
                assert!(
                    (got - want).abs() <= pixel_roundoff(),
                    "{name} unit image at row {iy}, column {ix}: {got} vs closed form {want}"
                );
            }
        }
    }

    // ROI definitions of the prototype, restated: disk r = 2 mm about
    // (19.2, 20) mm; band 28..=33 mm lateral, |y - 20 mm| <= 2 mm.
    let in_disk =
        |x: f64, y: f64| (x - 19.2e-3).powi(2) + (y - 20.0e-3).powi(2) <= (2.0e-3_f64).powi(2);
    let in_band =
        |x: f64, y: f64| (28.0e-3..=33.0e-3).contains(&x) && (y - 20.0e-3).abs() <= 2.0e-3;
    let (disk_mean, disk_max) = mean_max_where(&unit_bubble, &xs, &ys, in_disk);
    let (band_mean, _) = mean_max_where(&baseline, &xs, &ys, in_band);
    assert!(
        (disk_max - 1.0).abs() <= pixel_roundoff(),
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
