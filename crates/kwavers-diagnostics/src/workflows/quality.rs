//! Descriptive statistics on synthetic volumes in their native units.
//! No reference noise region or contrast ROI is defined by this generator.
#[derive(Debug, Clone, PartialEq)]
pub struct QualityMetrics {
    pub ultrasound_span: Option<f64>,
    pub pa_normalized_peak_span: Option<f64>,
    pub youngs_modulus_span_pa: Option<f64>,
    pub ultrasound_snr_db: Option<f64>,
    pub ultrasound_cnr: Option<f64>,
    pub photoacoustic_snr_db: Option<f64>,
    pub elastography_snr_db: Option<f64>,
}

fn span<'a>(samples: impl Iterator<Item = &'a f64>) -> Option<f64> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &x in samples {
        if !x.is_finite() {
            return None;
        }
        lo = lo.min(x);
        hi = hi.max(x);
    }
    let width = hi - lo;
    width.is_finite().then_some(width)
}

impl QualityMetrics {
    pub(super) fn measure<'a>(
        us: impl Iterator<Item = &'a f64>,
        pa: impl Iterator<Item = &'a f64>,
        young: impl Iterator<Item = &'a f64>,
    ) -> Self {
        Self {
            ultrasound_span: span(us),
            pa_normalized_peak_span: span(pa),
            youngs_modulus_span_pa: span(young),
            ultrasound_snr_db: None,
            ultrasound_cnr: None,
            photoacoustic_snr_db: None,
            elastography_snr_db: None,
        }
    }
}

#[test]
fn synthetic_ranges_have_independent_units_and_missingness() {
    let q = QualityMetrics::measure(
        [-4., 1., 3.].iter(),
        [0.25, 1.].iter(),
        [10000., 50000.].iter(),
    );
    assert_eq!(q.ultrasound_span, Some(7.));
    assert_eq!(q.pa_normalized_peak_span, Some(0.75));
    assert_eq!(q.youngs_modulus_span_pa, Some(40000.));
    assert_eq!(
        [
            q.ultrasound_snr_db,
            q.ultrasound_cnr,
            q.photoacoustic_snr_db,
            q.elastography_snr_db
        ],
        [None; 4]
    );
    assert_eq!(span([1., 1.].iter()), Some(0.));
    assert_eq!(span([].iter()), None);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(span([1., bad].iter()), None);
    }
    assert_eq!(span([-f64::MAX, f64::MAX].iter()), None);
}
