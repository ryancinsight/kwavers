//! Focal measurements on a Cartesian grid, shared with transcranial validation.
//! The conventional −6 dB contour here means half amplitude (−6.0206 dB).
use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use leto::Array3;
use std::collections::VecDeque;

/// Selects both the amplitude convention and the quantity whose FWHM is reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldKind {
    /// Absolute pressure amplitude in Pa (signed samples taken in magnitude).
    Pressure,
    /// Nonnegative intensity or squared pressure at constant impedance.
    Intensity,
}

/// Measurements at the first global maximum in lexicographic (x,y,z) order.
#[derive(Debug, Clone, Copy)]
pub struct FocalMetrics {
    /// Peak magnitude in input units.
    pub peak: f64,
    /// Grid coordinates of the selected maximum.
    pub peak_index: [usize; 3],
    /// Physical position in metres, with sample zero at the origin.
    pub peak_m: [f64; 3],
    /// Peak position minus requested target, in metres.
    pub shift_m: [f64; 3],
    /// First half-height contacts from the peak. None if truncated.
    pub fwhm_m: [Option<f64>; 3],
    /// Face-connected voxel count times voxel volume. No extrapolation.
    pub volume_m3: f64,
    /// Whether the component reaches any sampled face.
    pub touches_boundary: bool,
    /// Maximum outside that component, in dB relative to peak. Includes skirts,
    /// not just local maxima. Negative infinity if no positive exterior sample.
    pub sidelobe_db: f64,
}

impl FocalMetrics {
    /// Geometric mean for a fully bracketed spot.
    pub fn geometric_width_m(&self) -> Option<f64> {
        let [x, y, z] = self.fwhm_m;
        Some((x? * y? * z?).cbrt())
    }
}

fn invalid(message: &str) -> KwaversError {
    KwaversError::Validation(ValidationError::ConstraintViolation {
        message: message.into(),
    })
}

/// Measure a field without materializing a squared or normalized copy.
/// Uses one bit per voxel plus a queue of linear indices on the active front.
/// Equal disconnected maxima yield 0 dB. FWHM uses half pressure for pressure
/// and half intensity for intensity, while the volume contour is equivalent.
///
/// # Errors
/// Rejects empty, all-zero, nonfinite or physically invalid inputs.
pub fn measure(
    field: &Array3<f64>,
    kind: FieldKind,
    spacing_m: [f64; 3],
    target_m: [f64; 3],
) -> KwaversResult<FocalMetrics> {
    let shape: [usize; 3] = field.shape();
    let voxel = spacing_m.iter().product::<f64>();
    if shape.contains(&0)
        || spacing_m.iter().any(|&d| d <= 0.0 || !d.is_finite())
        || !target_m.into_iter().all(f64::is_finite)
        || !voxel.is_finite()
        || voxel == 0.0
    {
        return Err(invalid("invalid focal geometry"));
    }
    let [_, ny, nz] = shape;
    let strides = [ny * nz, nz, 1];
    let coords = |i: usize| [i / strides[0], i / nz % ny, i % nz];
    let contiguous = field.as_slice();
    let raw = |i: usize| match contiguous {
        Some(data) => data[i],
        None => field[coords(i)],
    };
    let n = shape.iter().product::<usize>();
    let mut lowest = f64::INFINITY;
    let mut peak = 0.0;
    let mut seed = 0;
    for i in 0..n {
        let v = raw(i);
        if !v.is_finite() || (kind == FieldKind::Intensity && v < 0.0) {
            return Err(invalid("invalid focal sample"));
        }
        lowest = lowest.min(v.abs());
        if v.abs() > peak {
            peak = v.abs();
            seed = i;
        }
    }
    if peak == 0.0 {
        return Err(invalid("zero field has no focus"));
    }
    let peak_index = coords(seed);
    let peak_m = std::array::from_fn(|a| peak_index[a] as f64 * spacing_m[a]);
    let shift_m = std::array::from_fn(|a| peak_m[a] - target_m[a]);
    let value = |i| raw(i).abs() / peak;
    let fwhm_m = std::array::from_fn(|a| {
        let left = crossing(peak_index[a], |k| value(seed - k * strides[a]))?;
        let right = crossing(shape[a] - 1 - peak_index[a], |k| {
            value(seed + k * strides[a])
        })?;
        Some((left + right) * spacing_m[a])
    });
    let (threshold, factor) = match kind {
        FieldKind::Pressure => (0.5, 20.0),
        FieldKind::Intensity => (0.25, 10.0),
    };
    let (count, touches_boundary, side) = if lowest / peak >= threshold {
        // Every sample is connected, including on singleton axes.
        (n, true, 0.0)
    } else {
        component(shape, seed, peak, threshold, contiguous, raw)
    };
    let volume_m3 = count as f64 * voxel;
    if !volume_m3.is_finite() || !shift_m.into_iter().all(f64::is_finite) {
        return Err(invalid("focal geometry overflow"));
    }
    Ok(FocalMetrics {
        peak,
        peak_index,
        peak_m,
        shift_m,
        fwhm_m,
        volume_m3,
        touches_boundary,
        sidelobe_db: factor * (side.log10() - peak.log10()),
    })
}

fn component(
    shape: [usize; 3],
    seed: usize,
    peak: f64,
    threshold: f64,
    contiguous: Option<&[f64]>,
    raw: impl Fn(usize) -> f64,
) -> (usize, bool, f64) {
    let [_, ny, nz] = shape;
    let strides = [ny * nz, nz, 1];
    let n = shape.iter().product::<usize>();
    let mut bits = vec![0_u64; n.div_ceil(64)];
    let mask = |i: usize| 1_u64 << (i % 64);
    bits[seed / 64] |= mask(seed);
    let mut queue = VecDeque::from([seed]);
    let mut count = 0_usize;
    let mut touches_boundary = false;
    while let Some(i) = queue.pop_front() {
        count += 1;
        let mut visit = |j: usize| {
            let word = &mut bits[j / 64];
            if *word & mask(j) == 0 && raw(j).abs() / peak >= threshold {
                *word |= mask(j);
                queue.push_back(j);
            }
        };
        let p = [i / strides[0], i / nz % ny, i % nz];
        for a in 0..3 {
            if p[a] > 0 {
                visit(i - strides[a]);
            } else {
                touches_boundary = true;
            }
            if p[a] + 1 < shape[a] {
                visit(i + strides[a]);
            } else {
                touches_boundary = true;
            }
        }
    }
    let mut side = 0.0_f64;
    for (word, &used) in bits.iter().enumerate() {
        if let (0, Some(data)) = (used, contiguous) {
            for &v in &data[word * 64..n.min(word * 64 + 64)] {
                side = side.max(v.abs());
            }
        } else if used != u64::MAX {
            for i in word * 64..n.min(word * 64 + 64) {
                if used & mask(i) == 0 {
                    side = side.max(raw(i).abs());
                }
            }
        }
    }
    (count, touches_boundary, side)
}

fn crossing(limit: usize, sample: impl Fn(usize) -> f64) -> Option<f64> {
    let mut prev = 1.0;
    for k in 1..=limit {
        let next = sample(k);
        if next <= 0.5 {
            return Some((k - 1) as f64 + (prev - 0.5) / (prev - next));
        }
        prev = next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disconnected_peak_and_quantity() {
        let mut p = Array3::zeros([5, 1, 1]);
        p[[1, 0, 0]] = -1.0;
        p[[3, 0, 0]] = 0.9;
        let run = |f: &Array3<f64>, kind| measure(f, kind, [2., 3., 4.], [1.; 3]).unwrap();
        let amplitude = run(&p, FieldKind::Pressure);
        p[[1, 0, 0]] = 1.;
        p[[3, 0, 0]] = 0.81;
        let power = run(&p, FieldKind::Intensity);
        assert_eq!(power.fwhm_m, [Some(2.), None, None]);
        assert_eq!(power.volume_m3, 24.);
        assert_eq!(power.shift_m, [1., -1., -1.]);
        assert!((power.sidelobe_db + 0.9151498112).abs() < 1e-9);
        assert!((amplitude.sidelobe_db - power.sidelobe_db).abs() < 1e-12);
        assert_eq!(amplitude.volume_m3, power.volume_m3);
    }

    #[test]
    fn face_connected_inclusive_contour_and_tie() {
        let mut f = Array3::zeros([5, 5, 5]);
        f[[1, 1, 1]] = 1.;
        f[[2, 1, 1]] = 0.25;
        f[[3, 2, 1]] = 1.;
        let m = measure(&f, FieldKind::Intensity, [1.; 3], [0.; 3]).unwrap();
        assert_eq!(m.peak_index, [1; 3]);
        assert_eq!(m.volume_m3, 2.);
        assert!(!m.touches_boundary);
        assert_eq!(m.sidelobe_db, 0.);
        assert!((m.fwhm_m[0].unwrap() - 7. / 6.).abs() < 1e-12);
    }

    #[test]
    fn nonstandard_layout_preserves_logical_coordinates() {
        let layout = leto::Layout::f_contiguous([3, 4, 7]).unwrap();
        let mut f = leto::Array::new(layout, leto::VecStorage::generate(84, || 0.0)).unwrap();
        f[[1, 2, 5]] = 1.0;
        f[[1, 2, 4]] = 0.5;
        f[[1, 2, 1]] = 0.9;
        let m = measure(&f, FieldKind::Pressure, [1.; 3], [0.; 3]).unwrap();
        assert_eq!(m.peak_index, [1, 2, 5]);
        assert_eq!(m.volume_m3, 2.);
        assert_eq!(m.fwhm_m[2], Some(1.5));
        assert!((m.sidelobe_db + 0.9151498112).abs() < 1e-9);
    }

    #[test]
    fn rejects_invalid_samples() {
        for v in [0., -1., f64::NAN, f64::INFINITY] {
            let f = Array3::from_elem([2; 3], v);
            assert!(measure(&f, FieldKind::Intensity, [1.; 3], [0.; 3]).is_err());
        }
    }
}
