//! Oblique cuts through a measured Cartesian peak.
use super::{invalid, measure, Array3, FieldKind, FocalMetrics, KwaversResult};
use aequitas::systems::si::quantities::Length;

/// Both coordinate systems use the same discrete maximum.
#[derive(Debug, Clone, Copy)]
pub struct BeamMetrics {
    /// Grid-axis metrics, with peak position translated to the supplied origin.
    pub cartesian: FocalMetrics,
    /// Signed peak-minus-target projections onto each beam axis in metres.
    pub shift_m: [f64; 3],
    /// Widths in metres in axis order. Missing if either cut is truncated.
    pub fwhm_m: [Option<f64>; 3],
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Supply sample-zero origin and target in the same Cartesian frame, with
/// one unit direction per row of `axes`. Cuts sample trilinear magnitude
/// at most a quarter cell per coordinate, including the final grid face.
/// The first sampled half-height bracket is interpolated linearly.
///
/// # Errors
/// Rejects invalid fields or geometry, including nonorthonormal axes.
pub fn measure_in_frame(
    field: &Array3<f64>,
    kind: FieldKind,
    spacing: [Length; 3],
    origin: [Length; 3],
    target: [Length; 3],
    axes: [[f64; 3]; 3],
) -> KwaversResult<BeamMetrics> {
    for (i, &axis) in axes.iter().enumerate() {
        if !axis.into_iter().all(f64::is_finite)
            || (dot(axis, axis) - 1.).abs() > 1e-9
            || axes[..i].iter().any(|&other| dot(axis, other).abs() > 1e-9)
        {
            return Err(invalid("beam axes must be orthonormal"));
        }
    }
    let spacing = spacing.map(|v| v.into_base());
    let origin = origin.map(|v| v.into_base());
    let relative = std::array::from_fn(|i| target[i].into_base() - origin[i]);
    let mut cartesian = measure(field, kind, spacing, relative)?;
    cartesian.peak_m = std::array::from_fn(|i| cartesian.peak_m[i] + origin[i]);
    let shift_m = axes.map(|axis| dot(cartesian.shift_m, axis));
    if !shift_m
        .into_iter()
        .chain(cartesian.peak_m)
        .all(f64::is_finite)
    {
        return Err(invalid("beam coordinate overflow"));
    }
    let mut fwhm_m = [None; 3];
    for (width, axis) in fwhm_m.iter_mut().zip(axes) {
        let rate: [f64; 3] = std::array::from_fn(|i| axis[i] / spacing[i]);
        let scale = rate.map(f64::abs).into_iter().fold(0., f64::max);
        if !scale.is_finite() || scale == 0. {
            return Err(invalid("invalid beam sampling rate"));
        }
        let side = |sign: f64| crossing(field, &cartesian, rate.map(|r| sign * r / scale));
        if let (Some(a), Some(b)) = (side(-1.), side(1.)) {
            let w = (a + b) / scale;
            if !w.is_finite() {
                return Err(invalid("beam width overflow"));
            }
            *width = Some(w);
        }
    }
    Ok(BeamMetrics {
        cartesian,
        shift_m,
        fwhm_m,
    })
}

fn crossing(field: &Array3<f64>, peak: &FocalMetrics, direction: [f64; 3]) -> Option<f64> {
    let start = peak.peak_index.map(|n| n as f64);
    let last = field.shape().map(|n| n - 1);
    let mut end = f64::INFINITY;
    for (i, d) in direction.into_iter().enumerate() {
        if d != 0. {
            let face = if d > 0. { last[i] as f64 } else { 0. };
            end = end.min((face - start[i]) / d);
        }
    }
    let (mut t, mut prev) = (0., 1.);
    while t < end {
        let next = (t + 0.25_f64).min(end);
        let p: [f64; 3] =
            std::array::from_fn(|i| (start[i] + direction[i] * next).clamp(0., last[i] as f64));
        let lo = p.map(|x| x.floor() as usize);
        let mut value = 0.;
        for mask in 0..8 {
            let mut weight = 1.;
            let index = std::array::from_fn(|i| {
                let frac = p[i] - lo[i] as f64;
                if mask & (1 << i) == 0 {
                    weight *= 1. - frac;
                    lo[i]
                } else {
                    weight *= frac;
                    (lo[i] + 1).min(last[i])
                }
            });
            value += weight * (field[index].abs() / peak.peak);
        }
        if value <= 0.5 {
            return Some(t + (next - t) * (prev - 0.5) / (prev - value));
        }
        t = next;
        prev = value;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const AXES: [[f64; 3]; 3] = [[0.8, 0.6, 0.], [-0.6, 0.8, 0.], [0., 0., 1.]];

    #[test]
    fn rotated_gaussian_with_anisotropic_sampling() {
        let spacing = [0.0002, 0.0003, 0.0004];
        let widths = [0.004, 0.008, 0.012];
        let mut f = Array3::zeros([61, 41, 41]);
        for i in 0..61 {
            for j in 0..41 {
                for k in 0..41 {
                    let p = std::array::from_fn(|a| {
                        ([i, j, k][a] as f64 - [30., 20., 20.][a]) * spacing[a]
                    });
                    let r2 = AXES
                        .into_iter()
                        .zip(widths)
                        .map(|(d, w)| (dot(p, d) / w).powi(2))
                        .sum::<f64>();
                    f[[i, j, k]] = (-4. * std::f64::consts::LN_2 * r2).exp();
                }
            }
        }
        let m = measure_in_frame(
            &f,
            FieldKind::Pressure,
            spacing.map(Length::from_base),
            [-0.006, -0.006, -0.008].map(Length::from_base),
            [-0.001, 0., 0.].map(Length::from_base),
            AXES,
        )
        .unwrap();
        assert_eq!(m.cartesian.peak_index, [30, 20, 20]);
        for (i, w) in widths.into_iter().enumerate() {
            assert!(m.cartesian.peak_m[i].abs() < 1e-14);
            assert!((m.shift_m[i] - AXES[i][0] * 0.001).abs() < 1e-14);
            assert!((m.fwhm_m[i].unwrap() - w).abs() < 0.00005);
        }
    }

    #[test]
    fn exact_contact_at_face_and_truncated_cuts() {
        let mut f = Array3::from_elem([5, 3, 1], -0.5);
        for i in 0..5 {
            f[[i, 1, 0]] = 1.;
        }
        let unit = [Length::from_base(1.); 3];
        let zero = [Length::from_base(0.); 3];
        let run = |axes| measure_in_frame(&f, FieldKind::Pressure, unit, zero, zero, axes);
        assert_eq!(run(AXES).unwrap().fwhm_m, [None; 3]);
        for i in [0, 1, 3, 4] {
            f[[i, 1, 0]] = -1.;
        }
        let identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let m = measure_in_frame(&f, FieldKind::Pressure, unit, zero, zero, identity).unwrap();
        assert_eq!(m.fwhm_m, [None, Some(2.), None]);
    }

    #[test]
    fn rejects_invalid_axes() {
        let f = Array3::from_elem([2; 3], 1.);
        let unit = [Length::from_base(1.); 3];
        for axis in [AXES[1], [0.; 3], [f64::NAN, 0., 0.]] {
            assert!(measure_in_frame(
                &f,
                FieldKind::Intensity,
                unit,
                unit,
                unit,
                [axis, AXES[1], AXES[2]]
            )
            .is_err());
        }
    }

    #[test]
    fn tilted_longitudinal_width_converges_under_grid_refinement() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let axes = [[s, 0., -s], [0., 1., 0.], [s, 0., s]];
        let mut previous = f64::INFINITY;
        for half in [8, 16, 32] {
            let step = 0.004 / half as f64;
            let side = 2 * half + 1;
            let field = Array3::from_shape_fn([side; 3], |index| {
                let p = index.map(|n| (n as f64 - half as f64) * step);
                let r2 = (dot(axes[0], p) / 0.002).powi(2)
                    + (p[1] / 0.002).powi(2)
                    + (dot(axes[2], p) / 0.006).powi(2);
                (-4. * std::f64::consts::LN_2 * r2).exp()
            });
            let m = measure_in_frame(
                &field,
                FieldKind::Pressure,
                [Length::from_base(step); 3],
                [Length::from_base(-0.004); 3],
                [Length::from_base(0.); 3],
                axes,
            )
            .unwrap();
            let error = (m.fwhm_m[2].unwrap() - 0.006).abs();
            assert!(error < previous);
            previous = error;
            assert!((m.cartesian.fwhm_m[2].unwrap() - 0.006 / 5_f64.sqrt()).abs() < 0.00005);
        }
        assert!(previous < 0.00003);
    }
}
