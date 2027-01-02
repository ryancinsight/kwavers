//! Steering-dependent no-pass contours for a registered anatomy mask.
//!
//! All points and the mask must share the same physical frame. Resample
//! oblique segmentations into this frame first. A straight centre ray is a
//! geometric screening test only. Dilate the mask for finite aperture and
//! registration uncertainty and verify the resulting field independently.

use super::Point3;
use aequitas::systems::si::quantities::Length;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;
use std::num::NonZeroUsize;

/// Borrowed, axis-aligned segmentation. True voxels forbid transmission.
#[derive(Debug)]
pub struct NoPassMask<'a> {
    mask: &'a Array3<bool>,
    origin: [f64; 3],
    spacing: [f64; 3],
}

impl<'a> NoPassMask<'a> {
    /// `first` is the centre of voxel [0,0,0] in the array's frame.
    ///
    /// # Errors
    /// Rejects empty volumes, invalid origins and nonpositive or nonfinite spacing.
    pub fn new(
        mask: &'a Array3<bool>,
        first: Point3,
        spacing: [Length<f64>; 3],
    ) -> KwaversResult<Self> {
        let origin = xyz(first);
        let spacing = spacing.map(|v| v.into_base());
        if mask.shape().contains(&0)
            || !origin.iter().all(|v| v.is_finite())
            || !spacing.iter().all(|v| v.is_finite() && *v > 0.)
        {
            return Err(KwaversError::InvalidInput(
                "invalid no-pass mask geometry".into(),
            ));
        }
        Ok(Self {
            mask,
            origin,
            spacing,
        })
    }

    fn voxel(&self, point: Point3) -> KwaversResult<[f64; 3]> {
        let p = xyz(point);
        let shape = self.mask.shape();
        // In these coordinates the faces are integers.
        let q = std::array::from_fn(|a| (p[a] - self.origin[a]) / self.spacing[a] + 0.5);
        if (0..3).any(|a| !(0.0..=shape[a] as f64).contains(&q[a])) {
            return Err(KwaversError::InvalidInput(
                "no-pass ray outside registered volume".into(),
            ));
        }
        Ok(q)
    }

    /// Compute apodization for one steering point, preserving channel order.
    /// Pass the full element list (e.g. `placement.therapy_elements_m`) in
    /// contiguous equal-sized modules. Use size one for individual channels.
    /// A single intersecting ray silences its entire module. Remaining weights
    /// are unchanged. Include a known coupling region in the registered mask
    /// if the array sits beyond the imaged patient volume.
    ///
    /// # Errors
    /// Rejects invalid weights or geometry, incomplete modules, and a fully
    /// disabled aperture. Inputs are unchanged on every error.
    pub fn apodization(
        &self,
        elements: &[Point3],
        focus: Point3,
        weights: &[f64],
        module_size: NonZeroUsize,
    ) -> KwaversResult<Vec<f64>> {
        let n = module_size.get();
        if elements.is_empty()
            || elements.len() != weights.len()
            || !weights.len().is_multiple_of(n)
            || weights.iter().any(|w| !w.is_finite() || *w < 0.)
        {
            return Err(KwaversError::InvalidInput(
                "invalid module layout or apodization".into(),
            ));
        }
        let start = self.voxel(focus)?;
        let mut out = weights.to_vec();
        for (module, drive) in elements.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
            let mut blocked = false;
            for &element in module {
                let end = self.voxel(element)?;
                if end == start {
                    return Err(KwaversError::InvalidInput(
                        "element coincides with target".into(),
                    ));
                }
                if !blocked {
                    let delta = std::array::from_fn(|a| end[a] - start[a]);
                    blocked = hits(self.mask, start, delta, [0; 3], self.mask.shape(), [0., 1.]);
                }
            }
            if blocked {
                drive.fill(0.);
            }
        }
        if !out.iter().any(|w| *w > 0.) {
            return Err(KwaversError::InvalidInput(
                "no active aperture for target".into(),
            ));
        }
        Ok(out)
    }
}

fn xyz(p: Point3) -> [f64; 3] {
    [p.x_m, p.y_m, p.z_m]
}

// Split the longest side of a voxel box, clipping the ray parameter at
// each split. Both closed children include the shared face. The initial
// interval is valid because both endpoints are in the (convex) volume.
// Depth is bounded by the sum of ceil(log2(shape[a])). No ray buffers.
fn hits(
    mask: &Array3<bool>,
    start: [f64; 3],
    delta: [f64; 3],
    lo: [usize; 3],
    hi: [usize; 3],
    t: [f64; 2],
) -> bool {
    let mut a = 0;
    for i in 1..3 {
        if hi[i] - lo[i] > hi[a] - lo[a] {
            a = i;
        }
    }
    if hi[a] - lo[a] == 1 {
        return mask[lo];
    }
    let mid = lo[a] + (hi[a] - lo[a]) / 2;
    let mut left = hi;
    let mut right = lo;
    left[a] = mid;
    right[a] = mid;
    let d = delta[a];
    let x = mid as f64 - start[a];
    // Expand by a small voxel-space tolerance for grazing intersections.
    let eps = 16. * f64::EPSILON * (1. + start[a].abs() + d.abs() + mid as f64);
    let (mut l, mut r) = (t, t);
    if d > 0. {
        l[1] = l[1].min((x + eps) / d);
        r[0] = r[0].max((x - eps) / d);
    } else if d < 0. {
        l[0] = l[0].max((x + eps) / d);
        r[1] = r[1].min((x - eps) / d);
    } else {
        return (x >= -eps && hits(mask, start, delta, lo, left, t))
            || (x <= eps && hits(mask, start, delta, right, hi, t));
    }
    (l[0] <= l[1] && hits(mask, start, delta, lo, left, l))
        || (r[0] <= r[1] && hits(mask, start, delta, right, hi, r))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn p(x: f64, y: f64, z: f64) -> Point3 {
        Point3 {
            x_m: x,
            y_m: y,
            z_m: z,
        }
    }
    fn window(mask: &Array3<bool>) -> NoPassMask<'_> {
        NoPassMask::new(
            mask,
            p(-0.004, 0., 0.),
            [0.001, 0.002, 0.003].map(Length::from_base),
        )
        .unwrap()
    }
    #[test]
    fn occluding_one_of_two_mirror_modules_halves_focal_pressure() {
        use eunomia::Complex64;
        use kwavers_math::geometry::delays::focus_phase_delays;
        use kwavers_transducer::{
            rayleigh_pressure, PlanarAperture, PlanarApertureShape, RayleighIntegralSpec,
        };
        let mut mask = Array3::from_elem([9, 3, 5], false);
        mask[[2, 1, 2]] = true;
        let elements = [-0.004, -0.002, 0.002, 0.004].map(|x| p(x, 0.002, 0.));
        let focus = p(0., 0.002, 0.012);
        let weights = window(&mask)
            .apodization(&elements, focus, &[1.; 4], NonZeroUsize::new(2).unwrap())
            .unwrap();
        let centers = elements.map(xyz);
        let phases = focus_phase_delays(&centers, xyz(focus), 500_000., 1500.).unwrap();
        let spec =
            RayleighIntegralSpec::new(std::f64::consts::TAU * 500_000. / 1500., 0., 3, 3).unwrap();
        let pressure = |w: &[f64]| {
            let faces: Vec<_> = centers
                .iter()
                .enumerate()
                .map(|(i, &center)| {
                    PlanarAperture::oriented(
                        center,
                        [0., 0., 1.],
                        [1., 0., 0.],
                        PlanarApertureShape::Rectangle {
                            width_m: 0.001,
                            height_m: 0.001,
                        },
                        Complex64::from_polar(w[i], phases[i]),
                    )
                    .unwrap()
                })
                .collect();
            rayleigh_pressure(&[xyz(focus)], &faces, &spec).unwrap()[0]
        };
        let full = pressure(&[1.; 4]);
        let half = pressure(&weights);
        assert!((half + half - full).norm() < 1e-12 * full.norm());
    }

    #[test]
    fn steering_updates_module_mask_without_power_redistribution() {
        let mut mask = Array3::from_elem([9, 3, 5], false);
        mask[[2, 1, 2]] = true;
        let m = window(&mask);
        let elements = [-0.004, -0.002, 0.002, 0.004].map(|x| p(x, 0.002, 0.));
        let w = [0.1, 0.2, 0.3, 0.4];
        let f = p(0., 0.002, 0.012);
        assert_eq!(
            m.apodization(&elements, f, &w, NonZeroUsize::MIN).unwrap(),
            [0., 0.2, 0.3, 0.4]
        );
        let pair = NonZeroUsize::new(2).unwrap();
        assert_eq!(
            m.apodization(&elements, f, &w, pair).unwrap(),
            [0., 0., 0.3, 0.4]
        );
        assert_eq!(
            m.apodization(&elements, p(0.004, 0.002, 0.012), &w, pair)
                .unwrap(),
            w
        );
    }

    #[test]
    fn corner_contact_and_invalid_inputs_fail_closed() {
        let mut mask = Array3::from_elem([3, 3, 3], false);
        mask[[0, 1, 0]] = true;
        let m = window(&mask);
        let a = p(-0.004, 0., 0.);
        let b = p(-0.002, 0.004, 0.006);
        let one = NonZeroUsize::MIN;
        assert!(m.apodization(&[a], b, &[1.], one).is_err());
        assert!(m.apodization(&[b], a, &[1.], one).is_err());
        assert!(m.apodization(&[a], p(0., 0., 0.), &[1.], one).is_err());
        assert!(m
            .apodization(&[a], p(-0.002, 0., 0.), &[f64::NAN], one)
            .is_err());
        assert!(m
            .apodization(
                &[a],
                p(-0.002, 0., 0.),
                &[1.],
                NonZeroUsize::new(2).unwrap()
            )
            .is_err());
    }
    // Independent integer oracle: in a 3³ volume, centre-to-centre rays
    // intersect voxel faces only at multiples of 1/4 of the segment.
    #[test]
    fn every_voxel_and_ordered_pair_of_centres_matches_exact_contacts() {
        let xyz = |i: i32| [i / 9, i / 3 % 3, i % 3];
        for i in 0..27 {
            let b = xyz(i);
            let mut mask = Array3::from_elem([3; 3], false);
            mask[b.map(|x| x as usize)] = true;
            for j in 0..27 {
                for k in 0..27 {
                    let p = xyz(j);
                    let q = xyz(k);
                    let expected = (0..=4)
                        .any(|s| (0..3).all(|a| ((4 - s) * p[a] + s * q[a] - 4 * b[a]).abs() <= 2));
                    let start = p.map(|v| f64::from(v) + 0.5);
                    let delta = std::array::from_fn(|a| f64::from(q[a] - p[a]));
                    assert_eq!(
                        hits(&mask, start, delta, [0; 3], [3; 3], [0., 1.]),
                        expected
                    );
                }
            }
        }
    }
}
