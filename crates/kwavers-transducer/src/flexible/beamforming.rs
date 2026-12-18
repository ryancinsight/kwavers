//! Conformal beamforming for flexible (deformable) transducer arrays.
//!
//! A flexible array's value is that it can **refocus after it bends**: once the
//! tracked element positions move, the focusing law must be recomputed from the
//! deformed geometry. This module provides that geometry-driven beamformer plus
//! the coupling to the [`mems`](crate::mems) cell models that "populate" the
//! array — per-element transmit apodization from the CMUT flex-derating at the
//! locally-measured curvature.
//!
//! All functions take the element positions directly (an `n×3` view), so they
//! apply to any geometry — flat, curved, or arbitrarily deformed.
//!
//! # References
//! - Wang, Y., et al. (2018). "Conformable ultrasound arrays." (geometry-aware
//!   delay-and-sum focusing on deformed apertures).
//! - Khuri-Yakub & Oralkan (2011), CMUT flex-derating (`CmutCell::flex_gap_derating`).

use super::super::mems::CmutCell;
use aequitas::systems::si::quantities::{Dimensionless, Length, ReciprocalLength, Time, Velocity};
use aequitas::systems::si::units::{Meter, MeterPerSecond, PerMeter, Second};
use kwavers_core::error::KwaversResult;
use kwavers_math::geometry::delays;
use leto::{Array1, ArrayView2};

/// Conformal **delay-and-sum focusing** delays \`s` for a (possibly deformed)
/// array focusing at `focus` \`m`.
///
/// `τ_i = (d_max − d_i)/c` with `d_i = |focus − r_i|`. By construction every
/// element's emission arrives at the focus simultaneously:
/// `d_i/c + τ_i = d_max/c` for all `i`, so the farthest element fires first
/// (`τ = 0`) and the nearest is delayed the most. Delays are non-negative.
/// The law is the shared
/// [`focus_firing_delays`](kwavers_math::geometry::delays::focus_firing_delays)
/// (Szabo 2014, §7.3).
///
/// Returns an empty vector if `positions` is empty or non-finite, the focus is
/// non-finite, `c` is not positive and finite, or every element sits on the
/// focus.
#[must_use]
pub fn focusing_delays(
    positions: &ArrayView2<f64>,
    focus: [Length<f64>; 3],
    c: Velocity<f64>,
) -> Vec<Time<f64>> {
    let focus = focus.map(|coordinate| coordinate.in_unit::<Meter>());
    seconds(delays::focus_firing_delays(
        &rows(positions),
        focus,
        c.in_unit::<MeterPerSecond>(),
    ))
}

/// Far-field **plane-wave steering** delays \`s` toward direction `dir`.
///
/// `τ_i = (r_i·d̂ − min_j r_j·d̂)/c`: a plane wave travelling along `d̂` reaches
/// `r` at `t₀ + r·d̂/c`, so the most upstream element (smallest projection)
/// fires first (`τ = 0`) and the beam leaves along `+d̂`. This is the far-field
/// limit of [`focusing_delays`] for a focus far along `d̂`, and the law is the
/// shared
/// [`plane_wave_firing_delays`](kwavers_math::geometry::delays::plane_wave_firing_delays)
/// (Szabo 2014, §7.3).
///
/// `dir` is normalized internally. Returns empty if `positions` is empty or
/// non-finite, `c` is not positive and finite, or `dir` is zero or non-finite.
#[must_use]
pub fn steering_delays(
    positions: &ArrayView2<f64>,
    dir: [f64; 3],
    c: Velocity<f64>,
) -> Vec<Time<f64>> {
    let norm = dir[2]
        .mul_add(dir[2], dir[0].mul_add(dir[0], dir[1] * dir[1]))
        .sqrt();
    if !(norm.is_finite() && norm > 0.0) {
        return Vec::new();
    }
    seconds(delays::plane_wave_firing_delays(
        &rows(positions),
        dir.map(|component| component / norm),
        c.in_unit::<MeterPerSecond>(),
    ))
}

/// Element positions of an `n×3` view as rows for the shared delay laws.
fn rows(positions: &ArrayView2<f64>) -> Vec<[f64; 3]> {
    (0..positions.shape()[0])
        .map(|i| [positions[[i, 0]], positions[[i, 1]], positions[[i, 2]]])
        .collect()
}

/// Typed delays from a shared delay law; a refused law gives no delays.
fn seconds(delays: KwaversResult<Array1<f64>>) -> Vec<Time<f64>> {
    delays.map_or_else(
        |_| Vec::new(),
        |delays| {
            delays
                .iter()
                .map(|&t| Time::from_unit::<Second>(t))
                .collect()
        },
    )
}

/// Per-element local **Menger curvature** \[1/m] of the array centreline from
/// three consecutive element positions: `κ_i = 2|(r_i−r_{i-1})×(r_{i+1}−r_i)| /
/// (|r_i−r_{i-1}||r_{i+1}−r_i||r_{i+1}−r_{i-1}|)` (= `1/R_circumscribed`).
///
/// Endpoints copy their interior neighbour. Collinear (flat) triples give `0`.
/// Used to drive the CMUT flex-derating apodization below.
#[must_use]
pub fn per_element_curvature(positions: &ArrayView2<f64>) -> Vec<ReciprocalLength<f64>> {
    let n = positions.shape()[0];
    if n < 3 {
        return vec![ReciprocalLength::from_unit::<PerMeter>(0.0); n];
    }
    let row = |i: usize| [positions[[i, 0]], positions[[i, 1]], positions[[i, 2]]];
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let norm = |v: [f64; 3]| v[2].mul_add(v[2], v[0].mul_add(v[0], v[1] * v[1])).sqrt();
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1].mul_add(b[2], -(a[2] * b[1])),
            a[2].mul_add(b[0], -(a[0] * b[2])),
            a[0].mul_add(b[1], -(a[1] * b[0])),
        ]
    };

    let mut kappa = vec![0.0; n];
    for (i, cell) in kappa.iter_mut().enumerate().take(n - 1).skip(1) {
        let (pm, pi, pp) = (row(i - 1), row(i), row(i + 1));
        let a = sub(pi, pm);
        let b = sub(pp, pi);
        let chord = sub(pp, pm);
        let denom = norm(a) * norm(b) * norm(chord);
        *cell = if denom > 0.0 {
            2.0 * norm(cross(a, b)) / denom
        } else {
            0.0
        };
    }
    kappa[0] = kappa[1];
    kappa[n - 1] = kappa[n - 2];
    kappa
        .into_iter()
        .map(ReciprocalLength::from_unit::<PerMeter>)
        .collect()
}

/// Per-element transmit **apodization** for a CMUT-populated conformal array.
///
/// Each element's weight is the flex-derated output `CmutCell::flex_gap_derating(κ_i)`
/// at its local curvature `κ_i` — wrapping the array over tissue perturbs the
/// sub-micron gap and cuts output where curvature is high (§33.8). Weights lie
/// in `(0, 1]` (a flat element, `κ=0`, keeps the full weight `1`); they are
/// returned un-normalized so the caller can normalize per its transmit budget.
#[must_use]
pub fn cmut_flex_apodization(
    curvatures: &[ReciprocalLength<f64>],
    cell: &CmutCell,
) -> Vec<Dimensionless<f64>> {
    curvatures
        .iter()
        .map(|&k| cell.flex_gap_derating(k))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::quantities::{Length, Velocity};
    use aequitas::systems::si::units::{Meter, MeterPerSecond, PerMeter, Second};
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
    use leto::Array2;

    fn meters(value: f64) -> Length<f64> {
        Length::from_unit::<Meter>(value)
    }

    /// Build an `n×3` position array from rows.
    fn positions(rows: &[[f64; 3]]) -> Array2<f64> {
        let mut a = Array2::zeros([rows.len(), 3]);
        for (i, r) in rows.iter().enumerate() {
            a[[i, 0]] = r[0];
            a[[i, 1]] = r[1];
            a[[i, 2]] = r[2];
        }
        a
    }

    fn distance(p: [f64; 3], q: [f64; 3]) -> f64 {
        let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
        d[2].mul_add(d[2], d[0].mul_add(d[0], d[1] * d[1])).sqrt()
    }

    fn sound_speed() -> Velocity<f64> {
        Velocity::from_unit::<MeterPerSecond>(SOUND_SPEED_WATER_SIM)
    }

    /// The defining property: focusing delays make every element arrive at the
    /// focus simultaneously — `d_i/c + τ_i` is identical for all elements — and
    /// delays are non-negative with at least one zero (the farthest element).
    #[test]
    fn focusing_delays_align_arrivals_at_focus() {
        // An arbitrarily *deformed* 5-element array (not flat).
        let pos = positions(&[
            [-2e-3, 0.0, 0.0],
            [-1e-3, 0.2e-3, 0.0],
            [0.0, 0.3e-3, 0.0],
            [1e-3, 0.2e-3, 0.0],
            [2e-3, 0.0, 0.0],
        ]);
        let focus = [meters(0.0), meters(0.0), meters(10e-3)];
        let tau = focusing_delays(&pos.view(), focus, sound_speed());
        assert_eq!(tau.len(), 5);

        let arrival: Vec<f64> = (0..5)
            .map(|i| {
                let r = [pos[[i, 0]], pos[[i, 1]], pos[[i, 2]]];
                distance(r, [0.0, 0.0, 10e-3]) / SOUND_SPEED_WATER_SIM + tau[i].in_unit::<Second>()
            })
            .collect();
        let a0 = arrival[0];
        for a in &arrival {
            assert!(
                (a - a0).abs() <= 1e-15,
                "arrivals must coincide: {a} vs {a0}"
            );
        }
        assert!(tau.iter().all(|t| t.into_base() >= 0.0));
        assert!(
            tau.iter().any(|t| t.into_base().abs() < 1e-15),
            "farthest element has τ=0"
        );
    }

    /// Flat array, on-axis focus: delays are symmetric and peak at the centre
    /// (closest element ⇒ largest delay), zero at the edges (farthest).
    #[test]
    fn flat_array_on_axis_focus_is_symmetric_peaked_center() {
        let pos = positions(&[
            [-2e-3, 0.0, 0.0],
            [-1e-3, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1e-3, 0.0, 0.0],
            [2e-3, 0.0, 0.0],
        ]);
        let tau = focusing_delays(
            &pos.view(),
            [meters(0.0), meters(0.0), meters(20e-3)],
            sound_speed(),
        );
        assert!(
            (tau[0].into_base() - tau[4].into_base()).abs() < 1e-15,
            "symmetric"
        );
        assert!(
            (tau[1].into_base() - tau[3].into_base()).abs() < 1e-15,
            "symmetric"
        );
        assert!(tau[2] > tau[1] && tau[1] > tau[0], "peaked at centre");
        assert!(tau[0].into_base().abs() < 1e-15, "edges fire first");
    }

    /// Broadside steering (dir = +z) of a flat x-array gives equal (zero) delays;
    /// an oblique in-plane direction gives a monotone linear ramp.
    #[test]
    fn steering_delays_broadside_and_oblique() {
        let pos = positions(&[
            [0.0, 0.0, 0.0],
            [1e-3, 0.0, 0.0],
            [2e-3, 0.0, 0.0],
            [3e-3, 0.0, 0.0],
        ]);
        // Broadside (perpendicular to the array axis): all projections equal ⇒ τ=0.
        let broadside = steering_delays(&pos.view(), [0.0, 0.0, 1.0], sound_speed());
        assert!(broadside.iter().all(|t| t.into_base().abs() < 1e-15));

        // Along +x: projections increase with index ⇒ delays increase
        // linearly; the upstream element (index 0) fires first (#1355: the old
        // expectation had the downstream element first, which steers to −d̂).
        let along = steering_delays(&pos.view(), [1.0, 0.0, 0.0], sound_speed());
        let step = along[1].into_base() - along[0].into_base();
        assert!(step > 0.0);
        for i in 0..3 {
            assert!(
                (along[i + 1].into_base() - along[i].into_base() - step).abs() < 1e-15,
                "linear ramp"
            );
        }
        assert!(
            along[0].into_base().abs() < 1e-15,
            "upstream element fires first"
        );
    }

    /// #1355: a plane wave steered to +20° must peak at +20°, not −20°.
    ///
    /// Array factor `|Σ_i exp(j(k x_i sin a − ω τ_i))|` for a drive `s(t − τ_i)`
    /// (Szabo 2014, §7.3); the steering law must also equal the far-field limit
    /// of the focusing law, a focus 10 m away along the same direction.
    #[test]
    fn steering_twenty_degrees_peaks_at_plus_twenty_and_matches_far_focus() {
        let pitch = 0.3e-3;
        let rows: Vec<[f64; 3]> = (0..16)
            .map(|i| [(f64::from(i) - 7.5) * pitch, 0.0, 0.0])
            .collect();
        let pos = positions(&rows);
        let theta = 20.0_f64.to_radians();
        let dir = [theta.sin(), 0.0, theta.cos()];
        let c = 1540.0;
        let speed = Velocity::from_unit::<MeterPerSecond>(c);
        let tau: Vec<f64> = steering_delays(&pos.view(), dir, speed)
            .iter()
            .map(|t| t.in_unit::<Second>())
            .collect();
        assert_eq!(tau.len(), 16);

        let omega = 2.0 * std::f64::consts::PI * 5.0e6;
        let k = omega / c;
        let mut best = (f64::NEG_INFINITY, 0.0_f64);
        for step in -9000..=9000 {
            let a = (f64::from(step) * 0.01).to_radians();
            let (re, im) = rows.iter().zip(&tau).fold((0.0, 0.0), |(re, im), (r, &t)| {
                let phase = (k * r[0]).mul_add(a.sin(), -omega * t);
                (re + phase.cos(), im + phase.sin())
            });
            let af = re.hypot(im);
            if af > best.0 {
                best = (af, a);
            }
        }
        assert!(
            (best.1.to_degrees() - 20.0).abs() < 0.05,
            "beam must peak at +20°, got {}°",
            best.1.to_degrees()
        );

        let far = 10.0;
        let focus = [meters(far * dir[0]), meters(0.0), meters(far * dir[2])];
        let focus_tau = focusing_delays(&pos.view(), focus, speed);
        for (s, f) in tau.iter().zip(&focus_tau) {
            assert!(
                (s - f.in_unit::<Second>()).abs() < 1e-9,
                "steering {s} s vs far focus {} s",
                f.in_unit::<Second>()
            );
        }
    }

    /// Per-element curvature is zero for a collinear (flat) array and equals
    /// `1/R` for points on a circle of radius `R`.
    #[test]
    fn per_element_curvature_flat_zero_circle_inverse_radius() {
        let flat = positions(&[
            [-2e-3, 0.0, 0.0],
            [-1e-3, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1e-3, 0.0, 0.0],
            [2e-3, 0.0, 0.0],
        ]);
        for k in per_element_curvature(&flat.view()) {
            assert!(
                k.in_unit::<PerMeter>().abs() < 1e-9,
                "flat array curvature must be 0, got {k:?}"
            );
        }

        // Points on a circle of radius R in the x–z plane.
        let r = 5e-3;
        let mut rows = Vec::new();
        for j in -2..=2 {
            let theta = j as f64 * 0.1; // small arc
            rows.push([r * theta.sin(), 0.0, r * (1.0 - theta.cos())]);
        }
        let arc = positions(&rows);
        let kappa = per_element_curvature(&arc.view());
        // Interior points recover 1/R.
        for k in &kappa[1..kappa.len() - 1] {
            let k = k.in_unit::<PerMeter>();
            assert!(
                (k - 1.0 / r).abs() <= 1e-3 * (1.0 / r),
                "circle κ≈1/R: {k} vs {}",
                1.0 / r
            );
        }
    }

    /// CMUT flex apodization: flat elements keep full weight 1; curved elements
    /// are derated (< 1) and tighter-gap cells are derated more.
    #[test]
    fn cmut_flex_apodization_derates_curved_elements() {
        let cell = CmutCell::silicon(meters(60e-6), meters(2.0e-6), meters(0.2e-6)).unwrap();
        let curvatures = [
            ReciprocalLength::from_unit::<PerMeter>(0.0),
            ReciprocalLength::from_unit::<PerMeter>(1.0 / 2.0e-3),
            ReciprocalLength::from_unit::<PerMeter>(1.0 / 1.0e-3),
        ]; // flat, 2 mm, 1 mm radius
        let w = cmut_flex_apodization(&curvatures, &cell);
        assert!(
            (w[0].into_base() - 1.0).abs() < 1e-12,
            "flat element keeps full weight"
        );
        assert!(
            w[1] < w[0] && w[2] < w[1],
            "tighter curvature ⇒ more derating"
        );
        assert!(w
            .iter()
            .all(|x| x.into_base() > 0.0 && x.into_base() <= 1.0));

        // A tighter-gap cell loses more output at the same curvature.
        let tight = CmutCell::silicon(meters(60e-6), meters(2.0e-6), meters(0.1e-6)).unwrap();
        let wt = cmut_flex_apodization(&curvatures, &tight);
        assert!(wt[2] < w[2], "tighter gap ⇒ more flex derating");
    }
}
