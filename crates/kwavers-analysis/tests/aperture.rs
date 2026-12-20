//! #1961 / #1963. Provisional regression gates, pending the original A1–A7 rubric.
//!
//! Local checks cover pressure and intensity theory widths, connected volume
//! invariance, projected width, alias onset, element rolloff, command loss
//! at an element null, and independent two-zone correction.
//!
//! Monochromatic scalar Fresnel model in a local beam frame. The circular
//! pupil has diameter 48 wavelengths at fixed range 4D. Local x and y are
//! in λF#, z in λF#². Steering projects the pupil along x and the steering
//! phase cancels at the command. Element response uses the common outgoing
//! direction (pattern multiplication), neglecting curvature within each tile.
//! These normalized pressures use equal total coherent drive, with no
//! per-angle renormalization. This is neither a full-wave nor a hardware test.
//!
//! Run with --nocapture. The local volume excludes distant replicas by
//! construction. The independent visible azimuth cut includes them, even
//! when a replica exceeds the commanded peak.

use std::f64::consts::{PI, TAU};

use eunomia::Complex64;
use kwavers_analysis::focal::{measure, FieldKind};
use kwavers_math::{j0, sinc};
use leto::Array3;

const D: f64 = 48.0;
const LAMBDA: f64 = 1.5e-3;
const F: f64 = 4.0;
const STEP: [f64; 3] = [0.1 * LAMBDA * F, 0.1 * LAMBDA * F, 0.4 * LAMBDA * F * F];
const H: usize = 20;
const N: usize = 2 * H + 1;
const TARGET: [f64; 3] = [STEP[0] * H as f64, STEP[1] * H as f64, STEP[2] * H as f64];

fn lateral(i: usize) -> f64 {
    (i as f64 - H as f64) * 0.1
}

// Integrate the continuous pupil independently in squared radius t.
// Angular integration gives J0; the on-axis integral gives sinc(πz/8).
fn reference() -> Array3<f64> {
    let octant = Array3::from_shape_fn([H + 1; 3], |[x, y, z]| {
        let radius = 0.1 * (x as f64).hypot(y as f64);
        let mut sum = Complex64::new(0.0, 0.0);
        for i in 0..128 {
            let t = (f64::from(i) + 0.5) / 128.0;
            let phase = PI * 0.4 * z as f64 * t / 4.0;
            sum += Complex64::from_polar(1.0, phase) * j0(PI * radius * t.sqrt());
        }
        sum.norm() / 128.0
    });
    Array3::from_shape_fn([N; 3], |index| octant[index.map(|i| i.abs_diff(H))])
}

// Midpoint rasterization, retaining centers inside the disk. Reflections
// give a cosine pair per axis. Store only the first quadrant's columns.
struct Pupil {
    pitch: f64,
    coords: Vec<f64>,
    heights: Vec<usize>,
    count: f64,
}

impl Pupil {
    fn new(pitch: f64) -> Self {
        let coords: Vec<_> = (0..(D / (2.0 * pitch)) as usize)
            .map(|i| (i as f64 + 0.5) * pitch / D)
            .collect();
        let heights: Vec<_> = coords
            .iter()
            .map(|x| coords.partition_point(|y| x * x + y * y <= 0.25))
            .collect();
        let count = heights.iter().sum::<usize>() as f64;
        Self {
            pitch,
            coords,
            heights,
            count,
        }
    }

    fn point_field(&self, cosine: f64) -> Array3<f64> {
        let mut octant = Array3::zeros([H + 1; 3]);
        let mut prefix = vec![Complex64::new(0.0, 0.0); self.coords.len() + 1];
        for k in 0..=H {
            let phase = |r: f64, i: usize| {
                let angle = PI * 0.4 * k as f64 * r * r;
                Complex64::from_polar(1.0, angle) * (TAU * 0.1 * i as f64 * r).cos()
            };
            for j in 0..=H {
                for (b, &y) in self.coords.iter().enumerate() {
                    prefix[b + 1] = prefix[b] + phase(y, j);
                }
                for i in 0..=H {
                    let mut sum = Complex64::new(0.0, 0.0);
                    for (&x, &n) in self.coords.iter().zip(&self.heights) {
                        sum += phase(cosine * x, i) * prefix[n];
                    }
                    octant[[i, j, k]] = sum.norm() / self.count;
                }
            }
        }
        Array3::from_shape_fn([N; 3], |index| octant[index.map(|i| i.abs_diff(H))])
    }

    // Sample the visible cut independently of analytic grating orders.
    // Use the first circular-aperture null to exclude the command, so
    // this competitor level differs from the local −6 dB exterior maximum.
    fn competitor(&self, steer: f64, width: f64) -> f64 {
        let mut best = 0.0_f64;
        for i in -4096..=4096 {
            let u = f64::from(i) / 4096.0;
            let delta = D * (u - steer);
            if delta.abs() < 1.22 {
                continue;
            }
            let sum: f64 = self
                .coords
                .iter()
                .zip(&self.heights)
                .map(|(&r, &n)| (TAU * r * delta).cos() * n as f64)
                .sum();
            best = best.max((sum * sinc(PI * width * u)).abs() / self.count);
        }
        best
    }
}

#[test]
fn matched_subdivision_and_steering() {
    let disk = reference();
    let base = measure(&disk, FieldKind::Pressure, STEP, TARGET).unwrap();
    let intensity = Array3::from_shape_fn([N; 3], |i| disk[i].powi(2));
    let power = measure(&intensity, FieldKind::Intensity, STEP, TARGET).unwrap();
    // O'Neil/Kossoff diffraction anchors. The often quoted pair 1.41,
    // 7.1 mixes half-pressure lateral and half-intensity axial widths.
    for (widths, lateral_factor, axial_factor) in [
        (base.fwhm_m, 1.41, 9.65),
        (power.fwhm_m, 1.03, 7.09),
    ] {
        for width in &widths[..2] {
            assert!((width.unwrap() / (LAMBDA * F) - lateral_factor).abs() < 0.02);
        }
        assert!((widths[2].unwrap() / (LAMBDA * F * F) - axial_factor).abs() < 0.04);
    }
    assert_eq!(base.volume_m3, power.volume_m3);
    assert!(!base.touches_boundary);
    eprintln!(
        "continuous pressure FWHM_m={:?} volume_m3={}",
        base.fwhm_m, base.volume_m3
    );

    for pitch in [0.5, 0.75, 1.0, 1.5, 2.0] {
        let pupil = Pupil::new(pitch);
        for degrees in [0, 10, 20, 30, 40] {
            let (s, c) = f64::from(degrees).to_radians().sin_cos();
            let point = pupil.point_field(c);
            for width in [0.0, pupil.pitch] {
                let field = Array3::from_shape_fn([N; 3], |[x, y, z]| {
                    let dx = sinc(PI * width * (s + c * lateral(x) / D));
                    let dy = sinc(PI * width * lateral(y) / D);
                    (point[[x, y, z]] * dx * dy).abs()
                });
                let m = measure(&field, FieldKind::Pressure, STEP, TARGET).unwrap();
                let other = pupil.competitor(s, width);
                let competitor_db = 20.0 * (other / m.peak).log10();
                eprintln!(
                    "pitch_λ={pitch} width_λ={width} deg={degrees} peak_rel={} shift_m={:?} \
                     FWHM_m={:?} volume_m3={} truncated={} exterior_dB={} competitor_dB={competitor_db}",
                    m.peak, m.shift_m, m.fwhm_m, m.volume_m3, m.touches_boundary, m.sidelobe_db
                );
                if degrees == 0 {
                    // Rasterized edge and voxel-count allowance.
                    assert!((m.volume_m3 / base.volume_m3 - 1.0).abs() < 0.04);
                    assert!(m.sidelobe_db <= -6.0 && !m.touches_boundary);
                }
                if width == 0.0 {
                    assert_eq!(m.peak_index, [H; 3]);
                    assert!((m.peak - 1.0).abs() < 1e-12);
                    let projected = m.fwhm_m[0].unwrap() * c / base.fwhm_m[0].unwrap();
                    assert!((projected - 1.0).abs() < 0.03);
                    // A first-order replica is visible iff |sin θ − λ/p| ≤ 1.
                    if (s - 1.0 / pitch).abs() <= 1.0 {
                        assert!(other > 0.99);
                    } else {
                        assert!(other < 0.16);
                    }
                } else if pitch == 0.5 {
                    assert!(m.peak > 0.83 && competitor_db < -15.0);
                } else if pitch == 2.0 && degrees == 30 {
                    // First element null at the command, replica at broadside.
                    // The weak local residual is clipped by the ROI.
                    assert!(m.peak < 0.02 && competitor_db > 30.0);
                    assert!(m.touches_boundary && m.fwhm_m.contains(&None));
                } else if pitch == 1.0 && degrees == 40 {
                    assert!(competitor_db > 4.0);
                }
            }
        }
    }
}

#[test]
fn correction_restores_coherence_at_fixed_subdivision() {
    // A separate two-zone phase screen, fixed pitch and drive. A common
    // phase cannot correct the relative error between the two half-disks.
    let pupil = Pupil::new(1.0);
    let response = |correction: f64| {
        let mut sum = Complex64::new(0.0, 0.0);
        for &n in &pupil.heights {
            for sign in [-1.0, 1.0] {
                let error = sign * PI / 3.0;
                sum += Complex64::from_polar(n as f64, error - sign * correction);
            }
        }
        sum.norm() / (2.0 * pupil.count)
    };
    assert!((response(0.0) - 0.5).abs() < 1e-12);
    assert!((response(PI / 3.0) - 1.0).abs() < 1e-12);
}
