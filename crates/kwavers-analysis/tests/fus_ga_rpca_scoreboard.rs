//! Scoreboard harness for Xue et al. (2026) GA-RPCA vs SVD clutter
//! filtering (DOI: 10.21037/qims-2026-0920), Table 1 operating points.
//!
//! This is a heavy, ignored-by-default integration test: it builds
//! synthetic I/Q ensembles from the paper's stated simulation and
//! phantom parameters, runs the CS / CR / GS / GR pipelines on identical
//! inputs, and prints SNR / CNR per the paper's Eqs. [8] and [9].
//!
//! The synthetic data are an I/Q-domain stand-in, NOT a Field II
//! reproduction: the paper's numbers come from Field II channel data
//! with delay-and-sum beamforming, which this harness does not
//! simulate. Scatterer densities and RMS amplitudes, vessel geometry
//! and Murray's-law velocities, angle counts, ensemble lengths, PRF,
//! and the 20 dB noise level are taken from the paper; the noise is
//! added post-beamforming (the paper adds it pre-beamforming), tissue
//! is present at every pixel (modelling PSF spillover into the lumen),
//! and ROIs are mask-derived (the paper's ROIs were manual).
//!
//! Run with:
//! `cargo test --release -p kwavers-analysis --test fus_ga_rpca_scoreboard -- --ignored --nocapture`

use std::f64::consts::PI;

use eunomia::Complex64;
use kwavers_analysis::signal_processing::clutter_filter::rpca_filter::grouped::grouped_power_doppler;
use kwavers_analysis::signal_processing::clutter_filter::{
    IqSvdClutterFilter, RpcaConfig, RpcaFilter,
};
use leto::{Array1, Array2, Array3};
use leto_ops::{hermitian_eigen_jacobi, HermitianEigenConfig};

// ---------------------------------------------------------------------------
// Deterministic RNG (SplitMix64) and complex Gaussian draws.
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on (0, 1).
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 + f64::MIN_POSITIVE
    }

    /// Standard complex Gaussian, E|z|² = 1.
    fn next_complex_gauss(&mut self) -> Complex64 {
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        Complex64::new(r * (2.0 * PI * u2).cos(), r * (2.0 * PI * u2).sin())
    }
}

// ---------------------------------------------------------------------------
// Scene definition.
// ---------------------------------------------------------------------------

/// One straight vessel segment in the (x, z) imaging plane, millimetres.
struct Segment {
    x0: f64,
    z0: f64,
    x1: f64,
    z1: f64,
    radius_mm: f64,
    mean_velocity_mm_s: f64,
}

struct SceneParams {
    angles: usize,
    frames_per_angle: usize,
    prf_hz: f64,
    nz: usize,
    nx: usize,
    dx_mm: f64,
    segments: Vec<Segment>,
    /// Per-pixel tissue power (reference 1.0 in both scenes).
    tissue_power: f64,
    /// Per-pixel blood power inside the lumen, relative to tissue.
    blood_power: f64,
    /// Noise power relative to mean total signal power (paper: 20 dB SNR).
    noise_snr_db: f64,
    seed: u64,
}

/// Per-pixel flow data derived from the segment geometry.
struct FlowField {
    mask: Vec<bool>,
    /// Arclength coordinate along the owning segment (mm).
    arclength: Vec<f64>,
    /// Local speed (mm/s) including the parabolic lumen profile.
    speed: Vec<f64>,
    /// Owning segment index per pixel (usize::MAX outside vessels).
    segment: Vec<usize>,
}

fn flow_field(params: &SceneParams) -> FlowField {
    let pixels = params.nz * params.nx;
    let mut mask = vec![false; pixels];
    let mut arclength = vec![0.0; pixels];
    let mut speed = vec![0.0; pixels];
    let mut segment = vec![usize::MAX; pixels];
    for iz in 0..params.nz {
        for ix in 0..params.nx {
            let (x, z) = (ix as f64 * params.dx_mm, iz as f64 * params.dx_mm);
            let p = iz * params.nx + ix;
            for (si, seg) in params.segments.iter().enumerate() {
                let (dx, dz) = (seg.x1 - seg.x0, seg.z1 - seg.z0);
                let len2 = dx * dx + dz * dz;
                let s = (((x - seg.x0) * dx + (z - seg.z0) * dz) / len2).clamp(0.0, 1.0);
                let (cx, cz) = (seg.x0 + s * dx, seg.z0 + s * dz);
                let dist = (x - cx).hypot(z - cz);
                if dist <= seg.radius_mm {
                    mask[p] = true;
                    segment[p] = si;
                    arclength[p] = s * len2.sqrt();
                    // Parabolic profile: centreline speed is twice the mean.
                    let frac = dist / seg.radius_mm;
                    speed[p] = 2.0 * seg.mean_velocity_mm_s * (1.0 - frac * frac);
                }
            }
        }
    }
    FlowField {
        mask,
        arclength,
        speed,
        segment,
    }
}

/// One segment's along-flow speckle process: a smoothed complex random
/// function of arclength, sampled on a fine grid, unit mean power.
struct FlowProcess {
    values: Vec<Complex64>,
    step_mm: f64,
    origin_mm: f64,
}

impl FlowProcess {
    fn new(rng: &mut Rng, length_mm: f64, step_mm: f64, smooth_samples: usize) -> Self {
        let n = (length_mm / step_mm).ceil() as usize + smooth_samples + 2;
        let mut raw: Vec<Complex64> = (0..n).map(|_| rng.next_complex_gauss()).collect();
        // Moving-average smoothing sets the along-flow correlation length.
        for _ in 0..2 {
            let mut out = vec![Complex64::new(0.0, 0.0); n];
            for i in 0..n {
                let mut acc = Complex64::new(0.0, 0.0);
                let mut count = 0.0;
                for k in 0..smooth_samples {
                    let j = i + k;
                    if j < n {
                        acc += raw[j];
                        count += 1.0;
                    }
                }
                out[i] = acc / count;
            }
            raw = out;
        }
        let mean_power: f64 = raw.iter().map(|z| z.norm_sqr()).sum::<f64>() / n as f64;
        let scale = 1.0 / mean_power.sqrt();
        for z in raw.iter_mut() {
            *z *= scale;
        }
        FlowProcess {
            values: raw,
            step_mm,
            origin_mm: 0.0,
        }
    }

    fn sample(&self, s_mm: f64) -> Complex64 {
        let pos = (s_mm - self.origin_mm) / self.step_mm;
        if pos < 0.0 {
            return self.values[0];
        }
        let i = pos.floor() as usize;
        if i + 1 >= self.values.len() {
            return self.values[self.values.len() - 1];
        }
        let frac = pos - i as f64;
        self.values[i] * (1.0 - frac) + self.values[i + 1] * frac
    }
}

/// Static per-angle tissue speckle field: smoothed complex Gaussian,
/// mean power `power`.
fn tissue_field(rng: &mut Rng, nz: usize, nx: usize, power: f64) -> Vec<Complex64> {
    let mut field: Vec<Complex64> = (0..nz * nx).map(|_| rng.next_complex_gauss()).collect();
    for _ in 0..2 {
        let mut out = vec![Complex64::new(0.0, 0.0); nz * nx];
        for iz in 0..nz {
            for ix in 0..nx {
                let mut acc = Complex64::new(0.0, 0.0);
                let mut count = 0.0;
                for dz in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let (jz, jx) = (iz as i32 + dz, ix as i32 + dx);
                        if jz >= 0 && jz < nz as i32 && jx >= 0 && jx < nx as i32 {
                            acc += field[jz as usize * nx + jx as usize];
                            count += 1.0;
                        }
                    }
                }
                out[iz * nx + ix] = acc / count;
            }
        }
        field = out;
    }
    let mean_power: f64 = field.iter().map(|z| z.norm_sqr()).sum::<f64>() / field.len() as f64;
    let scale = (power / mean_power).sqrt();
    for z in field.iter_mut() {
        *z *= scale;
    }
    field
}

/// Build the per-angle Casorati ensemble `X_a` (pixels × frames) for one
/// scene. Angle `a`, frame `k` is acquired at global time
/// `(k · angles + a) / PRF`, matching interleaved plane-wave acquisition.
fn build_ensemble(params: &SceneParams) -> Vec<Array2<Complex64>> {
    let pixels = params.nz * params.nx;
    let flow = flow_field(params);
    let mut rng = Rng(params.seed);

    // Along-flow processes: one per (segment, radial bin); 5 radial bins.
    let radial_bins = 5;
    let max_time = (params.frames_per_angle * params.angles) as f64 / params.prf_hz;
    let mut processes: Vec<Vec<FlowProcess>> = Vec::new();
    for seg in &params.segments {
        let seg_len = (seg.x1 - seg.x0).hypot(seg.z1 - seg.z0);
        let span = seg_len + 2.0 * seg.mean_velocity_mm_s * max_time + 4.0;
        let mut bins = Vec::new();
        for _ in 0..radial_bins {
            bins.push(FlowProcess::new(&mut rng, span, 0.05, 8));
        }
        processes.push(bins);
    }
    // Radial bin per vessel pixel from its distance to the segment axis.
    let mut pixel_bin = vec![0usize; pixels];
    for iz in 0..params.nz {
        for ix in 0..params.nx {
            let p = iz * params.nx + ix;
            if flow.mask[p] {
                let seg = &params.segments[flow.segment[p]];
                // Recover the radial fraction from the parabolic speed.
                let frac = (1.0 - flow.speed[p] / (2.0 * seg.mean_velocity_mm_s)).sqrt();
                pixel_bin[p] = ((frac * radial_bins as f64) as usize).min(radial_bins - 1);
            }
        }
    }

    let vessel_fraction = flow.mask.iter().filter(|&&m| m).count() as f64 / pixels as f64;
    let mean_signal_power =
        params.tissue_power + vessel_fraction * params.blood_power;
    let noise_power = mean_signal_power * 10f64.powf(-params.noise_snr_db / 10.0);
    let blood_scale = params.blood_power.sqrt();
    let noise_scale = noise_power.sqrt();

    let mut ensemble = Vec::with_capacity(params.angles);
    for a in 0..params.angles {
        let tissue = tissue_field(&mut rng, params.nz, params.nx, params.tissue_power);
        let mut x = Array2::from_elem((pixels, params.frames_per_angle), Complex64::new(0.0, 0.0));
        for k in 0..params.frames_per_angle {
            let tau = (k * params.angles + a) as f64 / params.prf_hz;
            for p in 0..pixels {
                let mut value = tissue[p];
                if flow.mask[p] {
                    let proc = &processes[flow.segment[p]][pixel_bin[p]];
                    // Scatterers now at arclength s entered at s + v·τ
                    // upstream coordinate of the advected speckle field.
                    value += proc.sample(flow.arclength[p] + flow.speed[p] * tau) * blood_scale;
                }
                value += rng.next_complex_gauss() * noise_scale;
                x[[p, k]] = value;
            }
        }
        ensemble.push(x);
    }
    ensemble
}
