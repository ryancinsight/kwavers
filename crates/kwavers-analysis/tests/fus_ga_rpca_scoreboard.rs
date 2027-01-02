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

// ---------------------------------------------------------------------------
// Pipelines (Xue et al. §II-D): CS, CR, GS, GR on identical inputs.
// ---------------------------------------------------------------------------

/// CPWC compounding: mean across angles per compounded frame index.
fn cpwc(ensemble: &[Array2<Complex64>]) -> Array2<Complex64> {
    let [pixels, frames] = ensemble[0].shape();
    let mut out = Array2::from_elem((pixels, frames), Complex64::new(0.0, 0.0));
    for x in ensemble {
        for (o, &v) in out.iter_mut().zip(x.iter()) {
            *o += v;
        }
    }
    let scale = 1.0 / ensemble.len() as f64;
    for o in out.iter_mut() {
        *o *= scale;
    }
    out
}

/// Singular values of a Casorati matrix via its Gram matrix.
fn singular_values(x: &Array2<Complex64>) -> Vec<f64> {
    let [pixels, frames] = x.shape();
    let n = frames.min(pixels);
    let time_side = frames <= pixels;
    let mut gram = Array2::from_elem((n, n), Complex64::new(0.0, 0.0));
    for i in 0..n {
        for j in i..n {
            let mut sum = Complex64::new(0.0, 0.0);
            if time_side {
                for p in 0..pixels {
                    sum += x[[p, i]].conj() * x[[p, j]];
                }
            } else {
                for t in 0..frames {
                    sum += x[[i, t]] * x[[j, t]].conj();
                }
            }
            gram[[i, j]] = sum;
            gram[[j, i]] = sum.conj();
        }
    }
    let scale = gram.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    if scale == 0.0 {
        return vec![0.0; n];
    }
    for z in gram.iter_mut() {
        *z /= scale;
    }
    let eigen = hermitian_eigen_jacobi(&gram, HermitianEigenConfig::default())
        .expect("Gram matrix is Hermitian by construction");
    eigen
        .eigenvalues
        .iter()
        .map(|&l| (l.max(0.0) * scale).sqrt())
        .collect()
}

/// Clutter rank by the paper's baseline rule: the inflection (knee) point
/// of the normalized singular value curve, located as the point of
/// maximum distance from the chord joining the curve's endpoints.
/// Returns the number of leading modes treated as clutter (knee index
/// + 1), at least 1.
fn knee_rank(singular_values: &[f64]) -> usize {
    let m = singular_values.len();
    if m < 3 || singular_values[0] <= 0.0 {
        return 1;
    }
    let s: Vec<f64> = singular_values.iter().map(|&v| v / singular_values[0]).collect();
    let (x0, y0) = (0.0, s[0]);
    let (x1, y1) = ((m - 1) as f64, s[m - 1]);
    let chord = (x1 - x0).hypot(y1 - y0);
    let mut best = 0usize;
    let mut best_dist = 0.0;
    for (i, &si) in s.iter().enumerate() {
        let dist = ((y1 - y0) * i as f64 - (x1 - x0) * si + x1 * y0 - y1 * x0).abs() / chord;
        if dist > best_dist {
            best_dist = dist;
            best = i;
        }
    }
    (best + 1).min(m - 1).max(1)
}

/// Run the existing I/Q SVD clutter filter on one Casorati matrix
/// (pixels × frames) at the given rank; returns the filtered matrix.
fn svd_filter_casorati(x: &Array2<Complex64>, rank: usize) -> Array2<Complex64> {
    let [pixels, frames] = x.shape();
    let mut cube = Array3::from_elem((frames, 1, pixels), Complex64::new(0.0, 0.0));
    for p in 0..pixels {
        for t in 0..frames {
            cube[[t, 0, p]] = x[[p, t]];
        }
    }
    let result = IqSvdClutterFilter::new(rank)
        .expect("knee rank is valid")
        .filter_with_power(&cube)
        .expect("SVD filtering succeeds");
    let mut out = Array2::from_elem((pixels, frames), Complex64::new(0.0, 0.0));
    for p in 0..pixels {
        for t in 0..frames {
            out[[p, t]] = result.filtered_iq[[t, 0, p]];
        }
    }
    out
}

/// Plain power Doppler of a filtered Casorati matrix.
fn power_doppler(x: &Array2<Complex64>) -> Array1<f64> {
    let [pixels, frames] = x.shape();
    let mut pd = Array1::zeros(pixels);
    for p in 0..pixels {
        let mut sum = 0.0;
        for t in 0..frames {
            sum += x[[p, t]].norm_sqr();
        }
        pd[p] = sum;
    }
    pd
}

/// Run a per-angle closure over angle groups on up to `workers`
/// threads, with dynamic scheduling (each thread takes the next
/// unprocessed angle) so uneven per-angle costs stay balanced.
fn run_per_angle<T, F>(ensemble: &[Array2<Complex64>], workers: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(&Array2<Complex64>) -> T + Sync,
{
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<T>>> =
        ensemble.iter().map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers.max(1) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= ensemble.len() {
                    break;
                }
                *slots[i].lock().expect("result slot poisoned") = Some(f(&ensemble[i]));
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| slot.into_inner().expect("result slot poisoned").expect("every angle processed"))
        .collect()
}

/// All four pipelines' power Doppler images for one ensemble.
struct PipelinePds {
    cs: Array1<f64>,
    cr: Array1<f64>,
    gs: Array1<f64>,
    gr: Array1<f64>,
}

fn run_pipelines(ensemble: &[Array2<Complex64>]) -> PipelinePds {
    let config = RpcaConfig::default();
    let compounded = cpwc(ensemble);

    // CS: SVD after CPWC, knee-rank baseline.
    let cs_rank = knee_rank(&singular_values(&compounded));
    let cs = power_doppler(&svd_filter_casorati(&compounded, cs_rank));

    // CR: RPCA after CPWC.
    let cr_result = RpcaFilter::new(config.clone())
        .expect("default config is valid")
        .decompose(&compounded)
        .expect("CR decomposition succeeds");
    println!(
        "CR: {} iterations, converged {}, relative residual {:.3e}",
        cr_result.iterations, cr_result.converged, cr_result.relative_residual
    );
    let cr = power_doppler(&cr_result.sparse);

    // GS: per-angle SVD (knee rank per angle), then FMAS compounding.
    let gs_sparse = run_per_angle(ensemble, 3, |x| {
        let rank = knee_rank(&singular_values(x));
        svd_filter_casorati(x, rank)
    });
    let gs = grouped_power_doppler(&gs_sparse).expect("GS power Doppler succeeds");

    // GR: per-angle RPCA (GA-RPCA), then FMAS compounding.
    let gr_sparse = run_per_angle(ensemble, 3, |x| {
        let result = RpcaFilter::new(config.clone())
            .expect("default config is valid")
            .decompose(x)
            .expect("GR decomposition succeeds");
        println!(
            "GR angle: {} iterations, converged {}, relative residual {:.3e}",
            result.iterations, result.converged, result.relative_residual
        );
        result.sparse
    });
    let gr = grouped_power_doppler(&gr_sparse).expect("GR power Doppler succeeds");

    PipelinePds { cs, cr, gs, gr }
}

// ---------------------------------------------------------------------------
// Metrics: Xue et al. Eqs. [8] and [9], applied as printed.
// ---------------------------------------------------------------------------

fn snr_cnr(pd: &Array1<f64>, blood_roi: &[usize], background_roi: &[usize]) -> (f64, f64) {
    let mean_sq = |idx: &[usize]| {
        idx.iter().map(|&i| pd[i] * pd[i]).sum::<f64>() / idx.len() as f64
    };
    let mean = |idx: &[usize]| idx.iter().map(|&i| pd[i]).sum::<f64>() / idx.len() as f64;
    let blood_mean = mean(blood_roi);
    let bg_mean = mean(background_roi);
    let bg_var = background_roi
        .iter()
        .map(|&i| (pd[i] - bg_mean) * (pd[i] - bg_mean))
        .sum::<f64>()
        / background_roi.len() as f64;
    let snr = 10.0 * (mean_sq(blood_roi) / mean_sq(background_roi)).log10();
    let cnr = 10.0 * ((blood_mean - bg_mean).abs() / bg_var.sqrt()).log10();
    (snr, cnr)
}

fn rois(params: &SceneParams) -> (Vec<usize>, Vec<usize>) {
    let flow = flow_field(params);
    let mut blood = Vec::new();
    let mut background = Vec::new();
    for iz in 0..params.nz {
        for ix in 0..params.nx {
            let p = iz * params.nx + ix;
            if flow.mask[p] {
                blood.push(p);
                continue;
            }
            // Background: at least 6 pixels (Chebyshev) from any vessel pixel.
            let mut near = false;
            for jz in iz.saturating_sub(6)..=(iz + 6).min(params.nz - 1) {
                for jx in ix.saturating_sub(6)..=(ix + 6).min(params.nx - 1) {
                    if flow.mask[jz * params.nx + jx] {
                        near = true;
                    }
                }
            }
            if !near {
                background.push(p);
            }
        }
    }
    (blood, background)
}

fn report(name: &str, params: &SceneParams, published: [(&str, f64, f64); 4]) {
    let ensemble = build_ensemble(params);
    let pds = run_pipelines(&ensemble);
    let (blood_roi, background_roi) = rois(params);
    println!("\n=== {name} (stand-in, I/Q domain) ===");
    println!(
        "blood ROI {} px, background ROI {} px",
        blood_roi.len(),
        background_roi.len()
    );
    let mut gaps = (0.0, 0.0, 0.0, 0.0);
    for ((label, pd), (_, pub_snr, pub_cnr)) in [
        ("CS", &pds.cs),
        ("CR", &pds.cr),
        ("GS", &pds.gs),
        ("GR", &pds.gr),
    ]
    .iter()
    .zip(published.iter())
    {
        let (snr, cnr) = snr_cnr(pd, &blood_roi, &background_roi);
        println!("{label}: SNR {snr:.2} dB (published {pub_snr:.2}), CNR {cnr:.2} dB (published {pub_cnr:.2})");
        if *label == "CS" {
            gaps.0 = snr;
            gaps.1 = cnr;
        }
        if *label == "GR" {
            gaps.2 = snr;
            gaps.3 = cnr;
        }
    }
    println!(
        "GR − CS: SNR {:+.2} dB (published {:+.2}), CNR {:+.2} dB (published {:+.2})",
        gaps.2 - gaps.0,
        published[3].1 - published[0].1,
        gaps.3 - gaps.1,
        published[3].2 - published[0].2,
    );
}

// ---------------------------------------------------------------------------
// Scenes and scoreboard tests.
// ---------------------------------------------------------------------------

fn simulation_params() -> SceneParams {
    // Xue et al. Field II simulation: 128-element array, 7.5 MHz
    // (λ = 0.205 mm), 9 plane waves −10°..+10°, PRF 5 kHz, ensemble 100,
    // three-level renal bifurcation, Murray's-law velocities, scatterer
    // RMS 3.16e-2 (blood) / 3.16e-3 (tissue) at equal density 5/λ³ —
    // a 100:1 per-pixel power ratio — and 20 dB SNR noise.
    SceneParams {
        angles: 9,
        frames_per_angle: 100,
        prf_hz: 5000.0,
        nz: 80,
        nx: 64,
        dx_mm: 0.2,
        segments: vec![
            Segment { x0: 6.4, z0: 2.0, x1: 6.4, z1: 9.0, radius_mm: 0.5, mean_velocity_mm_s: 500.0 },
            Segment { x0: 6.4, z0: 9.0, x1: 3.4, z1: 13.0, radius_mm: 0.3, mean_velocity_mm_s: 304.0 },
            Segment { x0: 6.4, z0: 9.0, x1: 9.4, z1: 13.0, radius_mm: 0.25, mean_velocity_mm_s: 283.0 },
            Segment { x0: 7.9, z0: 11.0, x1: 10.4, z1: 14.5, radius_mm: 0.1, mean_velocity_mm_s: 184.0 },
        ],
        tissue_power: 1.0,
        blood_power: 100.0,
        noise_snr_db: 20.0,
        seed: 0x2026_1228,
    }
}

fn phantom_params() -> SceneParams {
    // Xue et al. phantom: silicone tube ID 0.5 mm in gelatin, Doppler
    // fluid at 1 mL/s (mean velocity Q/A ≈ 5093 mm/s), L11-4v at
    // 6.25 MHz, 7 plane waves −5°..+5°, PRF 5 kHz, 300 frames per angle.
    // Blood power and noise level are NOT stated for the phantom; the
    // simulation's 100:1 ratio and 20 dB SNR are carried over and the
    // scoreboard records this assumption.
    SceneParams {
        angles: 7,
        frames_per_angle: 300,
        prf_hz: 5000.0,
        nz: 48,
        nx: 64,
        dx_mm: 0.125,
        segments: vec![Segment {
            x0: 1.0,
            z0: 4.0,
            x1: 7.0,
            z1: 4.0,
            radius_mm: 0.25,
            mean_velocity_mm_s: 5093.0,
        }],
        tissue_power: 1.0,
        blood_power: 100.0,
        noise_snr_db: 20.0,
        seed: 0x2026_1229,
    }
}

#[test]
#[ignore = "heavy scoreboard run; see module docs for the command"]
fn fus_ga_rpca_scoreboard_simulation() {
    report(
        "Simulation",
        &simulation_params(),
        [
            ("CS", 15.36, 10.67),
            ("CR", 19.92, 13.84),
            ("GS", 20.56, 16.41),
            ("GR", 27.97, 17.03),
        ],
    );
}

#[test]
#[ignore = "heavy scoreboard run; see module docs for the command"]
fn fus_ga_rpca_scoreboard_phantom() {
    report(
        "Phantom (synthetic stand-in at phantom parameters)",
        &phantom_params(),
        [
            ("CS", 21.99, 3.52),
            ("CR", 20.30, 5.17),
            ("GS", 23.78, 8.06),
            ("GR", 40.48, 11.47),
        ],
    );
}

/// Diagnostic: iteration count and wall time for one per-angle RPCA
/// decomposition in each scene (used to size the full scoreboard run).
#[test]
#[ignore = "diagnostic probe; run explicitly"]
fn rpca_angle_probe() {
    for (name, params) in [
        ("simulation", simulation_params()),
        ("phantom", phantom_params()),
    ] {
        let ensemble = build_ensemble(&params);
        let start = std::time::Instant::now();
        let result = RpcaFilter::new(RpcaConfig::default())
            .expect("default config is valid")
            .decompose(&ensemble[0])
            .expect("decomposition succeeds");
        println!(
            "{name} angle 0: {} iterations, converged {}, relative residual {:.3e}, {:?}",
            result.iterations, result.converged, result.relative_residual,
            start.elapsed()
        );
    }
}
