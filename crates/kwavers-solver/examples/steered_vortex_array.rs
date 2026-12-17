//! Equivalence proof for the phased-array source abstraction (kwavers
//! #1715): the steered-vortex audit's case B (m = 1 steered to
//! (4, 0, 30) mm), rebuilt with `kwavers_source::PhasedArray` in place of
//! the audit harness's hand-built mask / phase / signal code.
//!
//! Everything else — grid, medium, solver configuration, DFT extraction,
//! analysis — is the audit's, unchanged, so the focal-plane phasor metrics
//! must reproduce the audit's case B record
//! (~/workspace/kwavers-work/steered-vortex-audit/caseB/meta.txt):
//! located core (4.00, 0.10) mm, null 137.9 Pa, ring max 5149.2 Pa at
//! r = 1.63 mm, depth -31.4 dB, wrap +1.0000 * 2pi.
//!
//! Modes: bench (40 steps, timing) | run <out_dir> (case B only)

#![expect(
    clippy::print_stdout,
    reason = "example reports its equivalence metrics on stdout by design"
)]

use kwavers_boundary::{CPMLConfig, PerDimensionPML};
use kwavers_grid::Grid;
use kwavers_medium::{HomogeneousMedium, Medium};
use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
use kwavers_solver::forward::pstd::config::{BoundaryConfig, KSpaceMethod};
use kwavers_solver::forward::pstd::{PSTDConfig, PSTDSolver};
use kwavers_source::phased_array::{wavenumber, DriveWaveform, PhaseLaw, PhasedArray};
use kwavers_source::GridSource;
use std::f64::consts::TAU;
use std::time::Instant;

// --- physics ------------------------------------------------------------
const F0: f64 = 1.0e6;
const OMEGA: f64 = TAU * F0;
const C_W: f64 = 1500.0; // water sound speed [m/s]
const RHO_W: f64 = 1000.0; // water density [kg/m^3]
const U0: f64 = 0.02; // per-element normal-velocity amplitude [m/s]

// --- array ---------------------------------------------------------------
const ARRAY_R_MM: f64 = 12.0;
const PITCH_MM: f64 = 1.5;
const FOCUS_Z_MM: f64 = 30.0;

// --- grid ------------------------------------------------------------------
const DX: f64 = 3.0e-4; // 0.3 mm -> 5.0 ppw in water at 1 MHz
const NX: usize = 140;
const NY: usize = 140;
const NZ: usize = 140;
const ICX: usize = 70;
const ICY: usize = 70;
const PML: usize = 10;
const K_SRC: usize = 10; // z = 0 plane
const K_FOC: usize = K_SRC + 100; // z = 30 mm (100 cells * 0.3 mm)

const DT: f64 = 5.0e-8; // CFL 0.25; exactly 20 steps per period
                        // Steady state at the focal plane: the farthest element (R = 32.3 mm)
                        // delivers full-amplitude signal at 6 us (ramp) + 21.5 us (travel) =
                        // 27.5 us. T_END = 31 us with the DFT over the last 3 us (3 periods,
                        // 60 samples) sits entirely after that; the analysis reports a
                        // split-window steadiness check on the accumulated phasor.
const T_END: f64 = 31.0e-6;
const NT: usize = (T_END / DT) as usize; // 620
const DFT_WINDOW: f64 = 3.0e-6; // last 3 us = 3 periods = 60 samples

struct Case {
    label: &'static str,
    m: i32,
    target_mm: (f64, f64, f64),
}

fn case(name: &str) -> Case {
    match name {
        "A" => Case {
            label: "A on-axis vortex m=1",
            m: 1,
            target_mm: (0.0, 0.0, FOCUS_Z_MM),
        },
        "B" => Case {
            label: "B steered vortex m=1",
            m: 1,
            target_mm: (4.0, 0.0, FOCUS_Z_MM),
        },
        "C" => Case {
            label: "C steered focus m=0 control",
            m: 0,
            target_mm: (4.0, 0.0, FOCUS_Z_MM),
        },
        other => panic!("unknown case {other:?} (A|B|C)"),
    }
}

/// Build case B's source through the phased-array abstraction.
///
/// The array lives in absolute grid coordinates: the disc centre is the
/// grid point (70, 70, 10), i.e. (21, 21, 3) mm, and the steered target
/// is (25, 21, 33) mm. The phase law is the audit's
/// phi_e = k * R_e + m * theta_e with the azimuth taken about the array
/// centre; the waveform is the audit's 0.02 m/s sinusoid under a
/// 6-period raised-cosine ramp. Lowering snaps the elements onto their
/// grid cells and emits the signal in the solver's point order.
fn build_source(cs: &Case) -> GridSource {
    assert_eq!(
        cs.label, "B steered vortex m=1",
        "this example ports case B only"
    );
    let centre = [ICX as f64 * DX, ICY as f64 * DX, K_SRC as f64 * DX];
    let target = [
        centre[0] + cs.target_mm.0 * 1e-3,
        centre[1] + cs.target_mm.1 * 1e-3,
        centre[2] + cs.target_mm.2 * 1e-3,
    ];
    let law = PhaseLaw::new()
        .focusing(target, wavenumber(F0, C_W))
        .helical(cs.m, centre, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let array = PhasedArray::disc(centre, [0.0, 0.0, 1.0], ARRAY_R_MM * 1e-3, PITCH_MM * 1e-3)
        .with_phase_law(law)
        .with_waveform(DriveWaveform::new(F0, U0).with_ramp_periods(6.0));
    println!(
        "source: {} elements (disc r = {} mm, pitch {} mm), target = {:?} mm, m = {}",
        array.element_count(),
        ARRAY_R_MM,
        PITCH_MM,
        cs.target_mm,
        cs.m
    );
    let grid = Grid::new(NX, NY, NZ, DX, DX, DX).expect("grid");
    array.to_grid_source(&grid, DT, NT).expect("lowering")
}

/// Bilinear interpolation of a phasor component plane at (x, y) [m]
/// (plane indexed [j * NX + i], origin at (ICX, ICY)).
fn sample(plane: &[f64], x: f64, y: f64) -> f64 {
    let fx = x / DX + ICX as f64;
    let fy = y / DX + ICY as f64;
    let i0 = fx.floor() as usize;
    let j0 = fy.floor() as usize;
    let (ax, ay) = (fx - i0 as f64, fy - j0 as f64);
    let idx = |i: usize, j: usize| j * NX + i;
    plane[idx(i0, j0)] * (1.0 - ax) * (1.0 - ay)
        + plane[idx(i0 + 1, j0)] * ax * (1.0 - ay)
        + plane[idx(i0, j0 + 1)] * (1.0 - ax) * ay
        + plane[idx(i0 + 1, j0 + 1)] * ax * ay
}

fn amp_at(re: &[f64], im: &[f64], x: f64, y: f64) -> f64 {
    sample(re, x, y).hypot(sample(im, x, y))
}

fn analyse(re: &[f64], im: &[f64], cs: &Case) -> String {
    let (tx, ty) = (cs.target_mm.0 * 1e-3, cs.target_mm.1 * 1e-3);
    // Locate the extremum (null for vortex, peak for control) on a fine
    // sub-grid (0.05 mm) within 3 mm of the intended core, using the
    // interpolated phasor.
    let step = 0.05e-3;
    let mut best = (f64::INFINITY, tx, ty); // (amp, x, y) for min search
    let mut peak = (0.0_f64, tx, ty);
    let n = (3.0e-3 / step) as i32;
    for a in -n..=n {
        for b in -n..=n {
            let x = tx + a as f64 * step;
            let y = ty + b as f64 * step;
            if (x - tx).powi(2) + (y - ty).powi(2) > (3.0e-3_f64).powi(2) {
                continue;
            }
            let amp = amp_at(re, im, x, y);
            if amp < best.0 {
                best = (amp, x, y);
            }
            if amp > peak.0 {
                peak = (amp, x, y);
            }
        }
    }
    let (core_x, core_y) = if cs.m == 0 {
        (peak.1, peak.2)
    } else {
        (best.1, best.2)
    };
    let err_mm = ((core_x - tx).powi(2) + (core_y - ty).powi(2)).sqrt() * 1e3;
    // Azimuthal-mean radial profile around the located core.
    let nbins = 80usize; // 0.05 mm bins to 4 mm
    let mut prof = vec![0.0_f64; nbins];
    let ns = 360usize;
    for (b, p) in prof.iter_mut().enumerate() {
        let r = (b as f64 + 0.5) * step;
        let mut s = 0.0;
        for q in 0..ns {
            let th = TAU * q as f64 / ns as f64;
            s += amp_at(re, im, core_x + r * th.cos(), core_y + r * th.sin());
        }
        *p = s / ns as f64;
    }
    let (b_ring, a_ring) = prof
        .iter()
        .enumerate()
        .skip(8) // ignore r < 0.4 mm
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(b, &a)| (b, a))
        .unwrap();
    let r_ring = (b_ring as f64 + 0.5) * step;
    let a_core = amp_at(re, im, core_x, core_y);
    let a_target = amp_at(re, im, tx, ty);
    let mut a_global = 0.0_f64;
    for idx in 0..NX * NY {
        a_global = a_global.max(re[idx].hypot(im[idx]));
    }
    // Azimuthal phase wrap on the circle r = r_ring around the located core.
    let nwrap = 720usize;
    let mut total = 0.0_f64;
    let mut prev: Option<f64> = None;
    for s in 0..=nwrap {
        let th = TAU * (s % nwrap) as f64 / nwrap as f64;
        let (x, y) = (core_x + r_ring * th.cos(), core_y + r_ring * th.sin());
        let ph = sample(im, x, y).atan2(sample(re, x, y));
        if let Some(p) = prev {
            let mut d = ph - p;
            while d > std::f64::consts::PI {
                d -= TAU;
            }
            while d <= -std::f64::consts::PI {
                d += TAU;
            }
            total += d;
        }
        prev = Some(ph);
    }
    let lines = format!(
        "[{label}] located core/peak at ({cx:.2}, {cy:.2}) mm vs intended ({tx:.1}, {ty:.1}) mm -> error {err:.2} mm\n\
         [{label}] amplitude at located point {ac:.1} Pa; at intended target {at:.1} Pa; azimuthal-mean ring max {ar:.1} Pa at r = {rr:.2} mm; global plane max {ag:.1} Pa\n\
         [{label}] null/peak depth vs ring: {depth:.1} dB; phase wrap at ring radius: {wrap:+.4} * 2pi",
        label = cs.label,
        cx = core_x * 1e3,
        cy = core_y * 1e3,
        tx = cs.target_mm.0,
        ty = cs.target_mm.1,
        err = err_mm,
        ac = a_core,
        at = a_target,
        ar = a_ring,
        rr = r_ring * 1e3,
        ag = a_global,
        depth = 20.0 * (a_core / a_ring).log10(),
        wrap = total / TAU,
    );
    println!("{lines}");
    lines
}

fn run(cs: &Case, bench_only: bool, out_dir: &str) {
    let grid = Grid::new(NX, NY, NZ, DX, DX, DX).expect("grid");
    let med = HomogeneousMedium::new(RHO_W, C_W, 0.0, 0.0, &grid);
    let medium: &dyn Medium = &med;
    let source = build_source(cs);
    let config = PSTDConfig {
        dt: DT,
        nt: NT + 1,
        boundary: BoundaryConfig::CPML(CPMLConfig {
            thickness: PML,
            per_dimension: PerDimensionPML::uniform(PML),
            ..CPMLConfig::default()
        }),
        kspace_method: KSpaceMethod::KSpaceFirstOrder,
        absorption_mode: AbsorptionMode::Lossless,
        ..PSTDConfig::default()
    };
    let t0 = Instant::now();
    let mut solver = PSTDSolver::new(config, grid, medium, source).expect("solver");
    println!(
        "setup: grid {}x{}x{} ({} pts), dx = {} mm, dt = {:.1e} s, nt = {}, solver built in {:.1}s",
        NX,
        NY,
        NZ,
        NX * NY * NZ,
        DX * 1e3,
        DT,
        NT,
        t0.elapsed().as_secs_f64()
    );

    let steps = if bench_only { 40 } else { NT };
    let mut re_foc = vec![0.0_f64; NX * NY];
    let mut im_foc = vec![0.0_f64; NX * NY];
    // Split-window copies for the steadiness check (first/second half).
    let mut re_h1 = vec![0.0_f64; NX * NY];
    let mut im_h1 = vec![0.0_f64; NX * NY];
    let mut n_acc = 0usize;
    let t_run = Instant::now();
    for n in 0..steps {
        solver.step_forward().expect("step");
        let t = (n + 1) as f64 * DT;
        if !bench_only && t >= T_END - DFT_WINDOW {
            n_acc += 1;
            let first_half = t < T_END - DFT_WINDOW / 2.0;
            let (c, s) = ((OMEGA * t).cos(), (OMEGA * t).sin());
            for j in 0..NY {
                for i in 0..NX {
                    let idx = j * NX + i;
                    let p = solver.fields.p[[i, j, K_FOC]];
                    re_foc[idx] += p * c;
                    im_foc[idx] -= p * s;
                    if first_half {
                        re_h1[idx] += p * c;
                        im_h1[idx] -= p * s;
                    }
                }
            }
        }
        if n % 100 == 99 {
            println!(
                "progress: step {}/{} ({:.0}s elapsed)",
                n + 1,
                steps,
                t_run.elapsed().as_secs_f64()
            );
        }
    }
    let wall = t_run.elapsed().as_secs_f64();
    let rss_mb = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<f64>().ok())
        })
        .map(|kb| kb / 1024.0)
        .unwrap_or(-1.0);
    println!(
        "run: {} steps in {:.1}s ({:.3}s/step), DFT samples {}, peak RSS {:.0} MB",
        steps,
        wall,
        wall / steps as f64,
        n_acc,
        rss_mb
    );
    if bench_only {
        return;
    }
    let scale = 2.0 / n_acc as f64;
    for v in re_foc.iter_mut().chain(im_foc.iter_mut()) {
        *v *= scale;
    }
    // Steadiness: compare half-window phasors (each scaled to the same
    // amplitude convention) over the disc r <= 6 mm around the target.
    let n_h1 = (n_acc / 2) as f64;
    let n_h2 = (n_acc - n_acc / 2) as f64;
    let (tx, ty) = (cs.target_mm.0 * 1e-3, cs.target_mm.1 * 1e-3);
    let (mut num, mut den, mut cnt) = (0.0_f64, 0.0_f64, 0usize);
    for j in 0..NY {
        for i in 0..NX {
            let x = (i as f64 - ICX as f64) * DX;
            let y = (j as f64 - ICY as f64) * DX;
            if (x - tx).powi(2) + (y - ty).powi(2) > (6.0e-3_f64).powi(2) {
                continue;
            }
            let idx = j * NX + i;
            let (p1r, p1i) = (re_h1[idx] * 2.0 / n_h1, im_h1[idx] * 2.0 / n_h1);
            let (p2r, p2i) = (
                (re_foc[idx] / scale - re_h1[idx]) * 2.0 / n_h2,
                (im_foc[idx] / scale - im_h1[idx]) * 2.0 / n_h2,
            );
            num += (p2r - p1r).hypot(p2i - p1i);
            den += p1r.hypot(p1i);
            cnt += 1;
        }
    }
    let steady = format!(
        "steadiness: mean |P_half2 - P_half1| / mean |P| = {:.4} over {} focal-plane points within 6 mm of target",
        num / den.max(1e-30),
        cnt
    );
    println!("{steady}");
    let results = format!("{}\n{}", analyse(&re_foc, &im_foc, cs), steady);

    std::fs::create_dir_all(out_dir).expect("out dir");
    let mut csv = String::from("x_mm,y_mm,amp_pa,phase_deg\n");
    for j in 0..NY {
        for i in 0..NX {
            let idx = j * NX + i;
            let a = re_foc[idx].hypot(im_foc[idx]);
            let ph = im_foc[idx].atan2(re_foc[idx]).to_degrees();
            csv.push_str(&format!(
                "{:.3},{:.3},{:.3},{:.2}\n",
                (i as f64 - ICX as f64) * DX * 1e3,
                (j as f64 - ICY as f64) * DX * 1e3,
                a,
                ph
            ));
        }
    }
    std::fs::write(format!("{out_dir}/plane_focal.csv"), csv).expect("plane csv");
    std::fs::write(
        format!("{out_dir}/meta.txt"),
        format!(
            "case={} m={} target_mm={:?} grid={}x{}x{} dx_mm={} dt_s={:e} nt={} dft_samples={} c_water={} rho_water={} f0={} wall_s={:.1} rss_mb={:.0}\n{}\n",
            cs.label, cs.m, cs.target_mm, NX, NY, NZ, DX * 1e3, DT, steps, n_acc, C_W, RHO_W, F0,
            wall, rss_mb, results
        ),
    )
    .expect("meta");
    println!("outputs in {out_dir}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("bench") => run(&case("B"), true, ""),
        Some("run") => run(&case("B"), false, &args[2]),
        other => panic!("unknown mode {other:?} (bench|run <out_dir>)"),
    }
}
