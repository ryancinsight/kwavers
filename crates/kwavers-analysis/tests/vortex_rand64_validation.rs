//! RAND64 array-case validation for the azimuthal vortex measurement in
//! [`super::vortex`] (`kwavers_analysis::vortex`).
//!
//! The synthetic fixtures in `vortex::tests` verify the analysis
//! calculation only. This test scores two real array syntheses from the
//! sparse spherical-harmonic vortex parity study (Dec 21, 2026;
//! `Sparse_SH_Vortex_Parity_2026-12-21.md` in the acoustic-vortex goal
//! workspace) on the study's own 64-element random planar array:
//!
//! - the direct phase law `phi_e = k R_e + l theta_e` (l = 1), and
//! - the F2 coefficient-domain ISTA synthesis (the paper frame of Liu,
//!   Liu & Su, Acoust. Phys. 72, 709-720 (2026)).
//!
//! Provenance of the fixture: element sites and drives are the study's
//! exported CSVs (`drives_rand64_law_l1.csv`,
//! `drives_rand64_f2ista_l1.csv` in `~/workspace/kwavers-work/
//! sparse-sh-vortex/`), i.e. the exact inputs the study's kwavers PSTD
//! runs consumed. Sites are lattice indices `(a, b)` with element
//! positions `(1.5 a, 1.5 b, 0)` mm, drawn without replacement from the
//! `a^2 + b^2 <= 64` disc sites with seed 20261221. Drives are
//! `(amplitude, phase)` pairs rounded to six decimals by the export;
//! the F2 drives are normalized to unit maximum amplitude. The field is
//! the study's analytic monopole propagator
//! `p(r) = sum_n w_n exp(-i k R_n) / (4 pi R_n)` at f = 1 MHz in water
//! (c = 1500 m/s), focal plane z = 30 mm — the same forward model the
//! study's frequency-domain scorer used, so no propagator difference
//! enters the comparison.
//!
//! Two scorers run on each field:
//!
//! 1. A port of the study's own scorer (located core, azimuthal-mean
//!    radial profile, ring at the profile maximum, purity
//!    `|c_l|^2 / sum_{|m| <= 10} |c_m|^2` from the ring phasor's Fourier
//!    spectrum). It must reproduce the study's published values
//!    (law 0.9614, F2-ISTA 0.2416); this validates the fixture and the
//!    propagator port, not the library.
//! 2. The library measurement (`VortexWorkspace::analyze`), twice: on
//!    the single located ring, and annulus-integrated over midpoint
//!    rings `r_j = (j + 1/2) * 0.1 mm`, `j = 0..40`. The library
//!    definition differs from the study's in two stated ways: the
//!    denominator sums **all** Fourier bins (the study truncates to
//!    `|m| <= 10`), and the integrated form area-weights every annulus
//!    instead of reading the peak ring alone. The library values are
//!    therefore pinned at what the library definition actually returns
//!    on these fields — the definition is not adjusted to chase the
//!    study numbers. Measured outcome: on the single located ring the
//!    library and study purities agree to four decimals on both cases
//!    (the ring spectra are concentrated in `|m| <= 10`, so the wider
//!    denominator changes nothing at that precision); the
//!    annulus-integrated purities differ materially (law 0.8950,
//!    F2-ISTA 0.2564) because the integration also counts the sub-ring
//!    radii, where the modal content is not yet the focal ring's. The
//!    ring purity is the figure comparable to the FAV-CS target.

use kwavers_analysis::vortex::VortexWorkspace;
use kwavers_math::fft::Complex64;
use std::f64::consts::{PI, TAU};

const C0: f64 = 1500.0;
const F0: f64 = 1.0e6;
const K: f64 = TAU * F0 / C0;
const TARGET_Z: f64 = 30.0e-3;
const SITE_STEP: f64 = 1.5e-3;
const ANGLES: usize = 720;
const CHARGE: isize = 1;
/// FAV-CS focal-plane mode-purity target (Frontiers in Physics 2026),
/// the vortex goal's validation threshold.
const FAV_CS_TARGET: f64 = 0.9125;

// RAND64 sites (a, b): element position (1.5a, 1.5b, 0) mm.
#[path = "vortex_rand64_validation/fixture.rs"]
mod fixture;

use fixture::{F2_ISTA, LAW, SITES};

fn elements() -> Vec<[f64; 3]> {
    SITES
        .iter()
        .map(|&(a, b)| [SITE_STEP * f64::from(a), SITE_STEP * f64::from(b), 0.0])
        .collect()
}

fn drives(table: &[(f64, f64); 64]) -> Vec<Complex64> {
    table
        .iter()
        .map(|&(amp, phase)| Complex64::from_polar(amp, phase))
        .collect()
}

/// The study's analytic monopole propagator, audit phasor convention.
fn field(elems: &[[f64; 3]], w: &[Complex64], x: f64, y: f64) -> Complex64 {
    let mut acc = Complex64::default();
    for (e, &wn) in elems.iter().zip(w) {
        let dx = x - e[0];
        let dy = y - e[1];
        let dz = TARGET_Z - e[2];
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        acc += wn * Complex64::from_polar(1.0 / (4.0 * PI * r), -K * r);
    }
    acc
}

fn ring_phasor(elems: &[[f64; 3]], w: &[Complex64], core: [f64; 2], radius: f64) -> Vec<Complex64> {
    (0..ANGLES)
        .map(|i| {
            let th = TAU * i as f64 / ANGLES as f64;
            field(
                elems,
                w,
                core[0] + radius * th.cos(),
                core[1] + radius * th.sin(),
            )
        })
        .collect()
}

/// The parity study's own scorer, ported from `synthesize.py`
/// (`score_field`): located core, azimuthal-mean profile, ring purity
/// with the `|m| <= 10` denominator.
struct StudyScore {
    purity: f64,
    winding: f64,
    ring_r: f64,
    core: [f64; 2],
    null_depth_db: f64,
}

fn study_score(elems: &[[f64; 3]], w: &[Complex64]) -> StudyScore {
    // Located core: minimum amplitude within 3 mm of the target on the
    // study's 0.1 mm focal-plane grid.
    let mut best = f64::INFINITY;
    let mut core = [0.0, 0.0];
    let mut a_core = 0.0;
    for iy in 0..=160 {
        let y = -8.0e-3 + f64::from(iy) * 0.1e-3;
        for ix in 0..=160 {
            let x = -8.0e-3 + f64::from(ix) * 0.1e-3;
            if x * x + y * y <= (3.0e-3) * (3.0e-3) {
                let a = field(elems, w, x, y).norm();
                if a < best {
                    best = a;
                    core = [x, y];
                    a_core = a;
                }
            }
        }
    }
    // Azimuthal-mean radial profile about the located core.
    let radii: Vec<f64> = (0..=72).map(|i| 0.4e-3 + f64::from(i) * 0.05e-3).collect();
    let mut peak = 0.0;
    let mut ring_r = radii[0];
    let mut a_ring = 0.0;
    for &r in &radii {
        let mean = ring_phasor(elems, w, core, r)
            .iter()
            .map(|z| z.norm())
            .sum::<f64>()
            / ANGLES as f64;
        if mean > peak {
            peak = mean;
            ring_r = r;
            a_ring = mean;
        }
    }
    let pring = ring_phasor(elems, w, core, ring_r);
    // Winding from summed wrapped phase increments.
    let mut winding = 0.0;
    for i in 0..ANGLES {
        let prev = pring[(i + ANGLES - 1) % ANGLES];
        winding += (pring[i] * prev.conj()).arg();
    }
    winding /= TAU;
    // Ring spectrum by direct DFT; purity against the |m| <= 10 band.
    let mut total = 0.0;
    let mut target = 0.0;
    for m in -10isize..=10 {
        let mut c = Complex64::default();
        for (i, &z) in pring.iter().enumerate() {
            c += z * Complex64::from_polar(1.0, -m as f64 * TAU * i as f64 / ANGLES as f64);
        }
        total += c.norm_sqr();
        if m == CHARGE {
            target = c.norm_sqr();
        }
    }
    StudyScore {
        purity: target / total,
        winding,
        ring_r,
        core,
        null_depth_db: 20.0 * (a_core / a_ring).log10(),
    }
}

/// The library measurement on one ring and on the annulus set.
struct LibraryScore {
    ring_purity: f64,
    ring_null_depth_db: f64,
    ring_winding: f64,
    annulus_purity: f64,
    annulus_null_depth_db: f64,
    annulus_winding: f64,
    peak_ring_radius: f64,
}

fn library_score(elems: &[[f64; 3]], w: &[Complex64], study: &StudyScore) -> LibraryScore {
    let core_z = field(elems, w, study.core[0], study.core[1]);
    let mut ws = VortexWorkspace::new(ANGLES).unwrap();
    let ring = ring_phasor(elems, w, study.core, study.ring_r);
    let single = ws.analyze(&ring, core_z, CHARGE).unwrap();
    let ring_score = (single.purity, single.null_depth_db, single.winding.unwrap());
    let mut rings = Vec::with_capacity(40 * ANGLES);
    for j in 0..40 {
        let r = (f64::from(j) + 0.5) * 0.1e-3;
        rings.extend(ring_phasor(elems, w, study.core, r));
    }
    let annulus = ws.analyze(&rings, core_z, CHARGE).unwrap();
    LibraryScore {
        ring_purity: ring_score.0,
        ring_null_depth_db: ring_score.1,
        ring_winding: ring_score.2,
        annulus_purity: annulus.purity,
        annulus_null_depth_db: annulus.null_depth_db,
        annulus_winding: annulus.winding.unwrap(),
        peak_ring_radius: (f64::from(annulus.peak_ring as u32) + 0.5) * 0.1e-3,
    }
}

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: got {actual}, expected {expected} +/- {tol}"
    );
}

// The measured values are the validation record; they are printed
// for `--nocapture` runs.
#[allow(clippy::print_stdout)]
#[test]
fn rand64_phase_law_reproduces_the_study_case() {
    let elems = elements();
    let w = drives(&LAW);
    let study = study_score(&elems, &w);
    // Study reference values (analytic scorer, full-precision drives):
    // purity 0.9614, winding +1, ring 1.60 mm, null -25.1 dB. The
    // six-decimal drive export and the study's own PSTD cross-check
    // (0.964) put the honest band at +/-0.01 on purity.
    assert_close(study.purity, 0.9614, 0.01, "study-scorer law purity");
    assert_close(study.winding, 1.0, 0.01, "study-scorer law winding");
    assert_close(study.ring_r, 1.60e-3, 0.06e-3, "study-scorer law ring");
    println!(
        "law: study scorer purity {:.4} (null {:.2} dB, winding {:.4}, ring {:.2} mm)",
        study.purity,
        study.null_depth_db,
        study.winding,
        study.ring_r * 1e3,
    );
    let lib = library_score(&elems, &w, &study);
    println!(
        "law: library ring purity {:.4} (null {:.2} dB, winding {:.4}); \
         annulus purity {:.4} (null {:.2} dB, winding {:.4}, peak ring {:.2} mm)",
        lib.ring_purity,
        lib.ring_null_depth_db,
        lib.ring_winding,
        lib.annulus_purity,
        lib.annulus_null_depth_db,
        lib.annulus_winding,
        lib.peak_ring_radius * 1e3,
    );
    assert_close(lib.ring_winding, 1.0, 0.01, "library law ring winding");
    // Library pins, measured on this field (see the module docs for
    // why the ring value coincides with the study's and the annulus
    // value does not): ring purity equals the study value to four
    // decimals; the annulus-integrated purity is 0.8950.
    assert_close(lib.ring_purity, 0.9614, 0.005, "library law ring purity");
    assert_close(
        lib.ring_null_depth_db,
        study.null_depth_db,
        0.15,
        "library law ring null vs study",
    );
    assert_close(
        lib.annulus_purity,
        0.8950,
        0.005,
        "library law annulus purity",
    );
    assert_close(
        lib.annulus_winding,
        1.0,
        0.01,
        "library law annulus winding",
    );
    assert_close(
        lib.peak_ring_radius,
        1.55e-3,
        0.11e-3,
        "library law peak ring radius",
    );
    // FAV-CS scoring: the phase law clears the 91.25% target under the
    // library measurement on its peak ring.
    assert!(
        lib.ring_purity > FAV_CS_TARGET,
        "law ring purity {} should clear the FAV-CS target {FAV_CS_TARGET}",
        lib.ring_purity
    );
}

#[allow(clippy::print_stdout)]
#[test]
fn rand64_f2_ista_reproduces_the_study_case() {
    let elems = elements();
    let w = drives(&F2_ISTA);
    let study = study_score(&elems, &w);
    // Study reference values: purity 0.2416, winding 0 (the located
    // core is a speckle null 1.91 mm off target; no vortex at target).
    assert_close(study.purity, 0.2416, 0.01, "study-scorer F2 purity");
    assert_close(study.winding, 0.0, 0.01, "study-scorer F2 winding");
    println!(
        "f2: study scorer purity {:.4} (null {:.2} dB, winding {:.4}, ring {:.2} mm)",
        study.purity,
        study.null_depth_db,
        study.winding,
        study.ring_r * 1e3,
    );
    let lib = library_score(&elems, &w, &study);
    println!(
        "f2: library ring purity {:.4} (null {:.2} dB, winding {:.4}); \
         annulus purity {:.4} (null {:.2} dB, winding {:.4}, peak ring {:.2} mm)",
        lib.ring_purity,
        lib.ring_null_depth_db,
        lib.ring_winding,
        lib.annulus_purity,
        lib.annulus_null_depth_db,
        lib.annulus_winding,
        lib.peak_ring_radius * 1e3,
    );
    // Library pins, measured on this field: ring purity equals the
    // study value to four decimals; the annulus-integrated purity is
    // 0.2564 and its peak ring sits at the profile boundary (3.95 mm),
    // as in the study.
    assert_close(lib.ring_purity, 0.2416, 0.005, "library F2 ring purity");
    assert_close(lib.ring_winding, 0.0, 0.01, "library F2 ring winding");
    assert_close(
        lib.ring_null_depth_db,
        study.null_depth_db,
        0.15,
        "library F2 ring null vs study",
    );
    assert_close(
        lib.annulus_purity,
        0.2564,
        0.005,
        "library F2 annulus purity",
    );
    assert_close(lib.annulus_winding, 0.0, 0.01, "library F2 annulus winding");
    // FAV-CS scoring: the sparse SH synthesis falls far short of the
    // 91.25% target under the library measurement, as it did under the
    // study's scorer.
    assert!(
        lib.ring_purity < FAV_CS_TARGET,
        "F2 ring purity {} should fall short of the FAV-CS target {FAV_CS_TARGET}",
        lib.ring_purity
    );
}
