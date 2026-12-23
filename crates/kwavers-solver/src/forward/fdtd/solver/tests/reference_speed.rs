//! One reference sound speed for every acoustic solver (#1865).
//!
//! FDTD (stencil and κ-corrected spectral) and PSTD (the CPU solver, whose
//! `c_ref` the axisymmetric context also takes) read `c_ref` from
//! `kwavers_math::fft::kspace_reference_speed`: the maximum of the sampled
//! `c0`, k-Wave's default (`kspaceFirstOrder*`: `c_ref = max(c0(:))`).

use crate::forward::fdtd::config::{FdtdConfig, KSpaceCorrectionMode};
use crate::forward::fdtd::kspace_correction::KSpaceFdtdOperators;
use crate::forward::fdtd::solver::FdtdSolver;
use crate::forward::pstd::config::{BoundaryConfig, PSTDConfig};
use crate::forward::pstd::PSTDSolver;
use kwavers_grid::Grid;
use kwavers_medium::heterogeneous::HeterogeneousMedium;
use kwavers_source::GridSource;

const N: usize = 8;
const DX: f64 = 1.0e-3;
const DT: f64 = 5.0e-8;

/// Three speeds, the fastest in one corner cell: the mean (≈ 1531 m/s) and
/// the maximum (3100 m/s) are far apart.
fn layered_medium() -> HeterogeneousMedium {
    let mut medium = HeterogeneousMedium::new(N, N, N, false);
    medium.density.fill(1000.0);
    for i in 0..N {
        for j in 0..N {
            for k in 0..N {
                medium.sound_speed[[i, j, k]] = if i < N / 2 { 1480.0 } else { 1540.0 };
            }
        }
    }
    medium.sound_speed[[N - 1, N - 1, N - 1]] = 3100.0;
    medium
}

fn fdtd(medium: &HeterogeneousMedium, mode: KSpaceCorrectionMode) -> FdtdSolver {
    let grid = Grid::new(N, N, N, DX, DX, DX).unwrap();
    let config = FdtdConfig {
        spatial_order: 2,
        staggered_grid: true,
        kspace_correction: mode,
        dt: DT,
        nt: 4,
        ..Default::default()
    };
    FdtdSolver::new(config, &grid, medium, GridSource::new_empty()).unwrap()
}

fn pstd(medium: &HeterogeneousMedium) -> kwavers_core::error::KwaversResult<PSTDSolver> {
    let grid = Grid::new(N, N, N, DX, DX, DX).unwrap();
    let config = PSTDConfig {
        dt: DT,
        nt: 4,
        boundary: BoundaryConfig::None,
        ..Default::default()
    };
    PSTDSolver::new(config, grid, medium, GridSource::new_empty())
}

/// **Regression (#1865): FDTD and PSTD take the same `c_ref`.**
///
/// FDTD's spectral κ used the mean of `c0` while PSTD used the maximum, so
/// the two solvers on one medium had different dispersion and step bounds.
#[test]
fn fdtd_and_pstd_share_the_maximum_reference_speed() {
    let medium = layered_medium();
    let c_max = 3100.0;
    let pstd = pstd(&medium).unwrap();
    assert_eq!(pstd.c_ref, c_max);
    for mode in [KSpaceCorrectionMode::None, KSpaceCorrectionMode::Spectral] {
        let label = format!("{mode:?}");
        let fdtd = fdtd(&medium, mode);
        assert_eq!(fdtd.reference_sound_speed(), pstd.c_ref, "{label}");
    }
    // The spectral κ is the one built on PSTD's c_ref, not on the mean.
    let spectral = fdtd(&medium, KSpaceCorrectionMode::Spectral);
    let expected = KSpaceFdtdOperators::new(N, N, N, DX, DX, DX, pstd.c_ref, DT);
    let kappa = &spectral.kspace_ops.as_ref().unwrap().kappa;
    assert!(
        kappa.iter().eq(expected.kappa.iter()),
        "FDTD κ differs from PSTD's c_ref"
    );
    let shared = kwavers_medium::reference_sound_speed(&medium, &pstd.grid).unwrap();
    assert_eq!(shared, c_max);
}

/// Both solvers refuse a cell the shared fold refuses: an infinite speed
/// reaches the sampled `c0` (the heterogeneous medium clamps only from
/// below).
#[test]
fn fdtd_and_pstd_refuse_the_same_non_finite_speed() {
    let mut medium = layered_medium();
    medium.sound_speed[[1, 2, 3]] = f64::INFINITY;
    assert!(pstd(&medium).is_err());
    let grid = Grid::new(N, N, N, DX, DX, DX).unwrap();
    for mode in [KSpaceCorrectionMode::None, KSpaceCorrectionMode::Spectral] {
        let label = format!("{mode:?}");
        let config = FdtdConfig {
            kspace_correction: mode,
            dt: DT,
            nt: 4,
            ..Default::default()
        };
        let Err(err) = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty()) else {
            panic!("{label}: an infinite sound speed must be refused");
        };
        assert!(err.to_string().contains("finite"), "{label}: {err}");
    }
}

/// **Regression (#1865): a NaN density is refused, not run as 1 kg/m³.**
///
/// The heterogeneous medium floored every density with `max(1.0)`, which
/// turns a NaN into 1 kg/m³, and both solvers ran it. The density now goes
/// through the same construction check as the sound speed.
#[test]
fn fdtd_and_pstd_refuse_a_non_physical_density() {
    let grid = Grid::new(N, N, N, DX, DX, DX).unwrap();
    for bad in [f64::NAN, f64::INFINITY, 0.0, -1000.0] {
        let mut medium = layered_medium();
        medium.density[[3, 2, 1]] = bad;
        let Err(err) = pstd(&medium) else {
            panic!("PSTD: density {bad} must be refused");
        };
        assert!(err.to_string().contains("density"), "PSTD {bad}: {err}");
        for mode in [KSpaceCorrectionMode::None, KSpaceCorrectionMode::Spectral] {
            let label = format!("{mode:?}");
            let config = FdtdConfig {
                kspace_correction: mode,
                dt: DT,
                nt: 4,
                ..Default::default()
            };
            let Err(err) = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty()) else {
                panic!("FDTD {label}: density {bad} must be refused");
            };
            assert!(err.to_string().contains("density"), "FDTD {bad}: {err}");
        }
    }
}

/// Each reference-speed policy (k-Wave `medium.sound_speed_ref`) gives FDTD
/// and PSTD one `c_ref` and one κ, while the gate's `c_max` stays the
/// sampled maximum (#1865).
#[test]
fn fdtd_and_pstd_share_each_reference_policy() {
    use kwavers_math::fft::ReferenceSoundSpeed;

    let medium = layered_medium();
    let grid = Grid::new(N, N, N, DX, DX, DX).unwrap();
    // 256 cells at 1480, 255 at 1540 and one at 3100: 774 680 / 512.
    let mean = 1_513.046_875;
    for (policy, expected) in [
        (ReferenceSoundSpeed::Min, 1480.0),
        (ReferenceSoundSpeed::Mean, mean),
        (ReferenceSoundSpeed::Max, 3100.0),
        (ReferenceSoundSpeed::Value(2000.0), 2000.0),
    ] {
        let label = format!("{policy:?}");
        let pstd = PSTDSolver::new(
            PSTDConfig {
                dt: DT,
                nt: 4,
                boundary: BoundaryConfig::None,
                reference_sound_speed: policy,
                ..Default::default()
            },
            grid.clone(),
            &medium,
            GridSource::new_empty(),
        )
        .unwrap();
        let config = FdtdConfig {
            spatial_order: 2,
            kspace_correction: KSpaceCorrectionMode::Spectral,
            reference_sound_speed: policy,
            dt: DT,
            nt: 4,
            ..Default::default()
        };
        let fdtd = FdtdSolver::new(config, &grid, &medium, GridSource::new_empty()).unwrap();
        assert_eq!(pstd.c_ref, expected, "{label}");
        assert_eq!(fdtd.reference_sound_speed(), expected, "{label}");
        assert_eq!(fdtd.max_sound_speed(), 3100.0, "{label}");
        let built = KSpaceFdtdOperators::new(N, N, N, DX, DX, DX, expected, DT);
        let kappa = &fdtd.kspace_ops.as_ref().unwrap().kappa;
        assert!(kappa.iter().eq(built.kappa.iter()), "{label}: κ");
    }
}

/// FDTD's spectral gate takes the bound of the `c_ref` the policy selects:
/// k-Wave `checkStability.m`, `2/(c_ref·k_max)·asin(c_ref/c_max)`, here with
/// `c_ref = min(c0) = 1480` and `k_max = √3·π/dx` on the even `N³` grid.
#[test]
fn fdtd_gate_bounds_the_step_on_the_selected_reference_speed() {
    use kwavers_math::fft::ReferenceSoundSpeed;

    let medium = layered_medium();
    let grid = Grid::new(N, N, N, DX, DX, DX).unwrap();
    let k_max = 3.0_f64.sqrt() * std::f64::consts::PI / DX;
    let bound = 2.0 / (1480.0 * k_max) * (1480.0_f64 / 3100.0).asin();
    let build = |dt: f64, policy| {
        let config = FdtdConfig {
            spatial_order: 2,
            kspace_correction: KSpaceCorrectionMode::Spectral,
            reference_sound_speed: policy,
            dt,
            nt: 4,
            ..Default::default()
        };
        FdtdSolver::new(config, &grid, &medium, GridSource::new_empty())
    };
    let Err(err) = build(1.01 * bound, ReferenceSoundSpeed::Min) else {
        panic!("1.01x the c_ref = min(c0) bound must be refused");
    };
    assert!(err.to_string().contains("stability limit"), "{err}");
    assert!(build(0.99 * bound, ReferenceSoundSpeed::Min).is_ok());
    // κ on c_max admits the same step.
    assert!(build(1.01 * bound, ReferenceSoundSpeed::Max).is_ok());
}
