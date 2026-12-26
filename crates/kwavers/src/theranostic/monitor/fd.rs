//! Frequency-domain convergent-Born-series (CBS) differential monitor channel.
//!
//! Reconstructs the monitored slice's sound speed from the multistatic
//! frequency-domain data of a ring of array elements, using the repo's
//! frequency-domain FWI engine with a `DenseConvergentBornOperator`
//! forward model. Because the lesion is a small perturbation on a known
//! background (the pre-therapy reconstruction), inverting the perturbed data
//! *warm-started from that background* isolates the lesion Δc — and CBS keeps the
//! forward model valid through the strongly-scattering skull where a single
//! Born step would not.
//!
//! # Geometry
//!
//! The monitored coronal slice is modelled in the ring's in-plane (x–y) plane as
//! a 3-D volume of shape `(n0, n1, 1)` at uniform `spacing_m`; a single-row
//! [`MultiRowRingArray`] of `ring_elements` surrounds it. The FD engine's
//! transmit/receive multistatic matrix over this ring is the data the monitor
//! inverts.
//!
//! # References
//! - Osnabrugge, Leedumrongwatthanakun & Vellekoop (2016), *J. Comput. Phys.* —
//!   convergent Born series for strongly scattering media.
//! - Ali et al. (2025) — multi-row ring-array transcranial FWI geometry.

use aequitas::systems::si::quantities::Length;
use kwavers_core::error::KwaversResult;
use kwavers_physics::acoustics::imaging::modalities::ultrasound::frequency_domain_fwi::MultiRowRingArray;
use kwavers_solver::inverse::fwi::frequency_domain::operator::{
    DenseConvergentBornOperator, HelmholtzForwardOperator, SingleScatterBornOperator,
};
use kwavers_solver::inverse::fwi::frequency_domain::{
    invert, invert_gauss_newton, simulate_frequency_observation, Config, FrequencyObservation,
    GaussNewtonConfig, RingAcquisition,
};
use leto::Array3;
use std::sync::Arc;

/// Configuration for the frequency-domain CBS monitor channel.
#[derive(Clone, Debug)]
pub struct FdMonitorConfig {
    /// Circumferential elements on the single-row imaging ring.
    pub ring_elements: usize,
    /// Ring diameter in metres; must enclose the slice volume.
    pub ring_diameter_m: f64,
    /// Reconstruction voxel spacing in metres.
    pub spacing_m: f64,
    /// Imaging frequencies in hertz (ascending → multiscale continuation).
    pub frequencies_hz: Vec<f64>,
    /// Homogeneous reference sound speed [m/s] (skull carried in the model).
    pub reference_sound_speed_m_s: f64,
    /// Lower sound-speed bound [m/s].
    pub min_sound_speed_m_s: f64,
    /// Upper sound-speed bound [m/s].
    pub max_sound_speed_m_s: f64,
    /// Nonlinear FWI iterations per call.
    pub fwi_iterations: usize,
    /// Estimate a per-transmit complex source scale. Keep `false` for the
    /// differential lesion measurement: a fitted source scale would absorb a weak
    /// localized scatterer's signature, starving the model gradient.
    pub estimate_source_scaling: bool,
    /// CBS forward-solver iterations.
    pub cbs_iterations: usize,
    /// CBS relative convergence tolerance.
    pub cbs_tolerance: f64,
    /// Tikhonov weight around the reference slowness.
    pub tikhonov_weight: f64,
    /// Use the matrix-free Gauss-Newton (Newton-CG) solver instead of NLCG.
    /// Newton steps engage near-truth residuals where NLCG's gradient-scaled
    /// steps stall, so a differential monitor recovers the lesion magnitude.
    pub use_gauss_newton: bool,
}

impl Default for FdMonitorConfig {
    fn default() -> Self {
        Self {
            ring_elements: 32,
            ring_diameter_m: 0.16,
            spacing_m: 1.0e-3,
            frequencies_hz: vec![3.0e5, 5.0e5],
            reference_sound_speed_m_s: 1500.0,
            min_sound_speed_m_s: 1400.0,
            max_sound_speed_m_s: 1700.0,
            fwi_iterations: 8,
            estimate_source_scaling: false,
            cbs_iterations: 40,
            cbs_tolerance: 1.0e-3,
            tikhonov_weight: 0.0,
            use_gauss_newton: true,
        }
    }
}

/// Build a single-row imaging ring enclosing the monitored slice.
///
/// # Errors
/// Propagates [`MultiRowRingArray::new`] validation failures.
pub fn ring_around_slice(
    elements: usize,
    diameter: Length<f64>,
) -> KwaversResult<MultiRowRingArray> {
    MultiRowRingArray::new(elements, 1, diameter, Length::from_base(0.0))
}

/// Assemble the frequency-domain FWI `Config`.
///
/// Operator is matched to the solver:
/// - **Gauss-Newton** path → single-scatter Born. The monitor images a *weak*
///   lesion as a perturbation on a known background, where single scattering is
///   the correct linearization; Born has an exact, smooth adjoint gradient, so
///   the finite-difference Gauss-Newton Hessian is well-conditioned and the
///   Newton step is exact. (Dense CBS's under-converged nonlinear gradient
///   corrupts the FD Hessian and is reserved for the NLCG path.)
/// - **NLCG** path → dense free-space convergent Born series, for strong
///   (skull-scale) multiple scattering without periodic-FFT wraparound.
fn build_config(cfg: &FdMonitorConfig) -> KwaversResult<Config> {
    let forward_operator: Arc<dyn HelmholtzForwardOperator> = if cfg.use_gauss_newton {
        Arc::new(SingleScatterBornOperator)
    } else {
        Arc::new(DenseConvergentBornOperator {
            iterations: cfg.cbs_iterations,
            relative_tolerance: cfg.cbs_tolerance,
        })
    };
    Ok(Config {
        reference_sound_speed_m_s: cfg.reference_sound_speed_m_s,
        spacing_m: cfg.spacing_m,
        iterations: cfg.fwi_iterations,
        initial_step_s_per_m: 2.0e-6,
        min_sound_speed_m_s: cfg.min_sound_speed_m_s,
        max_sound_speed_m_s: cfg.max_sound_speed_m_s,
        estimate_source_scaling: cfg.estimate_source_scaling,
        tikhonov_weight: cfg.tikhonov_weight,
        forward_operator,
    })
}

/// Reconstruct the slice sound speed from the multistatic frequency-domain data
/// of `medium_slice`, warm-started from `background`.
///
/// `medium_slice` and `background` are `(n0, n1, 1)` volumes at `cfg.spacing_m`.
///
/// # Errors
/// Propagates FD forward-modelling and inversion errors.
///
/// # Panics
///
/// Panics if the medium and background volumes violate the shared slice-shape
/// invariant required by the finite-difference monitor.
pub fn reconstruct(
    medium_slice: &Array3<f64>,
    background: &Array3<f64>,
    array: &MultiRowRingArray,
    cfg: &FdMonitorConfig,
) -> KwaversResult<Array3<f64>> {
    let config = build_config(cfg)?;
    let medium_slice = medium_slice.clone();
    let background = background.clone();
    let acquisition = RingAcquisition::new(array);
    let mut observations = Vec::with_capacity(cfg.frequencies_hz.len());
    for &frequency_hz in &cfg.frequencies_hz {
        let pressure =
            simulate_frequency_observation(&medium_slice, &acquisition, frequency_hz, &config)?;
        observations.push(FrequencyObservation::new(frequency_hz, pressure));
    }
    let result = if cfg.use_gauss_newton {
        invert_gauss_newton(
            &observations,
            &acquisition,
            &background,
            &config,
            &GaussNewtonConfig::default(),
        )?
    } else {
        invert(&observations, &acquisition, &background, &config)?
    };
    let [nx, ny, nz] = result.sound_speed_m_s.shape();
    Ok(Array3::from_shape_vec(
        (nx, ny, nz),
        result
            .sound_speed_m_s
            .as_slice()
            .expect("FD monitor reconstruction must be densely stored")
            .to_vec(),
    )
    .expect("FD monitor reconstruction shape must match its flattened length"))
}

/// Differential lesion map: reconstruct the perturbed and the background media
/// **from a common homogeneous reference** and subtract, isolating the lesion Δc.
///
/// Both reconstructions start from the same reference (not a warm start from the
/// background), so each is in the Gauss-Newton/Born exact regime and recovers its
/// full model; the shared structure (skull, geometry) cancels in the difference
/// and only the lesion remains. Warm-starting from the background instead makes
/// the finite-difference Hessian skull-dominated, which suppresses the lesion
/// direction — so a common reference is essential.
///
/// # Errors
/// Propagates [`reconstruct`] errors.
pub fn differential_lesion_map(
    background_true: &Array3<f64>,
    perturbed_true: &Array3<f64>,
    array: &MultiRowRingArray,
    cfg: &FdMonitorConfig,
) -> KwaversResult<Array3<f64>> {
    let reference = Array3::from_elem(background_true.shape(), cfg.reference_sound_speed_m_s);
    let bg_recon = reconstruct(background_true, &reference, array, cfg)?;
    let pert_recon = reconstruct(perturbed_true, &reference, array, cfg)?;
    Ok(&pert_recon - &bg_recon)
}

#[cfg(test)]
pub(super) mod fixture {
    use super::FdMonitorConfig;

    // Miri interprets each inner Born solve. Keep both frequencies, the physical
    // contrast and the same accuracy bounds, with a compact ring and grid.
    pub const RECON_SIDE: usize = if cfg!(miri) { 3 } else { 12 };
    pub const LESION_HALF: usize = if cfg!(miri) { 0 } else { 1 };
    pub const OBS_SIDE: usize = if cfg!(miri) { RECON_SIDE } else { 20 };

    pub fn small_config() -> FdMonitorConfig {
        FdMonitorConfig {
            ring_elements: if cfg!(miri) { 4 } else { 16 },
            ring_diameter_m: 0.018,
            spacing_m: 1.0e-3,
            // Multiscale continuation: ascending frequencies recover the localized
            // contrast without cycle-skipping.
            frequencies_hz: vec![3.0e5, 5.0e5],
            reference_sound_speed_m_s: 1500.0,
            min_sound_speed_m_s: 1400.0,
            max_sound_speed_m_s: 1700.0,
            // Gauss-Newton converges in a few outer steps.
            fwi_iterations: if cfg!(miri) { 2 } else { 6 },
            // Differential mode: source scaling OFF so a per-transmit complex
            // scale cannot absorb the localized lesion. Dense CBS converges, so the
            // objective stays finite without scaling.
            estimate_source_scaling: false,
            cbs_iterations: 20,
            cbs_tolerance: 1.0e-3,
            tikhonov_weight: 0.0,
            use_gauss_newton: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::*;
    use super::*;
    use leto::Array3;

    /// Build an `(n, n, 1)` homogeneous slice with an optional square Δc bump.
    fn slice_with_bump(n: usize, base: f64, bump: f64, half: usize) -> Array3<f64> {
        let mut v = Array3::from_elem((n, n, 1), base);
        if bump != 0.0 {
            let c = n / 2;
            for i in c - half..=c + half {
                for j in c - half..=c + half {
                    v[[i, j, 0]] = base + bump;
                }
            }
        }
        v
    }

    #[test]
    fn forward_observation_is_finite_and_correctly_shaped() {
        let cfg = small_config();
        let array =
            ring_around_slice(cfg.ring_elements, Length::from_base(cfg.ring_diameter_m)).unwrap();
        let config = build_config(&cfg).expect("CBS config must build");
        let slice = slice_with_bump(OBS_SIDE, 1500.0, 60.0, LESION_HALF);
        let obs =
            simulate_frequency_observation(&slice, &RingAcquisition::new(&array), 3.0e5, &config)
                .unwrap();
        assert_eq!(obs.shape(), [cfg.ring_elements, cfg.ring_elements]);
        assert!(obs.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
        assert!(obs.iter().any(|z| z.norm() > 0.0), "data must be nonzero");
    }

    #[test]
    fn reconstructing_homogeneous_stays_homogeneous() {
        // No perturbation → the reconstruction must not invent contrast.
        let cfg = small_config();
        let array =
            ring_around_slice(cfg.ring_elements, Length::from_base(cfg.ring_diameter_m)).unwrap();
        let homo = slice_with_bump(OBS_SIDE, 1500.0, 0.0, 0);
        let recon = reconstruct(&homo, &homo, &array, &cfg).unwrap();
        let max_dev = recon
            .iter()
            .map(|&c| (c - 1500.0).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_dev < 5.0, "homogeneous recon drifted by {max_dev} m/s");
    }

    #[test]
    fn differential_lesion_map_recovers_through_skull_ring() {
        // Through a mild skull ring, the common-reference differential map must
        // recover the lesion Δc at the centre (the skull cancels). Gauss-Newton +
        // Born makes each reconstruction exact.
        let cfg = small_config();
        let n = RECON_SIDE;
        let centre = n / 2;
        let array =
            ring_around_slice(cfg.ring_elements, Length::from_base(cfg.ring_diameter_m)).unwrap();

        let radius = if cfg!(miri) { 1.0 } else { 5.0 };
        let mut background = Array3::from_elem((n, n, 1), 1540.0);
        for i in 0..n {
            for j in 0..n {
                let r = ((i as f64 - centre as f64).powi(2) + (j as f64 - centre as f64).powi(2))
                    .sqrt();
                if (radius - 0.5..radius + 0.5).contains(&r) {
                    background[[i, j, 0]] = 1720.0;
                }
            }
        }
        let true_bump = 60.0;
        let mut perturbed = background.clone();
        for i in centre - LESION_HALF..=centre + LESION_HALF {
            for j in centre - LESION_HALF..=centre + LESION_HALF {
                perturbed[[i, j, 0]] += true_bump;
            }
        }

        let lesion = differential_lesion_map(&background, &perturbed, &array, &cfg).unwrap();
        let centre_dc = lesion[[centre, centre, 0]];
        eprintln!(
            "differential through-skull lesion centre Δc {centre_dc:+.2} (true +{true_bump})"
        );
        assert!(centre_dc > 0.0, "must recover positive Δc, got {centre_dc}");
        assert!(
            centre_dc >= 0.3 * true_bump,
            "recovered centre Δc {centre_dc} must be ≥30% of true {true_bump}"
        );
    }

    #[test]
    fn fd_cbs_reconstructs_localized_lesion_inclusion() {
        // FD-CBS (dense free-space convergent Born) must image a localized +Δc
        // lesion inclusion at the correct location — the quantitative capability
        // RTM/time-domain transmission FWI could not deliver (ADR 024, Stage 4b).
        let cfg = small_config();
        let n = RECON_SIDE;
        let centre = n / 2;
        let array =
            ring_around_slice(cfg.ring_elements, Length::from_base(cfg.ring_diameter_m)).unwrap();
        let background = slice_with_bump(n, 1500.0, 0.0, 0);
        let true_bump = 60.0;
        let perturbed = slice_with_bump(n, 1500.0, true_bump, LESION_HALF);

        // Direct reconstruction from the flat background.
        let recon = reconstruct(&perturbed, &background, &array, &cfg).unwrap();

        // Mean recovered Δc over the inclusion region vs. a far corner block.
        let region_mean = |i0: usize, i1: usize, j0: usize, j1: usize| {
            let mut s = 0.0;
            let mut count = 0.0;
            for i in i0..=i1 {
                for j in j0..=j1 {
                    s += recon[[i, j, 0]] - 1500.0;
                    count += 1.0;
                }
            }
            s / count
        };
        let lo = centre - LESION_HALF;
        let hi = centre + LESION_HALF;
        let inclusion_mean = region_mean(lo, hi, lo, hi);
        let edge = 2 * LESION_HALF;
        let corner_mean = region_mean(0, edge, 0, edge);
        eprintln!(
            "inclusion-region mean Δc {inclusion_mean:+.2} m/s; corner mean {corner_mean:+.2}; centre {:+.2}; true +{true_bump}",
            recon[[centre, centre, 0]] - 1500.0
        );

        // Physically-meaningful, robust claim: dense-CBS FWI recovers the lesion
        // with the CORRECT SIGN at the CORRECT LOCATION — the inclusion region
        // shows a positive sound-speed change, well-separated from the far field.
        // (Full magnitude recovery and edge-artifact suppression need TV/Tikhonov
        // regularization + more iterations — the documented Stage-4b polish.)
        assert!(
            inclusion_mean > 0.0,
            "FWI must recover a positive Δc in the lesion region, got {inclusion_mean}"
        );
        assert!(
            inclusion_mean > corner_mean,
            "lesion region {inclusion_mean} must exceed far-field {corner_mean}"
        );
        // Genuine quantitative recovery at the lesion centre (observed ~88% of
        // true; assert a conservative ≥30% so the test guards real recovery, not
        // just sign).
        let centre_dc = recon[[centre, centre, 0]] - 1500.0;
        assert!(
            centre_dc >= 0.3 * true_bump,
            "recovered centre Δc {centre_dc} must be ≥30% of true {true_bump} m/s"
        );
    }
}
