//! Skull and transcranial ultrasound physics for book chapters ch16, ch25.
//!
//! Covers: two-way skull insertion loss, random Gaussian phase screens,
//! Hounsfield unit conversions (bounded reference calibration), Strehl ratio, semi-infinite
//! solid surface temperature rise, and transfer-matrix skull transmission.

use eunomia::Complex64;
use kwavers_core::constants::hu_mapping::CranialHuProfile;
use kwavers_core::constants::numerical::TWO_PI;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};
use std::f64::consts::PI;

// ─── Insertion loss ───────────────────────────────────────────────────────────

/// Two-way skull insertion loss `dB` using power-law attenuation.
///
/// ```text
/// IL(f) = α₀ · f_MHz^1.2 · 2 · d_cm   `dB`
/// ```
///
/// # Arguments
/// * `f_mhz` – frequencies `MHz`
/// * `thickness_cm` – skull thickness `cm`
/// * `alpha0` – skull attenuation prefactor [dB/(cm·MHz^1.2)]
///
/// # Reference
/// Deffieux & Konofagou (2010), *Ultrasound Med. Biol.* 36, 1718.
#[must_use]
pub fn skull_insertion_loss_two_way_db(f_mhz: &[f64], thickness_cm: f64, alpha0: f64) -> Vec<f64> {
    f_mhz
        .iter()
        .map(|&f| alpha0 * f.powf(1.2) * 2.0 * thickness_cm)
        .collect()
}

/// Typed [`aequitas`] wrapper for [`skull_insertion_loss_two_way_db`].
///
/// Accepts frequencies as SI [`aequitas::systems::si::quantities::Frequency`]
/// and skull thickness as SI [`aequitas::systems::si::quantities::Length`],
/// preventing Hz/MHz and m/cm unit mismatches at compile time.
/// `alpha0` is in `dB / (cm · MHz^1.2)`.
#[must_use]
pub fn skull_insertion_loss_two_way_db_typed(
    frequencies: &[aequitas::systems::si::quantities::Frequency<f64>],
    thickness: aequitas::systems::si::quantities::Length<f64>,
    alpha0_db_per_cm_mhz12: f64,
) -> Vec<f64> {
    let two_d_cm = 2.0 * thickness.into_base() * 100.0;
    let coeff = alpha0_db_per_cm_mhz12 * two_d_cm;
    frequencies
        .iter()
        .map(|f| coeff * (f.into_base() * 1.0e-6).powf(1.2))
        .collect()
}

// ─── Phase screen ─────────────────────────────────────────────────────────────

/// Generate a reproducible random Gaussian phase screen.
///
/// Phase samples are drawn from N(0, σ²_φ) and represent the aberration
/// phase introduced by skull heterogeneity at each transducer element.
///
/// # Arguments
/// * `n` – number of samples
/// * `sigma_phi_rad` – standard deviation of phase aberration `rad`
/// * `seed` – 64-bit seed for ChaCha8Rng
///
/// # Reference
/// Tanter et al. (1998), *J. Acoust. Soc. Am.* 103, 2403.
///
/// # Panics
///
/// Panics when `sigma_phi_rad` is not finite and strictly positive, because no
/// valid Gaussian distribution exists for that standard deviation.
#[must_use]
pub fn skull_phase_screen(n: usize, sigma_phi_rad: f64, seed: u64) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let dist = Normal::new(0.0, sigma_phi_rad).expect("sigma must be finite and positive");
    (0..n).map(|_| dist.sample(&mut rng)).collect()
}

// ─── CT conversions ───────────────────────────────────────────────────────────

/// Convert standard HU to reference-profile acoustic sound speed, batched.
///
/// Historical function name retained for existing callers. Schneider (1996)
/// did not establish an acoustic velocity fit. The canonical bounded cranial
/// model is `CranialHuProfile`; scanner-specific work should use that typed API.
#[must_use]
pub fn hu_to_sound_speed_schneider(hu: &[f64]) -> Vec<f64> {
    let model = CranialHuProfile::default();
    hu.iter().map(|&h| model.sound_speed(h)).collect()
}

/// Convert standard HU to reference-profile mass density, batched.
///
/// Historical function name retained for compatibility. This delegates to
/// the bounded cranial `CranialHuProfile`, not a universal scanner fit.
#[must_use]
pub fn hu_to_density_schneider(hu: &[f64]) -> Vec<f64> {
    let model = CranialHuProfile::default();
    hu.iter().map(|&h| model.density(h)).collect()
}

// ─── Strehl ratio ─────────────────────────────────────────────────────────────

/// Strehl ratio for a random-phase aberrator.
///
/// ```text
/// S = exp(−σ²_φ)   (Maréchal 1947)
/// ```
///
/// # Arguments
/// * `sigma_phi_rad` – rms phase aberration `rad`
///
/// # Reference
/// Maréchal (1947), *Rev. Opt.* 26, 257.
#[must_use]
#[inline]
pub fn strehl_ratio(sigma_phi_rad: f64) -> f64 {
    (-sigma_phi_rad * sigma_phi_rad).exp()
}

/// Typed [`aequitas`] wrapper for [`strehl_ratio`], taking RMS phase aberration
/// as an SI [`aequitas::systems::si::quantities::Angle`] (radians).
#[must_use]
#[inline]
pub fn strehl_ratio_typed(sigma_phi: aequitas::systems::si::quantities::Angle<f64>) -> f64 {
    strehl_ratio(sigma_phi.into_base())
}

// ─── Surface temperature rise ─────────────────────────────────────────────────

/// Temperature rise at the surface of a semi-infinite solid under constant
/// heat flux (Green's function solution, step heating).
///
/// ```text
/// ΔT(t) = 2·q″ / k · √(α_th·t / π)
/// ```
/// where `α_th = k / (ρ·cₚ)` is the thermal diffusivity [m²/s].
///
/// # Arguments
/// * `t_arr` – times `s` (t > 0)
/// * `heat_flux_w_m2` – surface heat flux q″ [W/m²]
/// * `k_skull` – thermal conductivity k [W/(m·K)]
/// * `rho_skull` – skull density [kg/m³]
/// * `cp_skull` – specific heat capacity [J/(kg·K)]
///
/// # Reference
/// Carslaw & Jaeger (1959) *Conduction of Heat in Solids*, §2.6.
pub fn skull_surface_temperature_rise(
    t_arr: &[f64],
    heat_flux_w_m2: f64,
    k_skull: f64,
    rho_skull: f64,
    cp_skull: f64,
) -> Vec<f64> {
    let alpha_th = k_skull / (rho_skull * cp_skull);
    t_arr
        .iter()
        .map(|&t| {
            if t <= 0.0 {
                return 0.0;
            }
            2.0 * heat_flux_w_m2 / k_skull * (alpha_th * t / PI).sqrt()
        })
        .collect()
}

// ─── Transfer matrix ──────────────────────────────────────────────────────────

/// Scalar **pressure** transmission coefficient through the skull via the
/// transfer-matrix method.
///
/// Models the skull as a homogeneous layer of impedance Z₂ and sound speed
/// c₂ between water (Z₁) and brain (Z₃):
/// ```text
/// T_p = 2·Z₃ / [(Z₁+Z₃)·cos(k₂·d) + i·(Z₂ + Z₁·Z₃/Z₂)·sin(k₂·d)]
///     = 2·(Z₃/Z₁) / [(1 + Z₃/Z₁)·cos(k₂·d) + i·(Z₃/Z₂ + Z₂/Z₁)·sin(k₂·d)]
/// ```
/// Reduces to the standard single-interface pressure transmission
/// `T_p = 2Z₃/(Z₁+Z₃)` as `d → 0`.
///
/// # Arguments
/// * `f_hz` – frequency `Hz`
/// * `z_water` – acoustic impedance of water [Pa·s/m]
/// * `z_skull` – acoustic impedance of skull [Pa·s/m]
/// * `z_brain` – acoustic impedance of brain [Pa·s/m]
/// * `c_skull` – sound speed in skull [m/s]
/// * `d_skull_m` – skull thickness `m`
///
/// # Reference
/// Brekhovskikh (1980) *Waves in Layered Media*, §1.5;
/// Kinsler, Frey, Coppens, Sanders, *Fundamentals of Acoustics*, eq. 6.3.4.
pub fn skull_transfer_matrix_transmission(
    f_hz: f64,
    z_water: f64,
    z_skull: f64,
    z_brain: f64,
    c_skull: f64,
    d_skull_m: f64,
) -> Complex64 {
    let k2 = TWO_PI * f_hz / c_skull;
    let phase = k2 * d_skull_m;
    let cos_ph = phase.cos();
    let sin_ph = phase.sin();
    let z_ratio = z_brain / z_water;
    let a = (1.0 + z_ratio) * cos_ph;
    let b = z_brain / z_skull + z_skull / z_water;
    let denom = Complex64::new(a, b * sin_ph);
    Complex64::new(2.0 * z_ratio, 0.0) / denom
}

/// Compute |T| and ∠T for an array of frequencies via the transfer matrix.
///
/// Returns `(magnitude_arr, phase_rad_arr)` parallel to `f_hz`.
pub fn skull_transmission_spectrum(
    f_hz: &[f64],
    z_water: f64,
    z_skull: f64,
    z_brain: f64,
    c_skull: f64,
    d_skull_m: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut mags = Vec::with_capacity(f_hz.len());
    let mut phases = Vec::with_capacity(f_hz.len());
    for &f in f_hz {
        let t =
            skull_transfer_matrix_transmission(f, z_water, z_skull, z_brain, c_skull, d_skull_m);
        mags.push(t.norm());
        phases.push(t.arg());
    }
    (mags, phases)
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::acoustic_parameters::{BONE_DENSITY, SOUND_SPEED_SKULL};
    use kwavers_core::constants::fundamental::SOUND_SPEED_WATER_SIM;
    use kwavers_core::constants::numerical::MHZ_TO_HZ;
    use kwavers_core::constants::tissue_thermal::SPECIFIC_HEAT_BONE;

    #[test]
    fn insertion_loss_positive() {
        let il = skull_insertion_loss_two_way_db(&[1.0, 2.0], 0.7, 13.0);
        assert!(il.iter().all(|&v| v > 0.0));
        assert!(il[1] > il[0]); // higher frequency → more loss
    }

    #[test]
    fn phase_screen_reproducible() {
        let a = skull_phase_screen(100, 1.0, 42);
        let b = skull_phase_screen(100, 1.0, 42);
        assert_eq!(a, b);
    }

    #[test]
    fn phase_screen_mean_approx_zero() {
        let s = skull_phase_screen(10000, 1.0, 7);
        let mean = s.iter().sum::<f64>() / s.len() as f64;
        assert!(mean.abs() < 0.05, "mean={}", mean);
    }

    #[test]
    fn hu_water_is_1500() {
        let c = hu_to_sound_speed_schneider(&[0.0]);
        assert!((c[0] - SOUND_SPEED_WATER_SIM).abs() < 1e-10);
    }

    #[test]
    fn strehl_zero_aberration() {
        assert!((strehl_ratio(0.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn strehl_monotone_decreasing() {
        let s0 = strehl_ratio(0.1);
        let s1 = strehl_ratio(0.5);
        let s2 = strehl_ratio(1.0);
        assert!(s0 > s1 && s1 > s2 && s2 > 0.0);
    }

    /// At d → 0 the transfer-matrix transmission must reduce to the
    /// single-interface pressure transmission `T_p = 2·Z₃/(Z₁+Z₃)`.
    /// This pins the pressure vs velocity convention — the formula with
    /// numerator 2 (without Z₃/Z₁) would give the velocity ratio
    /// `2·Z₁/(Z₁+Z₃)` instead, off by Z₃/Z₁ ≈ 1.07 for water/brain backing.
    #[test]
    fn transfer_matrix_zero_thickness_matches_single_interface_pressure() {
        let z_water = 1.5e6_f64; // Pa·s/m
        let z_skull = 7.5e6_f64;
        let z_brain = 1.6e6_f64;
        // Use a very thin layer (d → 0 limit); cos≈1, sin≈0
        let t = skull_transfer_matrix_transmission(
            MHZ_TO_HZ,
            z_water,
            z_skull,
            z_brain,
            SOUND_SPEED_SKULL.into_base(),
            0.0,
        );
        let expected_pressure = 2.0 * z_brain / (z_water + z_brain);
        assert!(
            (t.re - expected_pressure).abs() < 1e-9 && t.im.abs() < 1e-9,
            "T(d=0)=({:.6}, {:.6e}) expected ({:.6}, 0)",
            t.re,
            t.im,
            expected_pressure
        );
    }

    #[test]
    fn calibrated_ct_slabs_match_independent_finite_volume_oracle() {
        // Independent conservative pressure-equation finite-volume solve,
        // 2048 cells per slab; lossless water on both sides.
        let model = CranialHuProfile::default();
        let water = model.properties_from_hu(0.0).expect("water");
        let z_water = water.impedance().into_base();
        for (hu, thickness, numerical) in [
            (
                -1000.0,
                0.002,
                [
                    3.164_421_020_201_676e-7,
                    1.181_619_780_433_509e-6,
                    3.232_835_194_132_682e-7,
                    3.975_025_099_253_020e-7,
                ],
            ),
            (
                1500.0,
                0.006,
                [
                    0.780_694_986_644_270_5,
                    0.856_137_675_134_901_2,
                    0.286_453_391_749_100_3,
                    0.609_331_081_721_595_4,
                ],
            ),
        ] {
            let material = model.properties_from_hu(hu).expect("material");
            for (frequency, expected) in [220e3, 500e3, 650e3, 1e6].into_iter().zip(numerical) {
                let pressure = skull_transfer_matrix_transmission(
                    frequency,
                    z_water,
                    material.impedance().into_base(),
                    z_water,
                    material.sound_speed.into_base(),
                    thickness,
                );
                let intensity = pressure.norm_sqr();
                let relative_error = (intensity - expected).abs() / expected;
                assert!(
                    relative_error < 5e-4,
                    "HU={hu}, f={frequency}: intensity={intensity}, independent={expected}, error={relative_error}"
                );
            }
        }
    }

    #[test]
    fn transfer_matrix_at_matching_impedance() {
        // When Z_skull = Z_water = Z_brain: T → 1 regardless of frequency
        let t = skull_transfer_matrix_transmission(
            MHZ_TO_HZ,
            1.5e6,
            1.5e6,
            1.5e6,
            SOUND_SPEED_SKULL.into_base(),
            7e-3,
        );
        // With equal impedances, the 1+Z3/Z1 = 2 and Z3/Z2+Z2/Z1 = 2,
        // so T = 2/(2·cos + i·2·sin) = 1/(cos+i·sin) = exp(-iφ), |T| = 1
        assert!((t.norm() - 1.0).abs() < 1e-8, "|T|={}", t.norm());
    }

    #[test]
    fn surface_temperature_zero_at_t0() {
        let dt = skull_surface_temperature_rise(
            &[0.0],
            1000.0,
            0.5,
            BONE_DENSITY.into_base(),
            SPECIFIC_HEAT_BONE,
        );
        assert!((dt[0]).abs() < 1e-15);
    }
}
