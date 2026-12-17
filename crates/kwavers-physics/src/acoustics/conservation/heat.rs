//! Acoustic-to-thermal coupling source terms.

use leto::Array3;

/// Compute volumetric heat source from acoustic absorption [W/m^3].
///
/// ## Formula
/// ```text
/// Q = 2α c e    where e = P²/(2ρc²) + ½ρ|v|²
/// ```
/// Expanding: `Q = α·P²/(ρc) + αρc|v|²`
///
/// The `absorption` argument is the **absorbed** attenuation coefficient
/// α_abs [Np/m]. Only the absorbed share of attenuation converts to heat;
/// the scattered share does not. Callers holding the medium's *total*
/// attenuation must use [`acoustic_heat_source_with_absorption_fraction`]
/// (or pass `medium.absorbed_absorption_at`) — passing total α here silently
/// assumes an absorption fraction of 1.00, the conservative extreme of the
/// measured skull range 0.16–1.00 (kwavers #1726).
#[must_use]
pub fn acoustic_heat_source(
    pressure: &leto::Array3<f64>,
    velocity_x: &leto::Array3<f64>,
    velocity_y: &leto::Array3<f64>,
    velocity_z: &leto::Array3<f64>,
    density: &leto::Array3<f64>,
    sound_speed: &leto::Array3<f64>,
    absorption: &Array3<f64>,
) -> Array3<f64> {
    heat_source_impl(
        pressure,
        velocity_x,
        velocity_y,
        velocity_z,
        density,
        sound_speed,
        absorption,
        None,
    )
}

/// Compute volumetric heat source from the **total** attenuation field and
/// the per-voxel absorption fraction (kwavers #1726).
///
/// Identical to [`acoustic_heat_source`] except the coefficient used is
/// α_abs = fraction · α_total per voxel. Propagation continues to use total
/// α; only this absorbed-power path applies the fraction. At fraction 1.00
/// everywhere the result is bit-identical to passing total α to
/// [`acoustic_heat_source`] (multiplication by 1.0 is exact in IEEE-754).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn acoustic_heat_source_with_absorption_fraction(
    pressure: &leto::Array3<f64>,
    velocity_x: &leto::Array3<f64>,
    velocity_y: &leto::Array3<f64>,
    velocity_z: &leto::Array3<f64>,
    density: &leto::Array3<f64>,
    sound_speed: &leto::Array3<f64>,
    absorption_total: &Array3<f64>,
    absorption_fraction: &Array3<f64>,
) -> Array3<f64> {
    heat_source_impl(
        pressure,
        velocity_x,
        velocity_y,
        velocity_z,
        density,
        sound_speed,
        absorption_total,
        Some(absorption_fraction),
    )
}

#[allow(clippy::too_many_arguments)]
fn heat_source_impl(
    pressure: &leto::Array3<f64>,
    velocity_x: &leto::Array3<f64>,
    velocity_y: &leto::Array3<f64>,
    velocity_z: &leto::Array3<f64>,
    density: &leto::Array3<f64>,
    sound_speed: &leto::Array3<f64>,
    absorption: &Array3<f64>,
    absorption_fraction: Option<&Array3<f64>>,
) -> Array3<f64> {
    let s = pressure.shape();
    let (nx, ny, nz) = (s[0], s[1], s[2]);
    let mut q = Array3::zeros([nx, ny, nz]);

    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let p = pressure[[i, j, k]];
                let vx = velocity_x[[i, j, k]];
                let vy = velocity_y[[i, j, k]];
                let vz = velocity_z[[i, j, k]];
                let rho = density[[i, j, k]];
                let c = sound_speed[[i, j, k]];
                let alpha_total = absorption[[i, j, k]];
                let alpha = match absorption_fraction {
                    Some(fraction) => alpha_total * fraction[[i, j, k]],
                    None => alpha_total,
                };
                if rho > 0.0 && c > 0.0 {
                    let v_sq = vz.mul_add(vz, vx.mul_add(vx, vy * vy));
                    let energy_density = (0.5 * rho)
                        .mul_add(v_sq, super::acoustic_potential_energy_density(p, rho, c));
                    q[[i, j, k]] = 2.0 * alpha * c * energy_density;
                }
            }
        }
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;
    use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};

    /// Zero pressure and zero velocity → zero heat source at every cell.
    ///
    /// energy_density = 0 → q = 2·α·c·0 = 0 regardless of α.
    #[test]
    fn heat_source_zero_for_zero_acoustic_fields() {
        let s3 = [4, 4, 4];
        let zero = leto::Array3::<f64>::zeros(s3);
        let rho = Array3::from_elem(s3, DENSITY_WATER_NOMINAL);
        let c = Array3::from_elem(s3, SOUND_SPEED_WATER_SIM);
        let alpha = Array3::from_elem(s3, 5.0);
        let q = acoustic_heat_source(&zero, &zero, &zero, &zero, &rho, &c, &alpha);
        assert!(
            q.iter().all(|&v| v == 0.0),
            "zero acoustic fields must give zero heat source"
        );
    }

    /// Zero absorption → zero heat source regardless of field amplitude.
    ///
    /// q = 2·α·c·e = 0 when α = 0.
    #[test]
    fn heat_source_zero_for_zero_absorption() {
        let s3 = [4, 4, 4];
        let p = Array3::from_elem(s3, 5000.0);
        let v = Array3::from_elem(s3, 0.1);
        let rho = Array3::from_elem(s3, DENSITY_WATER_NOMINAL);
        let c = Array3::from_elem(s3, SOUND_SPEED_WATER_SIM);
        let alpha = Array3::<f64>::zeros(s3);
        let q = acoustic_heat_source(&p, &v, &v, &v, &rho, &c, &alpha);
        assert!(
            q.iter().all(|&v| v == 0.0),
            "zero absorption must give zero heat source"
        );
    }

    /// q = α·P²/(ρ·c) for pressure-only field (velocity = 0).
    ///
    /// Derivation: energy_density = P²/(2ρc²), q = 2·α·c·P²/(2ρc²) = α·P²/(ρ·c).
    #[test]
    fn heat_source_matches_formula_pressure_only_field() {
        let s3 = [4, 4, 4];
        let p0 = 2000.0_f64;
        let rho0 = DENSITY_WATER_NOMINAL;
        let c0 = SOUND_SPEED_WATER_SIM;
        let a0 = 3.0_f64;
        let p = Array3::from_elem(s3, p0);
        let v = leto::Array3::<f64>::zeros(s3);
        let rho = Array3::from_elem(s3, rho0);
        let c = Array3::from_elem(s3, c0);
        let alpha = Array3::from_elem(s3, a0);

        let q = acoustic_heat_source(&p, &v, &v, &v, &rho, &c, &alpha);

        let expected = a0 * p0 * p0 / (rho0 * c0); // α·P²/(ρ·c)
        for &qv in q.iter() {
            assert!(
                (qv - expected).abs() / expected < 1e-12,
                "q must equal α·P²/(ρ·c)={expected:.6e} (got {qv:.6e})"
            );
        }
    }

    /// kwavers #1726 acceptance: at absorption fraction 1.00 everywhere, the
    /// fraction-aware path is BIT-IDENTICAL to the pre-existing
    /// implementation (which is exactly `acoustic_heat_source`).
    #[test]
    fn heat_source_fraction_one_is_bit_identical() {
        let s3 = [4, 4, 4];
        let p = Array3::from_elem(s3, 3000.0);
        let v = Array3::from_elem(s3, 0.2);
        let rho = Array3::from_elem(s3, DENSITY_WATER_NOMINAL);
        let c = Array3::from_elem(s3, SOUND_SPEED_WATER_SIM);
        let alpha = Array3::from_elem(s3, 7.0);
        let ones = Array3::from_elem(s3, 1.0);

        let q_ref = acoustic_heat_source(&p, &v, &v, &v, &rho, &c, &alpha);
        let q_frac =
            acoustic_heat_source_with_absorption_fraction(&p, &v, &v, &v, &rho, &c, &alpha, &ones);
        for (a, b) in q_ref.iter().zip(q_frac.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "φ = 1 must be bit-identical");
        }
    }

    /// kwavers #1726 acceptance: at fixed fields the heat source scales by
    /// the absorption fraction φ. For φ = 0.25 (a power of two) the scaling
    /// is exact in IEEE-754; for φ = 0.28 (the skull default) it holds to
    /// rounding.
    #[test]
    fn heat_source_scales_with_absorption_fraction() {
        let s3 = [4, 4, 4];
        let p = Array3::from_elem(s3, 3000.0);
        let v = Array3::from_elem(s3, 0.2);
        let rho = Array3::from_elem(s3, DENSITY_WATER_NOMINAL);
        let c = Array3::from_elem(s3, SOUND_SPEED_WATER_SIM);
        let alpha = Array3::from_elem(s3, 7.0);

        let q1 = acoustic_heat_source(&p, &v, &v, &v, &rho, &c, &alpha);

        let quarter = Array3::from_elem(s3, 0.25);
        let q_quarter = acoustic_heat_source_with_absorption_fraction(
            &p, &v, &v, &v, &rho, &c, &alpha, &quarter,
        );
        for (full, scaled) in q1.iter().zip(q_quarter.iter()) {
            assert_eq!(
                scaled.to_bits(),
                (0.25 * full).to_bits(),
                "φ = 0.25 scaling must be exact"
            );
        }

        let skull = Array3::from_elem(s3, 0.28);
        let q_skull =
            acoustic_heat_source_with_absorption_fraction(&p, &v, &v, &v, &rho, &c, &alpha, &skull);
        for (full, scaled) in q1.iter().zip(q_skull.iter()) {
            let expected = 0.28 * full;
            assert!(
                (scaled - expected).abs() / expected < 1e-12,
                "φ = 0.28 scaling: got {scaled}, expected {expected}"
            );
        }
    }

    /// kwavers #1726 acceptance: two-layer water/skull phantom at the
    /// Kosciessa bracket corners (φ = 0.16 / 0.28 / 1.00). In the
    /// no-conduction Pennes limit ΔT over a fixed sonication is proportional
    /// to Q, so the skull-layer heat source must order and ratio exactly as
    /// φ does; the water layer (φ = 1) is unchanged across all three runs.
    #[test]
    fn two_layer_phantom_fraction_ordering_and_ratios() {
        // Voxel 0: water; voxel 1: skull (ρ = 1850, c = 2800, α = 60 Np/m).
        let shape = [2, 1, 1];
        let p = Array3::from_elem(shape, 1.0e5);
        let v = leto::Array3::<f64>::zeros(shape);
        let mut rho = Array3::from_elem(shape, DENSITY_WATER_NOMINAL);
        rho[[1, 0, 0]] = 1850.0;
        let mut c = Array3::from_elem(shape, SOUND_SPEED_WATER_SIM);
        c[[1, 0, 0]] = 2800.0;
        let mut alpha = Array3::from_elem(shape, 0.05);
        alpha[[1, 0, 0]] = 60.0;

        let skull_q = |phi: f64| {
            let mut fraction = Array3::from_elem(shape, 1.0);
            fraction[[1, 0, 0]] = phi;
            let q = acoustic_heat_source_with_absorption_fraction(
                &p, &v, &v, &v, &rho, &c, &alpha, &fraction,
            );
            (q[[0, 0, 0]], q[[1, 0, 0]])
        };

        let (water_q, q_016) = skull_q(0.16);
        let (_, q_028) = skull_q(0.28);
        let (_, q_100) = skull_q(1.00);

        assert!(q_016 < q_028 && q_028 < q_100, "ordering by φ");
        for (q, phi) in [(q_016, 0.16), (q_028, 0.28)] {
            let expected = phi * q_100;
            assert!(
                (q - expected).abs() / expected < 1e-12,
                "skull Q at φ = {phi}: got {q}, expected {expected}"
            );
        }
        // Water voxel (φ = 1) is the plain heat source at every corner.
        let q_water_ref = acoustic_heat_source(&p, &v, &v, &v, &rho, &c, &alpha);
        assert_eq!(water_q.to_bits(), q_water_ref[[0, 0, 0]].to_bits());
    }

    /// Heat source is non-negative for physical inputs (α≥0, ρ>0, c>0, any p/v).
    #[test]
    fn heat_source_nonnegative_for_physical_fields() {
        let s3 = [4, 4, 4];
        let p = Array3::from_elem(s3, 1000.0); // 1000 Pa test pressure
        let v = Array3::from_elem(s3, 0.5);
        let rho = Array3::from_elem(s3, DENSITY_WATER_NOMINAL);
        let c = Array3::from_elem(s3, SOUND_SPEED_WATER_SIM);
        let alpha = Array3::from_elem(s3, 2.0);
        let q = acoustic_heat_source(&p, &v, &v, &v, &rho, &c, &alpha);
        assert!(
            q.iter().all(|&qv| qv >= 0.0),
            "heat source must be non-negative for physical inputs"
        );
    }
}
