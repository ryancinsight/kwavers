//! 3D directional phase-gradient inversion (Wang et al. 2014) — uses the
//! dominant wavenumber component for anisotropic media.

use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_imaging::ultrasound::elastography::ElasticityMap;
use kwavers_physics::acoustics::imaging::modalities::elastography::displacement::DisplacementField;
use leto::Array3;

use super::super::algorithms::{directional_smoothing, fill_boundaries};
use super::super::types::elasticity_map_from_speed;
use kwavers_core::constants::numerical::TWO_PI;

/// 3D Directional phase gradient inversion
///
/// Advanced phase gradient method that analyzes wave propagation in multiple directions
/// for improved accuracy in heterogeneous 3D media.
///
/// # Algorithm
///
/// 1. For each voxel, compute phase gradients in x, y, z directions
/// 2. Estimate directional wavenumbers from gradients
/// 3. Use dominant wavenumber component for speed estimation
/// 4. Apply directional smoothing along wave propagation directions
/// 5. Fill boundaries
///
/// # Physics
///
/// For 3D wave propagation:
/// - `k = ∇φ` (wavenumber vector)
/// - `|k| = ω/cs` (dispersion relation)
/// - Directional analysis accounts for anisotropy
///
/// # References
///
/// - Wang et al. (2014): "Multi-directional phase gradient methods for 3D SWE"
/// # Errors
/// - Returns [`Err`] if an internal constraint is violated.
///
pub(super) fn directional_phase_gradient_inversion(
    displacement: &DisplacementField,
    grid: &Grid,
    density: f64,
    frequency: f64,
) -> KwaversResult<ElasticityMap> {
    let [nx, ny, nz] = displacement.uz.shape();
    let mut shear_wave_speed = Array3::zeros([nx, ny, nz]);

    // 2-D plane-strain input (nz < 3) has no z-variation, so ∂²u/∂z² = 0; the
    // in-plane curvature carries the directional wavenumber estimate.
    // For a real harmonic snapshot u = A sin(k·x + φ), the pointwise ratio
    // |∂u/∂x|/|u| = k|cot(kx+φ)| diverges at zero-crossings and vanishes at crests.
    // Using the Helmholtz identity k_α² = (-∂²_α u · u) / u² over a 3-point local
    // energy window recovers k_α without phase-dependent cotangent bias.
    let has_z_interior = nz >= 3;
    let (k_lo, k_hi) = if has_z_interior { (1, nz - 1) } else { (0, nz) };
    let idx2 = 1.0 / (grid.dx * grid.dx);
    let idy2 = 1.0 / (grid.dy * grid.dy);
    let idz2 = 1.0 / (grid.dz * grid.dz);
    let angular_freq = TWO_PI * frequency;
    let u = &displacement.uz;

    for i in 1..nx.saturating_sub(1) {
        for j in 1..ny.saturating_sub(1) {
            for k in k_lo..k_hi {
                let mut u2_x = 0.0;
                let mut u2_y = 0.0;
                let mut u2_z = 0.0;
                let mut kx2_num = 0.0;
                let mut ky2_num = 0.0;
                let mut kz2_num = 0.0;

                // 3-point window along each interior axis removes zero-crossing singularities
                for di in -1..=1_isize {
                    let ii = (i as isize + di) as usize;
                    if ii == 0 || ii + 1 >= nx {
                        continue;
                    }
                    let c = u[[ii, j, k]];
                    let d2x = (u[[ii + 1, j, k]] - 2.0 * c + u[[ii - 1, j, k]]) * idx2;
                    kx2_num += -d2x * c;
                    u2_x += c * c;
                }
                for dj in -1..=1_isize {
                    let jj = (j as isize + dj) as usize;
                    if jj == 0 || jj + 1 >= ny {
                        continue;
                    }
                    let c = u[[i, jj, k]];
                    let d2y = (u[[i, jj + 1, k]] - 2.0 * c + u[[i, jj - 1, k]]) * idy2;
                    ky2_num += -d2y * c;
                    u2_y += c * c;
                }
                if has_z_interior {
                    for dk in -1..=1_isize {
                        let kk = (k as isize + dk) as usize;
                        if kk == 0 || kk + 1 >= nz {
                            continue;
                        }
                        let c = u[[i, j, kk]];
                        let d2z = (u[[i, j, kk + 1]] - 2.0 * c + u[[i, j, kk - 1]]) * idz2;
                        kz2_num += -d2z * c;
                        u2_z += c * c;
                    }
                }

                if u2_x > 1e-24 || u2_y > 1e-24 || u2_z > 1e-24 {
                    let kx = if u2_x > 1e-24 {
                        (kx2_num / u2_x).max(0.0).sqrt()
                    } else {
                        0.0
                    };
                    let ky = if u2_y > 1e-24 {
                        (ky2_num / u2_y).max(0.0).sqrt()
                    } else {
                        0.0
                    };
                    let kz = if u2_z > 1e-24 {
                        (kz2_num / u2_z).max(0.0).sqrt()
                    } else {
                        0.0
                    };
                    let dominant_k = kx.max(ky).max(kz).max(0.1);
                    let cs = angular_freq / dominant_k;
                    shear_wave_speed[[i, j, k]] = cs.clamp(0.5, 10.0);
                } else {
                    shear_wave_speed[[i, j, k]] = 3.0;
                }
            }
        }
    }

    directional_smoothing(&mut shear_wave_speed);
    fill_boundaries(&mut shear_wave_speed);

    Ok(elasticity_map_from_speed(shear_wave_speed, density))
}
