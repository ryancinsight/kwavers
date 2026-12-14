//! Integration machinery of the leaflet ODE: the precomputed `P_M(Z)` lookup
//! table and the classic RK4 step over the mechanical state.

use super::super::pressures::molecular_pressure;
use super::leaflet_ode::{derivatives, derivatives_overdamped};
use super::FlowParameters;

/// Precomputed lookup table of the exact area-averaged intermolecular pressure
/// `P_M(Z)` over the *smooth* deflection range, with linear interpolation and an
/// exact-quadrature fallback in the steep steric-wall band and beyond the table.
///
/// `P_M(Z)` (the [`molecular_pressure`] quadrature) depends only on `Z` for a
/// fixed rest gap, so tabulating it turns the per-derivative cost from an
/// `O(N_quad)` integral into an `O(1)` lookup. Linear interpolation is accurate
/// where `P_M` is gentle; the near-wall band (`Z < z_lo`, where `P_M` rises
/// almost vertically) and any excursion past `z_hi` fall back to the exact
/// quadrature — those regions are visited rarely and at tiny step size, so the
/// fallback cost is negligible while preserving stability/accuracy.
pub(super) struct PmTable {
    z_lo: f64,
    z_hi: f64,
    inv_dz: f64,
    delta: f64,
    values: Vec<f64>,
}

impl PmTable {
    /// Lower edge of the tabulated (smooth) range, set where the inter-leaflet
    /// gap is half the rest gap (`2·z + Δ = Δ/2`); below this the wall is steep.
    fn smooth_lo(delta: f64) -> f64 {
        -0.25 * delta
    }

    /// Build over `[smooth_lo(δ), z_hi]` with `n` samples of the exact quadrature.
    pub(super) fn new(z_hi: f64, n: usize, delta: f64) -> Self {
        let z_lo = Self::smooth_lo(delta);
        let dz = (z_hi - z_lo) / (n - 1) as f64;
        let values = (0..n)
            .map(|i| molecular_pressure(z_lo + i as f64 * dz, delta))
            .collect();
        Self {
            z_lo,
            z_hi,
            inv_dz: 1.0 / dz,
            delta,
            values,
        }
    }

    /// `P_M(Z)`: interpolated in the smooth range, exact otherwise.
    #[inline]
    pub(super) fn at(&self, z: f64) -> f64 {
        if !(z > self.z_lo && z < self.z_hi) {
            return molecular_pressure(z, self.delta); // wall band / out of range
        }
        let x = (z - self.z_lo) * self.inv_dz;
        let i = x as usize;
        let frac = x - i as f64;
        self.values[i] * (1.0 - frac) + self.values[i + 1] * frac
    }
}

/// One classic RK4 step of the mechanical state over `dt` (SI), using the
/// precomputed `P_M(Z)` table for the molecular pressure.
#[inline]
pub(super) fn rk4_step(
    s: (f64, f64, f64),
    t: f64,
    dt: f64,
    qm0: f64,
    delta: f64,
    pac: &impl Fn(f64) -> f64,
    pm: &PmTable,
    flow: &FlowParameters,
    overdamped: bool,
) -> (f64, f64, f64) {
    let (u, z, ng) = s;
    let add = |w: f64, k: &(f64, f64, f64)| (u + w * k.0, z + w * k.1, ng + w * k.2);
    let deriv = |su: f64, sz: f64, sng: f64, p: f64, pmz: f64| -> (f64, f64, f64) {
        if overdamped {
            derivatives_overdamped(sz, sng, qm0, p, delta, pmz, flow)
        } else {
            derivatives(su, sz, sng, qm0, p, delta, pmz, flow)
        }
    };
    let k1 = deriv(u, z, ng, pac(t), pm.at(z));
    let s2 = add(0.5 * dt, &k1);
    let k2 = deriv(s2.0, s2.1, s2.2, pac(t + 0.5 * dt), pm.at(s2.1));
    let s3 = add(0.5 * dt, &k2);
    let k3 = deriv(s3.0, s3.1, s3.2, pac(t + 0.5 * dt), pm.at(s3.1));
    let s4 = add(dt, &k3);
    let k4 = deriv(s4.0, s4.1, s4.2, pac(t + dt), pm.at(s4.1));
    (
        u + dt / 6.0 * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0),
        z + dt / 6.0 * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1),
        ng + dt / 6.0 * (k1.2 + 2.0 * k2.2 + 2.0 * k3.2 + k4.2),
    )
}
