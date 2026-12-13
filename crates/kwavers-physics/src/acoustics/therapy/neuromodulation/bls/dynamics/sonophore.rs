//! The transient bilayer-sonophore capacitance source: steady-cycle
//! integration of the leaflet ODE and its capacitance / tension outputs.

use super::super::super::intramembrane_cavitation::{CapacitanceSource, PhaseCycle};
use super::super::capacitance::bls_capacitance;
use super::super::pressures::{elastic_tension, initial_gas_mol, rest_gap, A_RADIUS_M};
use super::integrator::{rk4_step, PmTable};
use super::leaflet_ode::{balanced_deflection, REL_ZMIN};
use super::FlowParameters;
use std::f64::consts::PI;

/// Transient bilayer-sonophore capacitance source: the leaflet deflection `Z(t)`
/// is the steady-state solution of the full Rayleigh–Plesset ODE under the
/// acoustic carrier, mapped to capacitance through the exact curved-dome geometry
/// ([`super::capacitance::bls_capacitance`](super::super::capacitance::bls_capacitance)). This is the *exact* (inertial) deflection —
/// the acoustic pressure is the input.
#[derive(Debug, Clone)]
pub struct BilayerSonophoreDynamic {
    /// Phase-periodic capacitance cycle (shared SSOT source; holds C_m and
    /// dC_m/dt over one carrier cycle plus the interpolation).
    cycle: PhaseCycle,
    /// Peak leaflet deflection over the steady cycle `m` (the only `Z` datum
    /// retained; the full `Z(t)` array is not stored).
    peak_deflection_m: f64,
    /// Leaflet elastic tension `T(Z) = k_A·(Z/a)²` [N/m] sampled over the
    /// steady cycle on the same phase grid as the capacitance cycle. This is
    /// the mechanical output that gates tension-sensitive (mechanosensitive)
    /// channels in the coupled slice.
    tension_cycle_n_m: Vec<f64>,
    /// Peak leaflet tension over the steady cycle [N/m].
    peak_tension_n_m: f64,
    /// Angular carrier frequency [rad/ms] (phase interpolation of the
    /// tension cycle).
    omega_rad_ms: f64,
    /// Flow parameters the steady cycle was integrated with.
    flow: FlowParameters,
}

impl BilayerSonophoreDynamic {
    /// Phase samples used to store the steady cycle (fine enough that the
    /// central-difference `dC_m/dt` resolves the sharp capacitance excursion).
    const N_SAMPLES: usize = 1000;
    /// Carrier cycles integrated to reach the steady oscillation (the slow
    /// gas-rectification drift settles within this span at the validated
    /// amplitudes).
    const N_SETTLE: usize = 30;
    /// Deflection error tolerance for adaptive step control `m`.
    const Z_TOL_M: f64 = 2.0e-13;
    /// Samples in the precomputed exact `P_M(Z)` lookup table.
    const N_PM_TABLE: usize = 8192;
    /// Hard cap on integration steps (settle + record). Far above the nominal
    /// count (~10⁴); a no-hang backstop for pathological stiff regimes.
    const MAX_STEPS: usize = 200_000;

    /// Construct by integrating the leaflet ODE to its steady cycle under an
    /// acoustic carrier of peak pressure `pressure_amp_pa` `Pa` and frequency
    /// `freq_mhz` `MHz`, with resting charge set by `v_rest_mv` and rest
    /// capacitance `cm0_uf_cm2` [µF/cm²], using the reference
    /// [`FlowParameters`] (PySONIC values).
    ///
    /// Uses adaptive step-doubling RK4 (the leaflet ODE is stiff near the steric
    /// wall, so a fixed step is not stable at therapeutic amplitudes).
    #[must_use]
    pub fn new(cm0_uf_cm2: f64, freq_mhz: f64, pressure_amp_pa: f64, v_rest_mv: f64) -> Self {
        Self::with_flow_parameters(
            cm0_uf_cm2,
            freq_mhz,
            pressure_amp_pa,
            v_rest_mv,
            FlowParameters::reference(),
        )
    }

    /// Construct with explicit [`FlowParameters`] — the entry point for the
    /// Table SI parameter set and for the viscosity-augmented NICE model
    /// (`μ_L = 0.27 Pa·s` in the surrounding-medium slot; see
    /// [`FlowParameters::viscosity_augmented`]).
    ///
    /// **Stiffness warning:** the full explicit integrator is practical
    /// only while the leaflet-velocity timescale `τ_U = ρ_L·|R|/c_v` stays
    /// resolvable; at `μ_L = 0.27 Pa·s` (`τ_U ≈ 3 ps`) the adaptive
    /// stepper collapses toward its step floor and the construction can
    /// exhaust its step budget before the cycle settles, silently
    /// recording a degenerate (constant) cycle. For the
    /// viscosity-augmented parameter set use
    /// [`Self::with_flow_parameters_overdamped`].
    #[must_use]
    pub fn with_flow_parameters(
        cm0_uf_cm2: f64,
        freq_mhz: f64,
        pressure_amp_pa: f64,
        v_rest_mv: f64,
        flow: FlowParameters,
    ) -> Self {
        Self::build(
            cm0_uf_cm2,
            freq_mhz,
            pressure_amp_pa,
            v_rest_mv,
            flow,
            false,
        )
    }

    /// Construct with explicit [`FlowParameters`], integrating the
    /// **overdamped reduction** of the leaflet ODE: the leaflet velocity
    /// is eliminated algebraically (`quasi_steady_velocity`) and only
    /// `(Z, n_g)` are integrated. The reduction is the singular
    /// perturbation of the full ODE for `τ_U ≪ T`, which holds across the
    /// NICE regime (worst case `τ_U/T ≈ 3×10⁻³` at `μ_L = 7×10⁻⁴ Pa·s`,
    /// `≈ 10⁻⁵` at `μ_L = 0.27 Pa·s`), and it removes the stiffness that
    /// makes the explicit full-ODE stepper unusable at the augmented
    /// viscosity.
    ///
    /// **Regime note (measured, not assumed):** each integrator has a
    /// domain in which it is the usable one. The full ODE is validated at
    /// the reference viscosity (Plaksin Fig. 1) and degenerates at
    /// `μ_L = 0.27 Pa·s` (step-budget truncation, constant recorded
    /// cycle). The reduction is validated in the augmented regime — at
    /// 0.5 MHz / 500 kPa it produces the full asymmetric capacitance
    /// cycle (`C_m ∈ [0.173, 1.325] µF/cm²`, peak deflection 9.8 nm,
    /// against the full ODE's `[0.165, 1.354]` and 10.5 nm at reference
    /// parameters) and, through the membrane, the Plaksin Fig. 2
    /// post-stimulus AP at 0.35 MHz / 100 kPa — but at the reference
    /// viscosity its own stepper is wall-pinned by stage overshoot (the
    /// reduced `Z` dynamics are stiff there in the opposite direction).
    /// Use the full ODE at reference/Table SI viscosities and this
    /// reduction for the viscosity-augmented set.
    #[must_use]
    pub fn with_flow_parameters_overdamped(
        cm0_uf_cm2: f64,
        freq_mhz: f64,
        pressure_amp_pa: f64,
        v_rest_mv: f64,
        flow: FlowParameters,
    ) -> Self {
        Self::build(cm0_uf_cm2, freq_mhz, pressure_amp_pa, v_rest_mv, flow, true)
    }

    /// Shared construction: integrate to the steady cycle (full ODE or
    /// overdamped reduction) and record one period.
    fn build(
        cm0_uf_cm2: f64,
        freq_mhz: f64,
        pressure_amp_pa: f64,
        v_rest_mv: f64,
        flow: FlowParameters,
        overdamped: bool,
    ) -> Self {
        let f_hz = freq_mhz * 1.0e6;
        let omega_si = 2.0 * PI * f_hz;
        let omega_rad_ms = 2.0 * PI * 1.0e3 * freq_mhz;
        let qm0 = (cm0_uf_cm2 * 1.0e-2) * (v_rest_mv * 1.0e-3); // C/m²
        let delta = rest_gap(qm0);
        let ng0 = initial_gas_mol(delta);
        let zmin = REL_ZMIN * delta;

        let period_s = 1.0 / f_hz;
        let pac = |t: f64| pressure_amp_pa * (omega_si * t).sin();
        let dt_max = period_s / 200.0;
        // Lower bound on the adaptive step — fine enough to resolve the stiff
        // steric wall. The per-step cost is dominated by `P_M`, which is an O(1)
        // table lookup here (see `pm_table`), so a fine `dt_min` is affordable.
        let dt_min = period_s / 5.0e6;

        // Exact `P_M(Z)` precomputed over the deflection range (O(1) lookup in the
        // hot path); rebuilt once per construction. Range spans the steric wall to
        // beyond the largest plausible expansion.
        let pm = PmTable::new(A_RADIUS_M, Self::N_PM_TABLE, delta);

        // Adaptive step-doubling RK4 with an inelastic steric wall. The
        // intermolecular pressure rises near-vertically toward `Z_min`, so an
        // explicit step that reaches the wall overshoots; clamping `Z` to `Z_min`
        // **and zeroing the inward velocity** there (the leaflets cannot
        // interpenetrate) removes the runaway that would otherwise force the
        // stepper to collapse to `dt_min` every cycle. The step is accepted once
        // it meets tolerance or hits `dt_min`; `*dt` then holds the accepted step.
        let advance = |s: (f64, f64, f64), t: f64, dt: &mut f64| -> (f64, f64, f64) {
            loop {
                let full = rk4_step(s, t, *dt, qm0, delta, &pac, &pm, &flow, overdamped);
                let half = rk4_step(s, t, 0.5 * *dt, qm0, delta, &pac, &pm, &flow, overdamped);
                let two = rk4_step(
                    half,
                    t + 0.5 * *dt,
                    0.5 * *dt,
                    qm0,
                    delta,
                    &pac,
                    &pm,
                    &flow,
                    overdamped,
                );
                let err = (two.1 - full.1).abs();
                // Accept once tolerance is met OR the step floor is reached. The
                // `dt_min` branch must accept unconditionally (even on a non-finite
                // step) — otherwise a wall blow-up at the floor cannot shrink
                // further and would loop forever.
                if err <= Self::Z_TOL_M || *dt <= dt_min {
                    let (mut u, mut z, ng) = two;
                    // Hard steric-wall contact (or a blown step at the floor):
                    // stop at the wall, drop the inward velocity, keep prior gas.
                    if !(z.is_finite() && u.is_finite() && ng.is_finite()) {
                        return (0.0, zmin, if ng.is_finite() { ng } else { s.2 });
                    }
                    if z <= zmin {
                        z = zmin;
                        u = u.max(0.0); // inelastic contact: no further inward motion
                    }
                    return (u, z, ng);
                }
                *dt = (0.5 * *dt).max(dt_min);
            }
        };

        // Seed: quasi-steady deflection at the first sub-step (PySONIC).
        let mut s = (
            0.0_f64,
            balanced_deflection(ng0, qm0, pac(dt_max), delta).max(zmin),
            ng0,
        );
        let mut t = 0.0_f64;
        // Each step starts from `dt_max`; `advance` shrinks toward `dt_min` only as
        // the local error requires, so the step size need not be carried.
        let dt = dt_max;

        // Settle to the steady cycle (the slow gas-rectification drift, not just
        // the mechanical peak, must equilibrate). Steps are clamped to land
        // exactly on `settle_end = N·period`, so `t` is at carrier phase 0 for
        // recording. A hard step budget guarantees construction terminates even in
        // a pathological stiff regime (the leaflet should not reach the steric
        // wall at validated amplitudes; if it did, the explicit stepper would
        // collapse to `dt_min` — the budget bounds that instead of hanging).
        let mut steps = 0usize;
        let settle_end = Self::N_SETTLE as f64 * period_s;
        while t < settle_end && steps < Self::MAX_STEPS {
            let mut hh = dt.min(settle_end - t);
            s = advance(s, t, &mut hh);
            t += hh;
            steps += 1;
        }

        // Record one steady period onto a uniform phase grid (O(steps + n): a
        // single forward grid pointer fills samples as `t` passes them).
        let n = Self::N_SAMPLES;
        let t0 = t;
        let record_end = t + period_s;
        let mut z_cycle = vec![s.1; n];
        let mut prev = (t, s.1);
        let mut gi = 0usize;
        while t < record_end && steps < Self::MAX_STEPS {
            let mut hh = dt.min(record_end - t);
            let ns = advance(s, t, &mut hh);
            let cur = (t + hh, ns.1);
            while gi < n {
                let tg = t0 + (gi as f64 / n as f64) * period_s;
                if tg > cur.0 {
                    break;
                }
                let frac = if cur.0 > prev.0 {
                    (tg - prev.0) / (cur.0 - prev.0)
                } else {
                    0.0
                };
                z_cycle[gi] = prev.1 * (1.0 - frac) + cur.1 * frac;
                gi += 1;
            }
            s = ns;
            t += hh;
            prev = cur;
            steps += 1;
        }
        let peak_deflection_m = z_cycle.iter().cloned().fold(f64::MIN, f64::max);
        let cm_cycle: Vec<f64> = z_cycle
            .iter()
            .map(|&zz| bls_capacitance(zz, cm0_uf_cm2, A_RADIUS_M, delta))
            .collect();
        let tension_cycle_n_m: Vec<f64> = z_cycle.iter().map(|&zz| elastic_tension(zz)).collect();
        let peak_tension_n_m = tension_cycle_n_m.iter().cloned().fold(f64::MIN, f64::max);

        Self {
            cycle: PhaseCycle::new(cm0_uf_cm2, omega_rad_ms, cm_cycle),
            peak_deflection_m,
            tension_cycle_n_m,
            peak_tension_n_m,
            omega_rad_ms,
            flow,
        }
    }

    /// Peak leaflet deflection over the steady cycle `m` (validation accessor).
    #[inline]
    #[must_use]
    pub fn peak_deflection_m(&self) -> f64 {
        self.peak_deflection_m
    }

    /// Peak leaflet elastic tension over the steady cycle [N/m].
    #[inline]
    #[must_use]
    pub fn peak_tension_n_m(&self) -> f64 {
        self.peak_tension_n_m
    }

    /// Flow parameters this source's steady cycle was integrated with.
    #[inline]
    #[must_use]
    pub fn flow_parameters(&self) -> FlowParameters {
        self.flow
    }

    /// Leaflet elastic tension `T(Z(t)) = k_A·(Z/a)²` [N/m] at absolute time
    /// `t_ms`, interpolated on the steady cycle by carrier phase (the same
    /// phase convention as the capacitance cycle). This is the mechanical
    /// drive seen by tension-gated (mechanosensitive) channels coupled to
    /// the sonophore.
    #[inline]
    #[must_use]
    pub fn leaflet_tension_n_m(&self, t_ms: f64) -> f64 {
        let arr = &self.tension_cycle_n_m;
        let n = arr.len();
        let phase = (self.omega_rad_ms * t_ms).rem_euclid(2.0 * PI);
        let x = phase / (2.0 * PI) * n as f64;
        let i = (x.floor() as usize) % n;
        let frac = x - x.floor();
        arr[i] * (1.0 - frac) + arr[(i + 1) % n] * frac
    }
}

impl CapacitanceSource for BilayerSonophoreDynamic {
    #[inline]
    fn capacitance(&self, t_ms: f64) -> f64 {
        self.cycle.capacitance(t_ms)
    }
    #[inline]
    fn capacitance_rate(&self, t_ms: f64) -> f64 {
        self.cycle.capacitance_rate(t_ms)
    }
    #[inline]
    fn baseline_capacitance(&self) -> f64 {
        self.cycle.baseline_capacitance()
    }
    #[inline]
    fn carrier_omega_rad_ms(&self) -> f64 {
        self.cycle.carrier_omega_rad_ms()
    }
    #[inline]
    fn is_source_valid(&self) -> bool {
        self.cycle.is_source_valid()
    }
}
