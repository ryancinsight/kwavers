//! Cycle-averaged (SONIC; Lemaire et al. 2019) integration of the coupled
//! slice — the production engine for threshold work.

use super::super::bls::BilayerSonophoreDynamic;
use super::super::hodgkin_huxley::{HhTrace, SPIKE_THRESHOLD_MV};
use super::super::intramembrane_cavitation::CapacitanceSource;
use super::super::membrane::{axpy_gates, rk4_combine_gates, Gates, Membrane};
use super::TensionGatedChannel;

/// Configuration for the cycle-averaged (SONIC) slice integrator.
#[derive(Debug, Clone)]
pub struct SonicSliceConfig {
    /// Tension-gated channel, or `None` for the capacitance route alone.
    pub channel: Option<TensionGatedChannel>,
    /// Constant bias current density [µA/cm²].
    pub i_bias_ua_cm2: f64,
    /// Slow integration step \[ms\] (millisecond-scale dynamics; the carrier
    /// is averaged out, so this need not resolve it).
    pub dt_ms: f64,
    /// Samples per carrier cycle for the cycle averages.
    pub cycle_samples: usize,
    /// Sonication onset \[ms\].
    pub onset_ms: f64,
    /// Sonication offset \[ms\].
    pub offset_ms: f64,
    /// Total simulated duration \[ms\].
    pub t_end_ms: f64,
}

/// Cycle-averaged (SONIC; Lemaire et al. 2019) integration of the slice —
/// the production engine for threshold work.
///
/// The membrane is integrated in the charge variable `Q = C_m·V_m`, which
/// is slow: over one carrier cycle `Q` is quasi-constant, `V_m` tracks
/// `Q/C_m(t)`, and the dynamics are the cycle averages
///
/// ```text
/// dQ/dt = I_ext − ⟨I_ionic⟩ − ⟨I_msc⟩,   ⟨V_m⟩ = Q·⟨1/C_m⟩,
/// dx/dt = ⟨α_x(Q/C_m(t))⟩·(1−x) − ⟨β_x(Q/C_m(t))⟩·x,
/// ⟨I_msc⟩ = ḡ·(Q·⟨P_open/C_m⟩ − E_rev·⟨P_open⟩).
/// ```
///
/// This is not merely an optimisation: the carrier-resolved `V`-form
/// equation is numerically unstable at the augmented cycle's capacitance
/// swing (`C_m` spans 0.17–1.33 µF/cm² per cycle; in probes the explicit
/// RK4 drove `V_m` to −12.9 kV and `Q` to NaN at 0.5 MHz / 500 kPa),
/// because the `−V·dC_m/dt` term is a stiff multiplicative forcing. The
/// `Q`-form absorbs that term identically, exactly as in the published
/// SONIC model. Cross-checked against the carrier-resolved integrator at
/// the benign Plaksin Fig. 2 condition (0.35 MHz, 100 kPa, 40 ms), where
/// both produce the single post-stimulus AP.
#[must_use]
pub fn simulate_sonophore_sonic<M: Membrane>(
    cfg: &SonicSliceConfig,
    membrane: &M,
    v_rest_mv: f64,
    source: &BilayerSonophoreDynamic,
) -> HhTrace {
    debug_assert!(
        cfg.dt_ms > 0.0
            && cfg.t_end_ms > 0.0
            && cfg.cycle_samples >= 8
            && cfg.onset_ms <= cfg.offset_ms
            && membrane.is_membrane_valid()
            && source.is_source_valid()
            && cfg.channel.is_none_or(|c| c.is_valid()),
        "SonicSliceConfig failed validity check"
    );
    let cm0 = source.baseline_capacitance();
    let period_ms = 2.0 * std::f64::consts::PI / source.carrier_omega_rad_ms();
    // Cycle constants (independent of Q): 1/C_m samples and their mean,
    // plus the tension-gated channel's two averages.
    let n = cfg.cycle_samples;
    let mut inv_cm: Vec<f64> = Vec::with_capacity(n);
    let mut p_open_mean = 0.0;
    let mut p_open_inv_mean = 0.0;
    for i in 0..n {
        let t = (i as f64 + 0.5) / n as f64 * period_ms;
        let inv = 1.0 / source.capacitance(t);
        inv_cm.push(inv);
        if let Some(ch) = cfg.channel {
            let p = ch.open_probability(source.leaflet_tension_n_m(t));
            p_open_mean += p / n as f64;
            p_open_inv_mean += p * inv / n as f64;
        }
    }
    let inv_cm_mean = inv_cm.iter().sum::<f64>() / n as f64;

    let n_steps = ((cfg.t_end_ms / cfg.dt_ms).ceil() as usize).max(1);
    let dt = cfg.dt_ms;
    let mut q = cm0 * v_rest_mv;
    let mut gates: Gates = membrane.resting_gates(v_rest_mv);
    let mut time_ms = Vec::with_capacity(n_steps + 1);
    let mut voltage_mv = Vec::with_capacity(n_steps + 1);
    let mut charge_nc_cm2 = Vec::with_capacity(n_steps + 1);
    let mut spike_times_ms = Vec::new();
    let vmean_of = |q: f64, on: bool| q * if on { inv_cm_mean } else { 1.0 / cm0 };
    time_ms.push(0.0);
    voltage_mv.push(vmean_of(q, false));
    charge_nc_cm2.push(q);

    let deriv = |q: f64, g: &Gates, on: bool| -> (f64, Gates) {
        if on {
            let i_ionic = membrane.ionic_current(g, q * inv_cm_mean);
            let i_msc = match cfg.channel {
                Some(ch) => ch.g_max_ms_cm2 * (q * p_open_inv_mean - ch.reversal_mv * p_open_mean),
                None => 0.0,
            };
            let mut dg = [0.0_f64; 4];
            for &inv in &inv_cm {
                let r = membrane.gate_rates(g, q * inv);
                for j in 0..4 {
                    dg[j] += r[j];
                }
            }
            for v in &mut dg {
                *v /= n as f64;
            }
            (cfg.i_bias_ua_cm2 - i_ionic - i_msc, dg)
        } else {
            let v = q / cm0;
            (
                cfg.i_bias_ua_cm2 - membrane.ionic_current(g, v),
                membrane.gate_rates(g, v),
            )
        }
    };

    for k in 0..n_steps {
        let t = k as f64 * dt;
        let on0 = t >= cfg.onset_ms && t <= cfg.offset_ms;
        let on_mid = (t + 0.5 * dt) >= cfg.onset_ms && (t + 0.5 * dt) <= cfg.offset_ms;
        let on_end = (t + dt) >= cfg.onset_ms && (t + dt) <= cfg.offset_ms;
        let v_prev = vmean_of(q, on0);
        let (dq1, dg1) = deriv(q, &gates, on0);
        let (dq2, dg2) = deriv(
            q + 0.5 * dt * dq1,
            &axpy_gates(&gates, &dg1, 0.5 * dt),
            on_mid,
        );
        let (dq3, dg3) = deriv(
            q + 0.5 * dt * dq2,
            &axpy_gates(&gates, &dg2, 0.5 * dt),
            on_mid,
        );
        let (dq4, dg4) = deriv(q + dt * dq3, &axpy_gates(&gates, &dg3, dt), on_end);
        q += dt / 6.0 * (dq1 + 2.0 * dq2 + 2.0 * dq3 + dq4);
        gates = rk4_combine_gates(&gates, &dg1, &dg2, &dg3, &dg4, dt);
        let t_next = t + dt;
        let v_next = vmean_of(q, on_end);
        if v_prev < SPIKE_THRESHOLD_MV && v_next >= SPIKE_THRESHOLD_MV {
            spike_times_ms.push(t_next);
        }
        time_ms.push(t_next);
        voltage_mv.push(v_next);
        charge_nc_cm2.push(q);
    }

    HhTrace {
        time_ms,
        voltage_mv,
        charge_nc_cm2,
        spike_times_ms,
    }
}
