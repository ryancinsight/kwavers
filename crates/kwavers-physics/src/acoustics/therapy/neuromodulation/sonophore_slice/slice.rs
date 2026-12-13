//! Carrier-resolved coupled slice: a membrane driven by a transient bilayer
//! sonophore through the capacitance and tension-gated routes.

use super::super::bls::BilayerSonophoreDynamic;
use super::super::hodgkin_huxley::{HhTrace, SPIKE_THRESHOLD_MV};
use super::super::intramembrane_cavitation::CapacitanceSource;
use super::super::membrane::{axpy_gates, rk4_combine_gates, Gates, Membrane};
use super::TensionGatedChannel;

/// Configuration for the coupled sonophore slice: a [`Membrane`] driven by
/// a transient bilayer sonophore through *both* NICE routes — the
/// capacitance (displacement-current) route and, when `channel` is set,
/// the tension-gated channel route. Generic over the membrane model so
/// the integration monomorphises per neuron type.
#[derive(Debug, Clone)]
pub struct SliceConfig<M: Membrane> {
    /// Membrane model (baseline capacitance must equal the source's).
    pub membrane: M,
    /// Resting potential / initial condition \[mV\].
    pub v_rest_mv: f64,
    /// Tension-gated channel, or `None` for the capacitance route alone.
    pub channel: Option<TensionGatedChannel>,
    /// Constant bias current density [µA/cm²].
    pub i_bias_ua_cm2: f64,
    /// Integration step \[ms\] (must resolve the carrier).
    pub dt_ms: f64,
    /// Sonication onset \[ms\].
    pub onset_ms: f64,
    /// Sonication offset \[ms\].
    pub offset_ms: f64,
    /// Total simulated duration \[ms\].
    pub t_end_ms: f64,
}

/// Run the coupled slice for one sonophore source, returning the voltage
/// trace and spike times. The integration is the carrier-resolved RK4 of
/// [`super::nice::simulate_nice`](super::super::nice::simulate_nice) with the additional tension-gated
/// current, which depends on time (through the steady-cycle leaflet
/// tension) but not on the gating state, so it enters each RK4 stage as a
/// known forcing term.
///
/// # Panics (debug)
///
/// Panics in debug builds on an inconsistent configuration.
#[must_use]
pub fn simulate_sonophore_slice<M: Membrane>(
    cfg: &SliceConfig<M>,
    source: &BilayerSonophoreDynamic,
) -> HhTrace {
    debug_assert!(
        cfg.dt_ms > 0.0
            && cfg.t_end_ms > 0.0
            && cfg.onset_ms <= cfg.offset_ms
            && cfg.membrane.is_membrane_valid()
            && source.is_source_valid()
            && (cfg.membrane.cm0_uf_cm2() - source.baseline_capacitance()).abs()
                <= 1e-12 * cfg.membrane.cm0_uf_cm2().max(1.0)
            && cfg.channel.is_none_or(|c| c.is_valid()),
        "SliceConfig failed validity check"
    );
    let mem = &cfg.membrane;
    let cm0 = source.baseline_capacitance();
    let n_steps = ((cfg.t_end_ms / cfg.dt_ms).ceil() as usize).max(1);
    let mut v = cfg.v_rest_mv;
    let mut gates: Gates = mem.resting_gates(cfg.v_rest_mv);

    let mut time_ms = Vec::with_capacity(n_steps + 1);
    let mut voltage_mv = Vec::with_capacity(n_steps + 1);
    let mut charge_nc_cm2 = Vec::with_capacity(n_steps + 1);
    let mut spike_times_ms = Vec::new();
    time_ms.push(0.0);
    voltage_mv.push(v);
    charge_nc_cm2.push(cm0 * v);

    // (C_m, dC_m/dt, I_msc coefficient tension) at absolute time t; outside
    // the sonication window the membrane is at baseline and the cavity is
    // flat (zero tension).
    let state_at = |t: f64| -> (f64, f64, f64) {
        if t >= cfg.onset_ms && t <= cfg.offset_ms {
            (
                source.capacitance(t),
                source.capacitance_rate(t),
                source.leaflet_tension_n_m(t),
            )
        } else {
            (cm0, 0.0, 0.0)
        }
    };
    let deriv = |v: f64, g: &Gates, cm: f64, dcm: f64, tension: f64| -> (f64, Gates) {
        let mut i_ionic = mem.ionic_current(g, v);
        if let Some(ch) = cfg.channel {
            i_ionic += ch.current_ua_cm2(tension, v);
        }
        let dv = (cfg.i_bias_ua_cm2 - i_ionic - v * dcm) / cm;
        (dv, mem.gate_rates(g, v))
    };

    let dt = cfg.dt_ms;
    for k in 0..n_steps {
        let t = k as f64 * dt;
        let v_prev = v;
        let (cm1, dcm1, tn1) = state_at(t);
        let (cm2, dcm2, tn2) = state_at(t + 0.5 * dt);
        let (cm4, dcm4, tn4) = state_at(t + dt);
        let (dv1, dg1) = deriv(v, &gates, cm1, dcm1, tn1);
        let (dv2, dg2) = deriv(
            v + 0.5 * dt * dv1,
            &axpy_gates(&gates, &dg1, 0.5 * dt),
            cm2,
            dcm2,
            tn2,
        );
        let (dv3, dg3) = deriv(
            v + 0.5 * dt * dv2,
            &axpy_gates(&gates, &dg2, 0.5 * dt),
            cm2,
            dcm2,
            tn2,
        );
        let (dv4, dg4) = deriv(v + dt * dv3, &axpy_gates(&gates, &dg3, dt), cm4, dcm4, tn4);
        v += dt / 6.0 * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4);
        gates = rk4_combine_gates(&gates, &dg1, &dg2, &dg3, &dg4, dt);

        let t_next = t + dt;
        if v_prev < SPIKE_THRESHOLD_MV && v >= SPIKE_THRESHOLD_MV {
            spike_times_ms.push(t_next);
        }
        let (cm_next, _, _) = state_at(t_next);
        time_ms.push(t_next);
        voltage_mv.push(v);
        charge_nc_cm2.push(cm_next * v);
    }

    HhTrace {
        time_ms,
        voltage_mv,
        charge_nc_cm2,
        spike_times_ms,
    }
}
