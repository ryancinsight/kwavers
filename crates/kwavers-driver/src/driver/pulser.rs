//! The core HV-pulser loss model: a [`PulserOp`] operating point yields the duty-weighted
//! per-channel [`PulserDissipation`] breakdown, splitting the dynamic ½CV² loss between the device
//! output stage ([`OutputStage`]: on-resistance and saturation current of its charge and
//! discharge paths) and the series damping resistor so each is a correctly-weighted thermal
//! source, and flagging an edge whose load current the output cannot deliver (#1920).

use super::scheme::SwitchingScheme;

/// One switch path of a pulser output (the pull-up that charges the load or the pull-down that
/// discharges it): its on-resistance below saturation and the peak current it delivers (#1920).
///
/// The path is modelled as a resistor `r_on_ohm` whose current is clamped at `peak_current_a`,
/// the standard piecewise model of a MOSFET switch charging a capacitive load: saturated
/// (constant current) while the remaining step is large, linear (resistive) once
/// `i·(R_on + R_series)` falls below the clamp (Rabaey, Chandrakasan & Nikolić, *Digital
/// Integrated Circuits*, 2nd ed., §5.4, the saturated-then-linear charging of the load).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutputPath {
    /// On-resistance of the path below saturation (Ω).
    pub r_on_ohm: f64,
    /// Peak current the path delivers before it saturates (A); `f64::INFINITY` for a path
    /// modelled as a plain resistor.
    pub peak_current_a: f64,
}

impl OutputPath {
    /// A path of on-resistance `r_on_ohm` and saturation current `peak_current_a`.
    #[must_use]
    pub const fn new(r_on_ohm: f64, peak_current_a: f64) -> Self {
        Self {
            r_on_ohm,
            peak_current_a,
        }
    }

    /// A plain resistive path that never saturates.
    #[must_use]
    pub const fn resistive(r_on_ohm: f64) -> Self {
        Self::new(r_on_ohm, f64::INFINITY)
    }

    /// Current (A) an edge of `step_v` would draw at its start through this path and
    /// `r_series_ohm`, `ΔV/(R_on + R_series)`, if the path did not saturate; infinite with no
    /// resistance in the loop.
    #[must_use]
    pub fn demanded_current_a(self, step_v: f64, r_series_ohm: f64) -> f64 {
        let r = self.r_on_ohm + r_series_ohm;
        if r > 0.0 {
            step_v.abs() / r
        } else {
            f64::INFINITY
        }
    }

    /// Whether an edge of `step_v` through `r_series_ohm` asks this path for more than its peak
    /// current, so the path saturates and the edge is current-limited.
    #[must_use]
    pub fn saturates(self, step_v: f64, r_series_ohm: f64) -> bool {
        self.demanded_current_a(step_v, r_series_ohm) > self.peak_current_a
    }

    /// Fraction of one edge's `½·C·ΔV²` loss dissipated in the series resistor.
    ///
    /// Charging `C` by `ΔV` from a fixed rail dissipates `½·C·ΔV²` whatever the path. Below
    /// saturation the loop is resistive and the resistor takes `R_s/(R_on + R_s)` of it. A
    /// saturated path (`ΔV/(R_on + R_s) > I_sat`) first drives the constant current `I_sat`
    /// until the remaining step falls to `v₁ = I_sat·(R_on + R_s)`, during which the resistor
    /// takes `I_sat·R_s·C·(ΔV − v₁)`, then finishes resistively, the resistor taking
    /// `½·C·v₁²·R_s/(R_on + R_s)`; together `R_s·I_sat·(2ΔV − v₁)/ΔV²` of the edge loss, which
    /// equals `R_s/(R_on + R_s)` at the onset of saturation and falls as the step grows, the
    /// device taking the rest.
    #[must_use]
    pub fn series_share(self, step_v: f64, r_series_ohm: f64) -> f64 {
        let r = self.r_on_ohm + r_series_ohm;
        if r <= 0.0 {
            // Neither resistance specified: charge the whole edge loss to the device.
            return 0.0;
        }
        let step = step_v.abs();
        if !self.saturates(step, r_series_ohm) {
            return r_series_ohm / r;
        }
        let i_sat = self.peak_current_a;
        r_series_ohm * i_sat * (2.0 * step - i_sat * r) / (step * step)
    }
}

/// A pulser output stage: the path that charges the load (pull-up, `P`-channel or high side;
/// rising edges) and the one that discharges it (pull-down, `N`-channel, clamp or low side;
/// falling edges) (#1920).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutputStage {
    /// Charge path, taken by every rising edge.
    pub source: OutputPath,
    /// Discharge path, taken by every falling edge.
    pub sink: OutputPath,
}

impl OutputStage {
    /// A stage whose charge and discharge paths are both the plain resistor `r_on_ohm`, for an
    /// operating point not taken from a catalogued part ([`crate::sweep_driver_loss`],
    /// [`crate::compare_driver_ics_at`]).
    #[must_use]
    pub const fn resistive(r_on_ohm: f64) -> Self {
        Self {
            source: OutputPath::resistive(r_on_ohm),
            sink: OutputPath::resistive(r_on_ohm),
        }
    }

    /// The same stage with both on-resistances multiplied by `factor` (e.g. the hot `R_on` of
    /// [`crate::thermally_derated_efficiency`]); saturation currents are kept.
    #[must_use]
    pub fn with_r_on_scaled(self, factor: f64) -> Self {
        let scale = |p: OutputPath| OutputPath::new(p.r_on_ohm * factor, p.peak_current_a);
        Self {
            source: scale(self.source),
            sink: scale(self.sink),
        }
    }
}

/// Per-channel pulser dissipation breakdown (W), duty-cycle weighted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PulserDissipation {
    /// Total dynamic (charge/discharge) loss `D·f·C·V_pp²·k(N)` of the drive waveform
    /// ([`crate::dynamic_switching_loss_w`]), before the device/resistor split.
    pub dynamic_total: f64,
    /// Dynamic loss dissipated **in the device** (its on-resistance share of the series path).
    pub dynamic_device: f64,
    /// Dynamic loss dissipated **in the series (damping) resistor**.
    pub dynamic_series_r: f64,
    /// Gate-drive loss `D·Q_g·V_drv·f` (device-side).
    pub gate: f64,
    /// Reverse-recovery loss `D·Q_rr·V·f` (device-side clamp/body diode).
    pub recovery: f64,
    /// Total heat in the **device** = dynamic_device + gate + recovery.
    pub device_total: f64,
    /// Largest current an edge of the waveform asks of the output, `ΔV/(R_on + R_series)` over
    /// the charge and discharge paths, as if neither saturated (A); `ΔV` is
    /// [`SwitchingScheme::edge_step`] (#1920).
    pub peak_edge_current_a: f64,
    /// Whether either path saturates ([`OutputPath::saturates`]): the output cannot deliver the
    /// current the load asks for, so its edges are current-limited and the dynamic split above
    /// is the saturation-aware one (#1920).
    pub current_limited: bool,
}

/// Inputs describing one channel's pulser + load operating point.
#[derive(Debug, Clone, Copy)]
pub struct PulserOp {
    /// Drive (carrier) frequency, Hz.
    pub drive_hz: f64,
    /// Duty cycle `0..=1` — burst-on fraction (1.0 for CW).
    pub duty: f64,
    /// Load capacitance charged each cycle (transducer clamped C₀ + output cap), F.
    pub c_load_f: f64,
    /// Pulse voltage swing, V.
    pub v_pp: f64,
    /// Output-level scheme of the drive waveform: two-level (`C·V_pp²` per cycle), return-to-zero
    /// (`C·V_pp²/2`) or multi-level with charge recycling. A 3-level IC driven without
    /// return-to-zero is [`SwitchingScheme::TwoLevel`] here (#1846, #1875).
    pub scheme: SwitchingScheme,
    /// Device output stage: on-resistance and saturation current of the charge and discharge
    /// paths (#1920). A catalogued part's comes from its [`crate::DriveMode`].
    pub output: OutputStage,
    /// Series damping resistor, Ω.
    pub r_series_ohm: f64,
    /// Gate charge, C.
    pub q_g_c: f64,
    /// Gate-drive voltage, V.
    pub v_gate: f64,
    /// Clamp/body-diode reverse-recovery charge, C.
    pub q_rr_c: f64,
}

/// Derive the per-channel pulser dissipation from the operating point.
///
/// The dynamic loss depends on the drive waveform through [`PulserOp::scheme`]
/// ([`SwitchingScheme::dynamic_loss_w`]); with fewer than two levels it is `NaN`.
#[must_use]
pub fn pulser_dissipation(op: &PulserOp) -> PulserDissipation {
    let dynamic_total = op
        .scheme
        .dynamic_loss_w(op.c_load_f, op.v_pp, op.drive_hz, op.duty);
    // Rising edges go through the charge path and falling edges through the discharge path, and
    // every waveform here takes equal rising and falling steps, so each path dissipates half the
    // dynamic loss, split with the resistor by `OutputPath::series_share` (#1920).
    let step = op.scheme.edge_step(op.v_pp);
    let (source, sink) = (op.output.source, op.output.sink);
    let series_share = 0.5
        * (source.series_share(step, op.r_series_ohm) + sink.series_share(step, op.r_series_ohm));
    let dynamic_series_r = dynamic_total * series_share;
    let dynamic_device = dynamic_total - dynamic_series_r;
    let gate = op.duty * op.q_g_c * op.v_gate * op.drive_hz;
    let recovery = op.duty * op.q_rr_c * op.v_pp * op.drive_hz;
    PulserDissipation {
        dynamic_total,
        dynamic_device,
        dynamic_series_r,
        gate,
        recovery,
        device_total: dynamic_device + gate + recovery,
        peak_edge_current_a: source
            .demanded_current_a(step, op.r_series_ohm)
            .max(sink.demanded_current_a(step, op.r_series_ohm)),
        current_limited: source.saturates(step, op.r_series_ohm)
            || sink.saturates(step, op.r_series_ohm),
    }
}
