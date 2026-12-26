//! Adaptive Keller–Miksis free-bubble emission and adaptive Marmottant
//! coated-bubble emission. The linear monopole maps wall motion to a pressure
//! proxy at the observer. A completed free-bubble trace carries its accepted KM history;
//! high-Mach pressure amplitudes require separate physical validation.

use crate::acoustics::bubble_dynamics::encapsulated::ShellIntegrator;
use crate::acoustics::bubble_dynamics::keller_miksis::KmHistory;
use crate::acoustics::bubble_dynamics::{
    acoustic_pressure::PressureAmplitude, AdaptiveBubbleConfig, AdaptiveBubbleIntegrator,
    BubbleParameters, BubbleState, GasSpecies, KellerMiksisModel, MarmottantModel, ShellProperties,
};
use kwavers_core::constants::numerical::TWO_PI;

/// Inputs for a single-bubble adaptive Keller–Miksis emission simulation.
#[derive(Debug, Clone, Copy)]
pub struct BubbleDriveConfig {
    /// Equilibrium radius `m`.
    pub r0_m: f64,
    /// Ambient pressure `Pa`.
    pub p0_pa: f64,
    /// Liquid density [kg/m³].
    pub rho: f64,
    /// Liquid sound speed [m/s].
    pub c_liquid: f64,
    /// Dynamic viscosity [Pa·s].
    pub mu: f64,
    /// Surface tension [N/m].
    pub sigma: f64,
    /// Vapour pressure `Pa`.
    pub pv: f64,
    /// Gas adiabatic index.
    pub gamma: f64,
    /// Drive frequency `Hz`.
    pub drive_freq_hz: f64,
    /// Peak acoustic drive pressure.
    pub drive_amp_pa: PressureAmplitude,
    /// Number of drive cycles to simulate.
    pub n_cycles: f64,
    /// Output samples (uniform grid over the simulated window).
    pub n_out: usize,
    /// Observation distance for the far-field emission `m`.
    pub r_obs_m: f64,
    /// Enable gas thermodynamics + mass transfer (slower, more physical).
    pub thermal_effects: bool,
}

/// Result of an adaptive Keller–Miksis emission simulation.
#[derive(Debug, Clone)]
pub struct BubbleEmissionTrace {
    /// Output time grid `s`.
    pub time: Vec<f64>,
    /// Bubble radius `R(t)` `m`.
    pub radius: Vec<f64>,
    /// Wall velocity `Ṙ(t)` [m/s].
    pub wall_velocity: Vec<f64>,
    /// Far-field emitted pressure `p_sc(t)` `Pa`.
    pub emission: Vec<f64>,
    /// Maximum compression ratio `R₀/R_min` reached.
    pub max_compression: f64,
    /// Maximum wall Mach number reached.
    pub max_mach: f64,
    /// Accepted adaptive KM history, including sub-output-grid Mach excursions.
    /// None for the shell model or a simulation without an accepted step.
    pub km_history: Option<KmHistory>,
    /// Number of inertial collapse events detected.
    pub collapse_count: u32,
    /// `true` if the adaptive integrator reached `t_end` without failing.
    pub converged: bool,
}

fn gas_species_for_gamma(gamma: f64) -> GasSpecies {
    if (gamma - GasSpecies::Air.gamma()).abs() <= 1e-12 {
        GasSpecies::Air
    } else {
        GasSpecies::Custom {
            gamma,
            molecular_weight: GasSpecies::Air.molecular_weight(),
        }
    }
}

fn build_params(cfg: &BubbleDriveConfig) -> BubbleParameters {
    BubbleParameters {
        r0: cfg.r0_m,
        p0: cfg.p0_pa,
        rho_liquid: cfg.rho,
        c_liquid: cfg.c_liquid,
        mu_liquid: cfg.mu,
        sigma: cfg.sigma,
        pv: cfg.pv,
        gas_species: gas_species_for_gamma(cfg.gamma),
        gamma: cfg.gamma,
        driving_frequency: cfg.drive_freq_hz,
        driving_amplitude: cfg.drive_amp_pa,
        initial_gas_pressure: cfg.p0_pa,
        use_compressibility: true,
        use_thermal_effects: cfg.thermal_effects,
        use_mass_transfer: cfg.thermal_effects,
        ..BubbleParameters::default()
    }
}

/// Simulate the far-field acoustic emission of one bubble under sinusoidal
/// drive, using the production adaptive Keller–Miksis integrator.
///
/// The drive is `p_ac(t) = drive_amp·sin(ωt)` with `dp/dt = drive_amp·ω·cos(ωt)`,
/// held constant across each output step (chosen ≤ period/200) while the
/// integrator sub-cycles internally. At each output sample the exact wall
/// acceleration is evaluated to form the emission. If the integrator fails to
/// converge (e.g. a collapse stiffer than `dt_min` resolves), the trace is
/// returned truncated with `converged = false`.
#[must_use]
pub fn simulate_bubble_emission(cfg: &BubbleDriveConfig) -> BubbleEmissionTrace {
    let n_out = cfg.n_out.max(2);
    let mut trace = BubbleEmissionTrace {
        time: Vec::with_capacity(n_out),
        radius: Vec::with_capacity(n_out),
        wall_velocity: Vec::with_capacity(n_out),
        emission: Vec::with_capacity(n_out),
        max_compression: 1.0,
        max_mach: 0.0,
        km_history: None,
        collapse_count: 0,
        converged: true,
    };
    if !(cfg.drive_freq_hz > 0.0
        && cfg.r0_m > 0.0
        && cfg.n_cycles > 0.0
        && cfg.r_obs_m > 0.0
        && cfg.c_liquid.is_finite()
        && cfg.c_liquid > 0.0
        && cfg.gamma.is_finite()
        && cfg.gamma > 0.0)
    {
        trace.converged = false;
        return trace;
    }

    let params = build_params(cfg);
    let model = KellerMiksisModel::new(params.clone());
    let period = 1.0 / cfg.drive_freq_hz;
    let base_cfg = AdaptiveBubbleConfig::default();
    // Cap the main step so the externally-held p_ac(t) tracks the sinusoid; the
    // adaptive sub-stepper still refines within each main step at collapse.
    let int_cfg = AdaptiveBubbleConfig {
        dt_max: (period / 200.0)
            .min(base_cfg.dt_max)
            .max(base_cfg.dt_min * 10.0),
        ..base_cfg
    };
    let mut integrator = AdaptiveBubbleIntegrator::new(&model, int_cfg);

    let mut state = BubbleState::new(&params);
    let omega = TWO_PI * cfg.drive_freq_hz;
    let t_end = cfg.n_cycles * period;
    let dt_main = t_end / (n_out as f64 - 1.0);

    // The tone is synthesised from the typed amplitude at this
    // boundary; the integrator takes the instantaneous pair.
    let drive = |t: f64| cfg.drive_amp_pa.sample(omega, t, 0.0);

    // Record the initial (equilibrium) sample.
    let push_sample = |trace: &mut BubbleEmissionTrace, t: f64, st: &BubbleState, rddot: f64| {
        trace.time.push(t);
        trace.radius.push(st.radius);
        trace.wall_velocity.push(st.wall_velocity);
        trace.emission.push(
            cfg.rho * st.radius / cfg.r_obs_m
                * 2.0_f64.mul_add(st.wall_velocity * st.wall_velocity, st.radius * rddot),
        );
    };

    let (p0_ac, dp0) = drive(0.0);
    let Ok(r0ddot) = model.calculate_acceleration(&mut state, p0_ac, dp0, 0.0) else {
        trace.converged = false;
        return trace;
    };
    push_sample(&mut trace, 0.0, &state, r0ddot);

    for i in 1..n_out {
        let t0 = (i as f64 - 1.0) * dt_main;
        let t1 = i as f64 * dt_main;
        let (p_ac, dp_dt) = drive(t0);
        if integrator
            .integrate_adaptive(&mut state, p_ac, dp_dt, dt_main, t0)
            .is_err()
            || !state.radius.is_finite()
            || !state.wall_velocity.is_finite()
        {
            trace.converged = false;
            break;
        }
        // Exact wall acceleration at the output instant for the emission.
        let (p_ac1, dp1) = drive(t1);
        let Ok(rddot) = model.calculate_acceleration(&mut state, p_ac1, dp1, t1) else {
            trace.converged = false;
            break;
        };
        push_sample(&mut trace, t1, &state, rddot);

        trace.max_compression = trace.max_compression.max(state.compression_ratio);

        trace.collapse_count = trace.collapse_count.max(state.collapse_count);
    }
    trace.km_history = state.km_history;
    if let Some(history) = state.km_history {
        trace.max_mach = history.max_mach.0.abs().max(history.min_mach.0.abs());
    }
    trace
}

/// Inputs for a coated (encapsulated) microbubble emission simulation.
#[derive(Debug, Clone, Copy)]
pub struct ShellDriveConfig {
    /// Equilibrium radius `m`.
    pub r0_m: f64,
    /// Ambient pressure `Pa`.
    pub p0_pa: f64,
    /// Liquid density [kg/m³].
    pub rho: f64,
    /// Liquid sound speed [m/s].
    pub c_liquid: f64,
    /// Liquid dynamic viscosity [Pa·s].
    pub mu: f64,
    /// Gas adiabatic index.
    pub gamma: f64,
    /// Drive frequency `Hz`.
    pub drive_freq_hz: f64,
    /// Peak acoustic drive pressure.
    pub drive_amp_pa: PressureAmplitude,
    /// Number of drive cycles to simulate.
    pub n_cycles: f64,
    /// Grid points per drive cycle that the output samples are picked from.
    /// The integrator chooses its own steps between samples.
    pub steps_per_cycle: usize,
    /// Output samples.
    pub n_out: usize,
    /// Observation distance for the far-field emission `m`.
    pub r_obs_m: f64,
    /// Shell elastic compression modulus χ [N/m] (lipid ≈ 0.5–1.0).
    pub chi: f64,
    /// Shell shear viscosity [Pa·s] (lipid ≈ 0.5).
    pub shell_viscosity: f64,
    /// Shell thickness `m` (lipid ≈ 3 nm).
    pub shell_thickness: f64,
    /// Initial (unstressed) shell surface tension [N/m].
    pub sigma_initial: f64,
}

/// Simulate the acoustic emission of a *coated* (encapsulated) microbubble via
/// the Marmottant shell model.
///
/// The lipid/protein shell's buckling (R < R_buckling, σ→0) and rupture
/// (R > R_rupture, σ→σ_water) make the surface tension a piecewise-nonlinear
/// function of radius — the mechanism that lets clinical contrast microbubbles
/// emit a **subharmonic** at low drive pressures, which a free (uncoated) bubble
/// does not. The shell-damped Rayleigh–Plesset dynamics are integrated with the
/// error-controlled Dormand–Prince 5(4) pair, because a fixed explicit step
/// that resolves the drive loses stability at an inertial collapse, where the
/// compressed gas is stiff: the wall then responds at
/// `ω = √((3γ + 1)·p_gas/(ρR²))`. The emitted far-field pressure
/// `p_sc = ρ R/r_obs·(2Ṙ² + R R̈)` is recorded on a uniform output grid.
/// The harmonic / subharmonic / broadband content is emergent. If a step cannot
/// meet the error tolerance, the trace ends there with `converged = false`.
///
/// The trace is empty, with `converged = false`, unless the drive frequency,
/// radius, cycle count, sound speed, exponent and observation distance are
/// positive and finite, the
/// drive amplitude is finite and `steps_per_cycle` is not zero.
#[must_use]
pub fn simulate_coated_bubble_emission(cfg: &ShellDriveConfig) -> BubbleEmissionTrace {
    let mut trace = BubbleEmissionTrace {
        time: Vec::new(),
        radius: Vec::new(),
        wall_velocity: Vec::new(),
        emission: Vec::new(),
        max_compression: 1.0,
        max_mach: 0.0,
        km_history: None,
        collapse_count: 0,
        converged: true,
    };
    let positive = [
        cfg.drive_freq_hz,
        cfg.r0_m,
        cfg.n_cycles,
        cfg.r_obs_m,
        cfg.gamma,
        cfg.c_liquid,
    ];
    if !positive.iter().all(|x| x.is_finite() && *x > 0.0)
        || !cfg.drive_amp_pa.as_pascals().is_finite()
        || cfg.steps_per_cycle == 0
    {
        trace.converged = false;
        return trace;
    }

    let n_out = cfg.n_out.max(2);
    let n_total = (cfg.n_cycles * cfg.steps_per_cycle as f64).round().max(1.0) as usize;
    // Output stride: record ~n_out evenly-spaced samples of the fine grid.
    let stride = (n_total / n_out).max(1);

    // The stride rounds down and the endpoint is always appended.
    // Reserve exactly once per output, including non-divisible grids.
    let Some(count) = n_total.div_ceil(stride).checked_add(1) else {
        trace.converged = false;
        return trace;
    };
    if trace.time.try_reserve_exact(count).is_err()
        || trace.radius.try_reserve_exact(count).is_err()
        || trace.wall_velocity.try_reserve_exact(count).is_err()
        || trace.emission.try_reserve_exact(count).is_err()
    {
        trace.converged = false;
        return trace;
    }

    let params = BubbleParameters {
        r0: cfg.r0_m,
        p0: cfg.p0_pa,
        rho_liquid: cfg.rho,
        c_liquid: cfg.c_liquid,
        mu_liquid: cfg.mu,
        gas_species: gas_species_for_gamma(cfg.gamma),
        gamma: cfg.gamma,
        driving_frequency: cfg.drive_freq_hz,
        driving_amplitude: cfg.drive_amp_pa,
        initial_gas_pressure: cfg.p0_pa,
        ..BubbleParameters::default()
    };
    let shell = ShellProperties {
        shear_viscosity: cfg.shell_viscosity,
        thickness: cfg.shell_thickness,
        sigma_initial: cfg.sigma_initial,
        ..ShellProperties::lipid_shell()
    };
    let mut scratch = BubbleState::new(&params);
    let model = MarmottantModel::new(params, shell, cfg.chi);

    let period = 1.0 / cfg.drive_freq_hz;
    let dt = period / cfg.steps_per_cycle as f64;
    // The shell model takes the INSTANTANEOUS acoustic pressure, so the tone
    // p(t) = amp·sin(ωt) is synthesised here from the drive amplitude
    // (see the drive contract on `EncapsulatedShellModel::acceleration`).
    let omega = TWO_PI * cfg.drive_freq_hz;
    let drive = |t: f64| cfg.drive_amp_pa.instantaneous_at(omega, t, 0.0);
    let Ok(mut integrator) = ShellIntegrator::new(&model, drive, period) else {
        trace.converged = false;
        return trace;
    };

    // Both output ratios are monotonic for positive radius and sound speed.
    // Reduce the raw extrema first to avoid two divisions per sample.
    let mut min_radius = cfg.r0_m;
    let mut peak_speed = 0.0_f64;
    let samples = (0..n_total).step_by(stride).chain([n_total]);
    for t in samples.map(|step| step as f64 * dt) {
        // Reject physically impossible excursions; truncate rather than emit
        // a spurious singular spike.
        let Some((r, v)) = integrator
            .state_at(t)
            .ok()
            .filter(|(r, v)| (cfg.r0_m * 1.0e-3..=cfg.r0_m * 1.0e3).contains(r) && v.is_finite())
        else {
            trace.converged = false;
            break;
        };
        scratch.radius = r;
        scratch.wall_velocity = v;
        let Ok(a) = model.calculate_acceleration(&mut scratch, drive(t), t) else {
            trace.converged = false;
            break;
        };
        trace.time.push(t);
        trace.radius.push(r);
        trace.wall_velocity.push(v);
        trace
            .emission
            .push(cfg.rho * r / cfg.r_obs_m * 2.0_f64.mul_add(v * v, r * a));
        min_radius = min_radius.min(r);
        peak_speed = peak_speed.max(v.abs());
    }
    trace.max_compression = cfg.r0_m / min_radius;
    trace.max_mach = peak_speed / cfg.c_liquid;
    trace
}
