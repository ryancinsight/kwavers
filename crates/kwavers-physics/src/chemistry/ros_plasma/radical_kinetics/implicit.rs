//! Stiff aqueous reaction integration using Horae's implicit Euler kernel.
//! Step doubling controls the local error; a nonnegative Richardson
//! extrapolate is accepted when available. No concentration clipping is used.

use super::{mass_action_si, ROSSpecies, RadicalKinetics};
use aequitas::systems::si::quantities::{MolarConcentration, Time};
use horae::integration::{step_implicit_into, BackwardEuler, ImplicitWorkspace};
use horae::system::{ExplicitSystem, ImplicitSystem};
use horae::time::{Instant, StepSize};

/// Number of tracked aqueous species.
pub const ROS_SPECIES_COUNT: usize = ROSSpecies::ALL.len();
const N: usize = ROS_SPECIES_COUNT;
const ATOL: f64 = 1e-12;
const RTOL: f64 = 1e-6;
const NEWTON_TOL: f64 = 1e-15;
const MAX_ATTEMPTS: usize = 100_000;

/// Failure to integrate a chemically valid state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AqueousIntegrationError {
    /// A time, concentration, or environmental input was invalid.
    #[error("invalid aqueous reaction input")]
    InvalidInput,
    /// The implicit solver supports integer mass-action orders one through three.
    #[error("unsupported aqueous reaction order or stoichiometry")]
    UnsupportedReaction,
    /// The provider workspace could not be constructed.
    #[error("unable to construct implicit workspace")]
    Workspace,
    /// The reaction evaluation was not finite.
    #[error("nonfinite aqueous reaction evaluation")]
    NonFiniteEvaluation,
    /// The adaptive integrator could not complete the requested interval.
    #[error("aqueous integration step limit exceeded")]
    StepLimit,
}

/// Counts for the adaptive implicit integration.
#[derive(Debug, Default, Clone, Copy)]
pub struct AqueousIntegrationStats {
    /// Accepted steps.
    pub accepted: usize,
    /// Rejected trials.
    pub rejected: usize,
    /// Accepted steps using Richardson extrapolation.
    pub extrapolated: usize,
    /// Exact isolated-channel advances (no implicit step required).
    pub exact: usize,
}

/// Reusable implicit workspace for the aqueous reaction system.
pub struct AqueousReactionIntegrator {
    workspace: ImplicitWorkspace<f64>,
    coefficients: Vec<f64>,
}

fn valid_nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

impl AqueousReactionIntegrator {
    /// Constructs a reusable integration workspace.
    ///
    /// # Errors
    /// Returns an error if the provider cannot allocate its workspace.
    pub fn new() -> Result<Self, AqueousIntegrationError> {
        Ok(Self {
            workspace: ImplicitWorkspace::new(N).map_err(|_| AqueousIntegrationError::Workspace)?,
            coefficients: Vec::new(),
        })
    }

    /// Integrates a cell with fixed environmental reservoirs over this interval.
    ///
    /// Concentrations are committed only after the complete interval succeeds.
    ///
    /// # Errors
    /// Returns an error for invalid input, unsupported kinetics, or failed
    /// convergence within the adaptive step budget.
    pub fn advance(
        &mut self,
        kinetics: &RadicalKinetics,
        state: &mut [MolarConcentration; N],
        dt: Time,
    ) -> Result<AqueousIntegrationStats, AqueousIntegrationError> {
        let duration = dt.into_base();
        let mut current = (*state).map(|value| value.into_base());
        if !valid_nonnegative(duration)
            || !current.iter().copied().all(valid_nonnegative)
            || !kinetics.ph.is_finite()
            || !kinetics.temperature.is_finite()
            || kinetics.temperature <= 0.0
            || !valid_nonnegative(kinetics.reservoirs.oxygen.into_base())
            || !valid_nonnegative(kinetics.reservoirs.carbon_dioxide.into_base())
            || !valid_nonnegative(kinetics.reservoirs.active_sod.into_base())
        {
            return Err(AqueousIntegrationError::InvalidInput);
        }
        self.coefficients.clear();
        for reaction in &kinetics.reactions {
            let order: f64 = reaction.reactants.iter().map(|(_, n)| *n).sum();
            if !(1.0..=3.0).contains(&order)
                || reaction
                    .reactants
                    .iter()
                    .any(|(_, n)| !n.is_finite() || *n <= 0.0 || n.fract() != 0.0)
                || reaction
                    .products
                    .iter()
                    .any(|(_, n)| !valid_nonnegative(*n))
            {
                return Err(AqueousIntegrationError::UnsupportedReaction);
            }
            let coefficient = kinetics.si_rate_constant(reaction);
            if !valid_nonnegative(coefficient) {
                return Err(AqueousIntegrationError::InvalidInput);
            }
            self.coefficients.push(coefficient);
        }
        let mut stats = AqueousIntegrationStats::default();
        if duration == 0.0 || current.iter().all(|value| *value == 0.0) {
            return Ok(stats);
        }
        if let Some(next) = exact_isolated_channel(kinetics, &self.coefficients, &current, duration)
        {
            *state = next.map(MolarConcentration::from_base);
            stats.accepted = 1;
            stats.exact = 1;
            return Ok(stats);
        }
        let system = CellSystem {
            kinetics,
            coefficients: &self.coefficients,
        };
        let mut remaining = duration;
        let mut proposed = duration;
        let mut coarse = [0.0; N];
        let mut midpoint = [0.0; N];
        let mut fine = [0.0; N];
        for _ in 0..MAX_ATTEMPTS {
            let h = proposed.min(remaining);
            if h <= 0.0 || remaining - h == remaining {
                return Err(AqueousIntegrationError::StepLimit);
            }
            let ok = implicit_step(&system, &mut self.workspace, &current, h, &mut coarse)
                && implicit_step(
                    &system,
                    &mut self.workspace,
                    &current,
                    0.5 * h,
                    &mut midpoint,
                )
                && implicit_step(&system, &mut self.workspace, &midpoint, 0.5 * h, &mut fine);
            let error = if ok {
                fine.iter()
                    .zip(coarse)
                    .map(|(f, c)| (f - c).abs() / (ATOL + RTOL * f.abs().max(c.abs())))
                    .fold(0.0_f64, f64::max)
            } else {
                f64::INFINITY
            };
            if error.is_finite() && error <= 1.0 {
                let rich = std::array::from_fn(|i| fine[i] + (fine[i] - coarse[i]));
                if rich.iter().copied().all(valid_nonnegative) {
                    current = rich;
                    stats.extrapolated += 1;
                } else {
                    current = fine;
                }
                stats.accepted += 1;
                remaining -= h;
                if remaining <= 0.0 {
                    *state = current.map(MolarConcentration::from_base);
                    return Ok(stats);
                }
            } else {
                stats.rejected += 1;
            }
            let factor = if error == 0.0 {
                5.0
            } else if error.is_finite() {
                (0.9 / error.sqrt()).clamp(0.2, 5.0)
            } else {
                0.2
            };
            proposed = h * factor;
        }
        Err(AqueousIntegrationError::StepLimit)
    }
}

// A positive-concentration support closure proves that the only reachable
// reaction is isolated (including any species it produces). This is a
// sufficient condition, not a test of instantaneous rate magnitude.
fn exact_isolated_channel(
    kinetics: &RadicalKinetics,
    coefficients: &[f64],
    state: &[f64; N],
    duration: f64,
) -> Option<[f64; N]> {
    let mut reachable = state.map(|c| c > 0.0);
    let mut active = None;
    loop {
        let mut changed = false;
        for (i, (reaction, &k)) in kinetics.reactions.iter().zip(coefficients).enumerate() {
            if k == 0.0 || !reaction.reactants.iter().all(|(s, _)| reachable[s.index()]) {
                continue;
            }
            if active.is_some_and(|previous| previous != i) {
                return None;
            }
            active = Some(i);
            for &(species, amount) in &reaction.products {
                if amount > 0.0 && !reachable[species.index()] {
                    reachable[species.index()] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let Some(index) = active else {
        return Some(*state);
    };
    let reaction = &kinetics.reactions[index];
    let [(species, order)] = reaction.reactants.as_slice() else {
        return None;
    };
    if reaction
        .products
        .iter()
        .any(|(s, amount)| s == species && *amount > 0.0)
    {
        return None;
    }
    let c0 = state[species.index()];
    let k = coefficients[index];
    let kt = k * duration;
    if !kt.is_finite() {
        return None;
    }
    let (remaining, consumed) = if *order == 1.0 {
        (c0 * (-kt).exp(), -c0 * (-kt).exp_m1())
    } else if *order == 2.0 {
        let x = (kt * c0) * 2.0;
        if !x.is_finite() {
            return None;
        }
        (c0 / (1.0 + x), c0 * (x / (1.0 + x)))
    } else {
        return None;
    };
    let extent = consumed / *order;
    let mut result = *state;
    result[species.index()] = remaining;
    for &(product, amount) in &reaction.products {
        result[product.index()] = amount.mul_add(extent, result[product.index()]);
    }
    result
        .iter()
        .copied()
        .all(valid_nonnegative)
        .then_some(result)
}

fn implicit_step(
    system: &CellSystem<'_>,
    workspace: &mut ImplicitWorkspace<f64>,
    state: &[f64; N],
    h: f64,
    output: &mut [f64; N],
) -> bool {
    let Ok(time) = Instant::new(Time::from_base(0.0)) else {
        return false;
    };
    let Ok(step) = StepSize::new(Time::from_base(h)) else {
        return false;
    };
    step_implicit_into(
        system,
        BackwardEuler,
        time,
        step,
        state,
        output,
        workspace,
        horae::integration::ResidualTolerance::absolute(NEWTON_TOL),
    )
    .is_ok()
        && output.iter().copied().all(valid_nonnegative)
}

struct CellSystem<'a> {
    kinetics: &'a RadicalKinetics,
    coefficients: &'a [f64],
}

impl ExplicitSystem<f64> for CellSystem<'_> {
    type Error = AqueousIntegrationError;

    fn evaluate(
        &self,
        _time: Instant<f64>,
        state: &[f64],
        derivative: &mut [f64],
    ) -> Result<(), Self::Error> {
        if state.len() != N || derivative.len() != N {
            return Err(AqueousIntegrationError::InvalidInput);
        }
        derivative.fill(0.0);
        for (reaction, &coefficient) in self.kinetics.reactions.iter().zip(self.coefficients) {
            let extent = mass_action_si(
                reaction,
                coefficient,
                |species| state[species.index()],
                None,
            );
            for &(species, amount) in &reaction.reactants {
                derivative[species.index()] -= amount * extent;
            }
            for &(species, amount) in &reaction.products {
                derivative[species.index()] += amount * extent;
            }
        }
        if derivative.iter().all(|value| value.is_finite()) {
            Ok(())
        } else {
            Err(AqueousIntegrationError::NonFiniteEvaluation)
        }
    }
}

impl ImplicitSystem<f64> for CellSystem<'_> {
    fn jacobian(
        &self,
        _time: Instant<f64>,
        state: &[f64],
        jacobian: &mut [f64],
    ) -> Result<(), Self::Error> {
        if state.len() != N || jacobian.len() != N * N {
            return Err(AqueousIntegrationError::InvalidInput);
        }
        jacobian.fill(0.0);
        for (reaction, &coefficient) in self.kinetics.reactions.iter().zip(self.coefficients) {
            for (position, &(reactant, _)) in reaction.reactants.iter().enumerate() {
                let d_extent = mass_action_si(
                    reaction,
                    coefficient,
                    |species| state[species.index()],
                    Some(position),
                );
                let column = reactant.index();
                for &(species, amount) in &reaction.reactants {
                    jacobian[species.index() * N + column] -= amount * d_extent;
                }
                for &(species, amount) in &reaction.products {
                    jacobian[species.index() * N + column] += amount * d_extent;
                }
            }
        }
        if jacobian.iter().all(|value| value.is_finite()) {
            Ok(())
        } else {
            Err(AqueousIntegrationError::NonFiniteEvaluation)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn isolated(name: &str) -> RadicalKinetics {
        let mut kinetics = RadicalKinetics::new(7.0, 298.15);
        kinetics.reactions.retain(|reaction| reaction.name == name);
        assert_eq!(kinetics.reactions.len(), 1);
        kinetics
    }

    fn initial(species: ROSSpecies) -> [MolarConcentration; N] {
        let mut state = [MolarConcentration::from_base(0.0); N];
        state[species.index()] = MolarConcentration::from_base(1e-3);
        state
    }

    #[test]
    fn nitric_oxide_autoxidation_analytic_half_life() {
        let kinetics = isolated("NO autoxidation");
        let mut state = initial(ROSSpecies::NitricOxide);
        let mut solver = AqueousReactionIntegrator::new().unwrap();
        // Independent analytic solution: c(t)=c0/(1+4*k*[O2]*c0*t),
        // with the concentrations in M, not mol/m³.
        let t_half = 1.0 / (4.0 * 2.1e6 * 260e-6 * 1e-6);
        let stats = solver
            .advance(&kinetics, &mut state, Time::from_base(t_half))
            .unwrap();
        assert_eq!(stats.exact, 1);
        assert!((state[ROSSpecies::NitricOxide.index()].into_base() / 1e-3 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn singlet_oxygen_single_first_order_sink() {
        let kinetics = RadicalKinetics::new(7.0, 298.15);
        let mut state = initial(ROSSpecies::SingletOxygen);
        let mut solver = AqueousReactionIntegrator::new().unwrap();
        let t = 5e-6;
        let stats = solver
            .advance(&kinetics, &mut state, Time::from_base(t))
            .unwrap();
        assert_eq!(stats.exact, 1);
        let expected = (-2.9e5_f64 * t).exp();
        assert!(
            (state[ROSSpecies::SingletOxygen.index()].into_base() / 1e-3 - expected).abs() < 1e-6
        );
    }

    #[test]
    fn coupled_no_superoxide_preserves_stoichiometry() {
        let kinetics = isolated("NO-superoxide coupling");
        let mut state = initial(ROSSpecies::NitricOxide);
        state[ROSSpecies::Superoxide.index()] = MolarConcentration::from_base(1e-3);
        let mut solver = AqueousReactionIntegrator::new().unwrap();
        solver
            .advance(&kinetics, &mut state, Time::from_base(1e-3))
            .unwrap();
        let no = state[ROSSpecies::NitricOxide.index()].into_base();
        let superoxide = state[ROSSpecies::Superoxide.index()].into_base();
        let product = state[ROSSpecies::Peroxynitrite.index()].into_base();
        assert!((no / 1e-3 - 1.0 / 7.7).abs() < 1e-6);
        assert!((no - superoxide).abs() < 1e-12);
        assert!((no + product - 1e-3).abs() < 1e-10);
    }

    #[test]
    fn invalid_environment_leaves_state_unchanged() {
        let mut kinetics = isolated("NO autoxidation");
        kinetics.reservoirs.oxygen = MolarConcentration::from_base(-1.0);
        let mut state = initial(ROSSpecies::NitricOxide);
        let mut solver = AqueousReactionIntegrator::new().unwrap();
        let before = state;
        assert!(solver
            .advance(&kinetics, &mut state, Time::from_base(1.0))
            .is_err());
        assert_eq!(before.map(|v| v.into_base()), state.map(|v| v.into_base()));
    }

    #[test]
    fn reachable_products_prevent_incorrect_isolated_shortcut() {
        let kinetics = RadicalKinetics::new(7.0, 298.15);
        let mut state = initial(ROSSpecies::AtomicHydrogen);
        let mut solver = AqueousReactionIntegrator::new().unwrap();
        let stats = solver
            .advance(&kinetics, &mut state, Time::from_base(1e-6))
            .unwrap();
        assert_eq!(stats.exact, 0);
        assert!(state[ROSSpecies::Superoxide.index()].into_base() > 0.0);
    }

    #[test]
    fn first_order_exact_path_preserves_product_and_tiny_loss() {
        let mut kinetics = isolated("Hydrogen oxygen reaction");
        kinetics.reactions[0].rate_constant = 1.0;
        let mut state = initial(ROSSpecies::AtomicHydrogen);
        let mut solver = AqueousReactionIntegrator::new().unwrap();
        let dt = 1e-12;
        let stats = solver
            .advance(&kinetics, &mut state, Time::from_base(dt))
            .unwrap();
        assert_eq!(stats.exact, 1);
        // k_eff = 260e-6 / s, so product is 2.6e-19 mol/m³.
        assert!(
            (state[ROSSpecies::HydroperoxylRadical.index()].into_base() / 2.6e-19 - 1.0).abs()
                < 1e-12
        );
    }

    #[test]
    fn zero_state_analytic_jacobian_matches_centered_difference() {
        let kinetics = RadicalKinetics::new(7.4, 298.15);
        let coefficients: Vec<_> = kinetics
            .reactions
            .iter()
            .map(|r| kinetics.si_rate_constant(r))
            .collect();
        let system = CellSystem {
            kinetics: &kinetics,
            coefficients: &coefficients,
        };
        let time = Instant::new(Time::from_base(0.0)).unwrap();
        let mut state = [0.0; N];
        state[ROSSpecies::NitricOxide.index()] = 1e-3;
        let mut jacobian = [0.0; N * N];
        system.jacobian(time, &state, &mut jacobian).unwrap();
        let delta = 1e-9;
        for column in 0..N {
            let mut plus = state;
            let mut minus = state;
            plus[column] += delta;
            minus[column] -= delta;
            let mut f_plus = [0.0; N];
            let mut f_minus = [0.0; N];
            system.evaluate(time, &plus, &mut f_plus).unwrap();
            system.evaluate(time, &minus, &mut f_minus).unwrap();
            for row in 0..N {
                let numerical = (f_plus[row] - f_minus[row]) / (2.0 * delta);
                let analytical = jacobian[row * N + column];
                assert!((numerical - analytical).abs() < 1e-7 * analytical.abs().max(1.0));
            }
        }
    }

    #[test]
    fn stiff_superoxide_pool_conserves_radical_equivalents() {
        let kinetics = RadicalKinetics::new(7.0, 298.15);
        let mut solver = AqueousReactionIntegrator::new().unwrap();
        let mut state = initial(ROSSpecies::Superoxide);
        let stats = solver
            .advance(&kinetics, &mut state, Time::from_base(1.0))
            .unwrap();
        let superoxide = state[ROSSpecies::Superoxide.index()].into_base();
        let hydroperoxyl = state[ROSSpecies::HydroperoxylRadical.index()].into_base();
        let peroxide = state[ROSSpecies::HydrogenPeroxide.index()].into_base();
        // Independent equilibrium-pool approximation: k_eff = 6.044e5 M^-1 s^-1.
        // The small tolerance allows the finite-rate protonation transient.
        let expected_pool = 1e-3 / (1.0 + 2.0 * 6.044e5 * 1e-6);
        assert!(((superoxide + hydroperoxyl) / expected_pool - 1.0).abs() < 5e-4);
        assert!(((superoxide + hydroperoxyl + 2.0 * peroxide) / 1e-3 - 1.0).abs() < 1e-7);
        assert_eq!(stats.exact, 0);
        assert!(stats.accepted < 20_000);
    }

    // This manual release-mode test deliberately makes no wall-clock pass
    // claim: shared CI runners are unsuitable for a controlled timing gate.
    #[test]
    #[ignore = "manual native performance measurement"]
    fn benchmark_aqueous_reaction_paths() {
        use std::hint::black_box;
        use std::time::Instant as WallClock;

        let kinetics = RadicalKinetics::new(7.0, 298.15);
        let mut solver = AqueousReactionIntegrator::new().unwrap();
        for (species, duration, repetitions) in [
            (ROSSpecies::NitricOxide, 1.0, 10_000),
            (ROSSpecies::SingletOxygen, 5e-6, 10_000),
            (ROSSpecies::Superoxide, 1.0, 10),
            (ROSSpecies::AtomicHydrogen, 1e-6, 10),
        ] {
            let mut samples = Vec::with_capacity(5);
            let mut steps = 0;
            let mut exact = 0;
            let mut rejected = 0;
            // Warm the workspace before measuring.
            let mut state = initial(species);
            solver
                .advance(&kinetics, &mut state, Time::from_base(duration))
                .unwrap();
            for _ in 0..5 {
                let start = WallClock::now();
                for _ in 0..repetitions {
                    let mut state = initial(species);
                    let stats = solver
                        .advance(&kinetics, &mut state, Time::from_base(duration))
                        .unwrap();
                    steps = stats.accepted;
                    exact = stats.exact;
                    rejected = stats.rejected;
                    black_box(state);
                }
                samples.push(start.elapsed().as_secs_f64() / f64::from(repetitions));
            }
            samples.sort_by(f64::total_cmp);
            eprintln!("{species:?}: median seconds/cell={:.9e}, accepted={steps}, rejected={rejected}, exact={exact}", samples[2]);
        }
    }
}
