//! Eckart acoustic streaming model.
//!
//! ## Mathematical foundation
//!
//! Eckart (1948) showed that a sound wave attenuated by viscous and
//! thermal losses transfers momentum to the fluid at a rate
//!
//! ```text
//! F_streaming = (2 α / c) · I   [N/m³]
//! ```
//!
//! where `α` is the amplitude absorption coefficient (Np/m), `c` is the
//! local sound speed, and `I = ⟨p²⟩ / (ρ c)` is the time-averaged
//! acoustic intensity for a progressive plane wave (Hamilton & Blackstock
//! 1998, eq. 2.27). The driving force therefore consumes the
//! **cycle-averaged mean-square pressure** `⟨p²⟩`, never an instantaneous
//! pressure sample:
//!
//! ```text
//! F_streaming = 2 α · ⟨p²⟩ / (ρ c²)   [N/m³]
//! ```
//!
//! In the strongly-damped, low-Reynolds-number Eckart regime the steady
//! streaming velocity satisfies a Stokes balance
//!
//! ```text
//! μ ∇² v_s = −F_streaming
//! ```
//!
//! whose magnitude scales as
//!
//! ```text
//! |v_s| ~ F_streaming · L² / μ
//! ```
//!
//! for a specified physical characteristic flow length `L` (e.g. a channel
//! radius). It is not a mesh spacing. This local scalar relaxation is a
//! reduced-order estimate, not a spatial Stokes or Navier–Stokes solution. The transient approach to that
//! steady state follows the unsteady Stokes balance
//! `ρ ∂v/∂t = μ ∇²v + F`; under the same scaling (`∇² ~ 1/L²`) each voxel
//! obeys the relaxation equation
//!
//! ```text
//! dv/dt = (v_steady − v) / τ,   τ = ρ L² / μ,
//! ```
//!
//! where `τ` is the viscous diffusion time across `L`.
//! [`StreamingModel::update_velocity`] advances this relaxation with the
//! exact exponential integrator
//!
//! ```text
//! v(t+Δt) = v_steady + (v(t) − v_steady) · exp(−Δt/τ),
//! ```
//!
//! which is unconditionally stable and converges to the steady Stokes
//! value independently of step size and step count, given enough total
//! time. (The previous update accumulated `Δt · F · L²/μ` per step — it
//! treated the steady-state scaling as an acceleration, so the velocity
//! grew linearly with step count, crossed the steady value at `t = 1 s`
//! regardless of `Δt` or viscosity, and never converged.)
//!
//! ## Input contract
//!
//! `update_velocity` takes the cycle-averaged mean-square pressure field
//! `⟨p²⟩` in Pa². Callers holding an instantaneous pressure field must
//! average `p²` over an acoustic cycle first (for a sinusoid of peak
//! amplitude `P`, `⟨p²⟩ = P²/2`); feeding instantaneous samples would
//! make the force follow the carrier phase — vanishing at every zero
//! crossing and peaking at twice the cycle mean at every crest — instead
//! of the mean momentum transfer of Hamilton & Blackstock eq. 2.27.
//!
//! ## References
//!
//! - Eckart C. (1948). *Phys. Rev.* 73(1), 68–76.
//! - Lighthill MJ (1978). *Waves in Fluids*. Cambridge UP, §4.7.
//! - Hamilton MF & Blackstock DT (1998). *Nonlinear Acoustics*, §2.4.
//! - Nyborg WL (1953). *J. Acoust. Soc. Am.* 25, 68–75.

use aequitas::systems::si::quantities::{Frequency, Length, Time};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use kwavers_medium::Medium;
use leto::Array3;

/// Local scalar Eckart relaxation model for a progressive wave.
#[derive(Debug)]
pub struct StreamingModel {
    velocity: Array3<f64>,
    scratch: Array3<f64>,
    flow_length: Length<f64>,
    frequency: Frequency<f64>,
}

impl StreamingModel {
    /// Create a reduced-order streaming model with a physical flow length
    /// and the operating frequency of the narrowband acoustic drive.
    ///
    /// # Errors
    /// Returns an error for nonpositive or nonfinite length or frequency.
    pub fn new(
        grid: &Grid,
        flow_length: Length<f64>,
        frequency: Frequency<f64>,
    ) -> KwaversResult<Self> {
        if !flow_length.into_base().is_finite()
            || flow_length.into_base() <= 0.0
            || !frequency.into_base().is_finite()
            || frequency.into_base() <= 0.0
        {
            return Err(KwaversError::InvalidInput(
                "Streaming flow length and frequency must be finite and positive".to_owned(),
            ));
        }
        Ok(Self {
            velocity: grid.array_zeros(),
            scratch: grid.array_zeros(),
            flow_length,
            frequency,
        })
    }

    /// Advance the local scalar streaming-speed estimate for a constant
    /// cycle-averaged narrowband pressure field over the step.
    ///
    /// The force is 2α(f)⟨p²⟩/(ρc²); the local Stokes scale is FL²/μ,
    /// and the relaxation time is ρL²/μ. The physical length L is supplied
    /// at construction, not inferred from the discretization.
    ///
    /// # Errors
    /// Invalid shapes, nonfinite or negative mean-square pressures, time
    /// steps or material coefficients, and unrepresentable updates are
    /// rejected without committing a partially updated field.
    ///
    /// # Panics
    /// Panics if the scratch field's indexed iterator cannot be
    /// constructed; the shape checks above make that unreachable for
    /// validated fields.
    pub fn update_velocity(
        &mut self,
        mean_square_pressure: &Array3<f64>,
        grid: &Grid,
        medium: &dyn Medium,
        dt: Time<f64>,
    ) -> KwaversResult<()> {
        let dt = dt.into_base();
        if !dt.is_finite() || dt < 0.0 {
            return Err(KwaversError::InvalidInput(
                "Streaming time step must be finite and nonnegative".to_owned(),
            ));
        }
        if self.velocity.shape() != [grid.nx, grid.ny, grid.nz]
            || mean_square_pressure.shape() != self.velocity.shape()
        {
            return Err(KwaversError::InvalidInput(
                "Streaming grid and pressure field shapes must match".to_owned(),
            ));
        }
        let length_scale_sq = self.flow_length.into_base().powi(2);
        for ([i, j, k], next) in self
            .scratch
            .indexed_iter_mut()
            .expect("valid scratch layout")
        {
            let mean_square_p = mean_square_pressure[[i, j, k]];
            let (x, y, z) = grid.coords(i, j, k);
            let rho = kwavers_medium::density_at(medium, x, y, z, grid).into_base();
            let c = kwavers_medium::sound_speed_at(medium, x, y, z, grid).into_base();
            let alpha = medium
                .absorption_coefficient(x, y, z, grid, self.frequency.into_base())
                .into_base();
            let mu = medium.viscosity(x, y, z, grid).into_base();
            if [rho, c, mu].iter().any(|v| !v.is_finite() || *v <= 0.0)
                || [alpha, mean_square_p]
                    .iter()
                    .any(|v| !v.is_finite() || *v < 0.0)
            {
                return Err(KwaversError::InvalidInput(format!(
                    "Invalid streaming pressure or material at [{i}, {j}, {k}]"
                )));
            }
            let force_density = 2.0 * alpha * mean_square_p / (rho * c * c);
            let v_steady = force_density * length_scale_sq / mu;
            let tau = rho * length_scale_sq / mu;
            if !tau.is_finite() || tau <= 0.0 || !v_steady.is_finite() {
                return Err(KwaversError::InvalidInput(
                    "Streaming relaxation parameters are not representable".to_owned(),
                ));
            }
            // exp_m1 preserves the small increment when dt/tau is below
            // the spacing of floating-point values around one.
            let weight = -(-dt / tau).exp_m1();
            let previous = self.velocity[[i, j, k]];
            *next = v_steady.mul_add(weight, (1.0 - weight) * previous);
            if !next.is_finite() {
                return Err(KwaversError::InvalidInput(
                    "Streaming velocity update is not representable".to_owned(),
                ));
            }
        }
        std::mem::swap(&mut self.velocity, &mut self.scratch);
        Ok(())
    }

    #[must_use]
    pub fn velocity(&self) -> &Array3<f64> {
        &self.velocity
    }
}

use crate::acoustics::traits::StreamingModelTrait;

impl StreamingModelTrait for StreamingModel {
    fn update_velocity(
        &mut self,
        mean_square_pressure: &Array3<f64>,
        grid: &Grid,
        medium: &dyn Medium,
        dt: Time<f64>,
    ) -> KwaversResult<()> {
        self.update_velocity(mean_square_pressure, grid, medium, dt)
    }

    fn velocity(&self) -> &Array3<f64> {
        self.velocity()
    }
}

#[cfg(test)]
mod tests {
    use super::StreamingModel;
    use aequitas::systems::si::quantities::{Frequency, Length, Time};
    use eunomia::F64;
    use kwavers_core::constants::acoustic_parameters::REFERENCE_FREQUENCY_HZ;
    use kwavers_core::constants::fundamental::{DENSITY_WATER_NOMINAL, SOUND_SPEED_WATER_SIM};
    use kwavers_grid::Grid;
    use kwavers_medium::{AcousticProperties, HomogeneousMedium, Medium};
    use leto::Array3;
    use std::f64::consts::PI;

    /// Water-like test fixture: homogeneous medium on a 1 mm grid, with
    /// the medium properties read back through the same accessors the
    /// model uses, so the analytic expectations pin the model's
    /// equations rather than the medium's constants.
    struct Fixture {
        grid: Grid,
        medium: HomogeneousMedium,
        rho: f64,
        c: f64,
        alpha: f64,
        mu: f64,
        length_scale_sq: f64,
    }

    fn fixture() -> Fixture {
        let grid = Grid::new(4, 4, 4, 0.001, 0.001, 0.001).unwrap();
        let medium = HomogeneousMedium::new(
            DENSITY_WATER_NOMINAL,
            SOUND_SPEED_WATER_SIM,
            0.5,
            1.0,
            &grid,
        );
        let dyn_medium: &dyn Medium = &medium;
        let rho = kwavers_medium::density_at(dyn_medium, 0.0, 0.0, 0.0, &grid).into_base();
        let c = kwavers_medium::sound_speed_at(dyn_medium, 0.0, 0.0, 0.0, &grid).into_base();
        let alpha = dyn_medium
            .absorption_coefficient(0.0, 0.0, 0.0, &grid, REFERENCE_FREQUENCY_HZ)
            .into_base();
        let mu = dyn_medium.viscosity(0.0, 0.0, 0.0, &grid).into_base();
        let length_scale_sq = grid.dx.min(grid.dy).min(grid.dz).powi(2);
        Fixture {
            grid,
            medium,
            rho,
            c,
            alpha,
            mu,
            length_scale_sq,
        }
    }

    impl Fixture {
        /// Analytic steady Stokes velocity for a uniform mean-square
        /// pressure: v = F·L²/μ with F = 2α⟨p²⟩/(ρc²).
        fn steady_velocity(&self, mean_square_p: f64) -> f64 {
            let force = 2.0 * self.alpha * mean_square_p / (self.rho * self.c * self.c);
            force * self.length_scale_sq / self.mu
        }

        /// Viscous relaxation time τ = ρL²/μ.
        fn tau(&self) -> f64 {
            self.rho * self.length_scale_sq / self.mu
        }

        fn run_to_steady(&self, mean_square_p: f64, dt: f64, steps: usize) -> f64 {
            let mut model = StreamingModel::new(
                &self.grid,
                Length::from_base(self.length_scale_sq.sqrt()),
                Frequency::from_base(REFERENCE_FREQUENCY_HZ),
            )
            .unwrap();
            let field = Array3::from_elem([4, 4, 4], mean_square_p);
            for _ in 0..steps {
                model
                    .update_velocity(&field, &self.grid, &self.medium, Time::from_base(dt))
                    .unwrap();
            }
            model.velocity()[[1, 1, 1]]
        }
    }

    /// Regression for kwavers #1310: the old update accumulated
    /// `dt · F · L²/μ` per step (the steady scaling treated as an
    /// acceleration), so the velocity grew linearly with step count and
    /// crossed the steady value at t = 1 s for any dt. The relaxation
    /// update must converge to the analytic steady Stokes value after a
    /// fixed total time, independently of step size and step count.
    #[test]
    fn uniform_force_converges_to_steady_stokes_value_independent_of_stepping() {
        let fx = fixture();
        let peak = 1.0e5; // Pa
        let mean_square_p = peak * peak / 2.0;
        let v_steady = fx.steady_velocity(mean_square_p);
        assert!(v_steady > 0.0);
        let tau = fx.tau();

        // Three subdivisions of the same total time t = 20τ.
        let v_fine = fx.run_to_steady(mean_square_p, tau / 10.0, 200);
        let v_mid = fx.run_to_steady(mean_square_p, tau / 2.0, 40);
        let v_coarse = fx.run_to_steady(mean_square_p, 2.0 * tau, 10);

        for v in [v_fine, v_mid, v_coarse] {
            assert!(
                (v - v_steady).abs() <= 1e-6 * v_steady,
                "velocity {v} must converge to the steady Stokes value {v_steady}"
            );
        }
        assert!((v_fine - v_coarse).abs() <= 1e-6 * v_steady);

        // The approach is a relaxation, not an instantaneous assignment:
        // after a tenth of a time constant the field is still far below
        // the steady value (1 − e^{−0.1} ≈ 0.095 of it).
        let v_early = fx.run_to_steady(mean_square_p, tau / 10.0, 1);
        let expected_early = v_steady * (1.0 - (-0.1_f64).exp());
        assert!((v_early - expected_early).abs() <= 1e-9 * v_steady);
    }

    /// Contract test for kwavers #1310: the force consumes the
    /// cycle-averaged mean-square pressure ⟨p²⟩ (Hamilton & Blackstock
    /// eq. 2.27). An oscillating pressure averaged over a cycle must
    /// produce the steady velocity of its mean square — not zero (the
    /// instantaneous value at a zero crossing) and not twice that value
    /// (the instantaneous value at a crest, p² = P² = 2⟨p²⟩).
    #[test]
    fn force_uses_cycle_averaged_mean_square_pressure() {
        let fx = fixture();
        let peak = 2.0e5; // Pa
        let samples = 64;
        let mean_square_p: f64 = (0..samples)
            .map(|n| {
                let p = peak * (2.0 * PI * F64::from_count(n).0 / F64::from_count(samples).0).sin();
                p * p
            })
            .sum::<f64>()
            / F64::from_count(samples).0;
        // The discrete cycle average of sin² is exactly P²/2.
        assert!((mean_square_p - peak * peak / 2.0).abs() <= 1e-12 * peak * peak);

        let v_steady = fx.steady_velocity(mean_square_p);
        let tau = fx.tau();
        let v = fx.run_to_steady(mean_square_p, tau / 2.0, 40);

        assert!(
            (v - v_steady).abs() <= 1e-6 * v_steady,
            "velocity {v} must equal the steady value {v_steady} of the cycle-averaged force"
        );
        // Not the zero-crossing instantaneous force (which is zero)...
        assert!(v > 0.5 * v_steady);
        // ...and not the crest instantaneous force (p² = P² = 2⟨p²⟩
        // would double the force and the steady velocity).
        assert!(v < 1.5 * v_steady);
    }

    #[test]
    fn fixed_physical_length_is_mesh_independent_and_frequency_is_explicit() {
        let fx = fixture();
        let length: Length<f64> = Length::from_base(2e-3);
        let frequency = Frequency::from_base(2.0 * REFERENCE_FREQUENCY_HZ);
        let alpha = fx
            .medium
            .absorption_coefficient(0.0, 0.0, 0.0, &fx.grid, frequency.into_base())
            .into_base();
        let mean_square = 5e9;
        let tau = fx.rho * length.into_base().powi(2) / fx.mu;
        let expected =
            2.0 * alpha * mean_square * length.into_base().powi(2) / (fx.rho * fx.c * fx.c * fx.mu);
        for (n, dx) in [(4, 1e-3), (8, 0.5e-3)] {
            let grid = Grid::new(n, n, n, dx, dx, dx).unwrap();
            let mut model = StreamingModel::new(&grid, length, frequency).unwrap();
            let field = Array3::from_elem([n, n, n], mean_square);
            model
                .update_velocity(&field, &grid, &fx.medium, Time::from_base(40.0 * tau))
                .unwrap();
            assert!((model.velocity()[[1, 1, 1]] / expected - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn tiny_steps_accumulate_and_invalid_fields_are_transactional() {
        let fx = fixture();
        let mean_square = 5e9;
        let mut model = StreamingModel::new(
            &fx.grid,
            Length::from_base(fx.length_scale_sq.sqrt()),
            Frequency::from_base(REFERENCE_FREQUENCY_HZ),
        )
        .unwrap();
        let mut field = Array3::from_elem([4, 4, 4], mean_square);
        let dt = Time::from_base(fx.tau() * 1e-18);
        model
            .update_velocity(&field, &fx.grid, &fx.medium, dt)
            .unwrap();
        let expected = fx.steady_velocity(mean_square) * 1e-18;
        assert!((model.velocity()[[1, 1, 1]] / expected - 1.0).abs() < 1e-12);
        let before = model.velocity().clone();
        field[[3, 3, 3]] = f64::NAN;
        assert!(matches!(
            model.update_velocity(&field, &fx.grid, &fx.medium, dt),
            Err(kwavers_core::error::KwaversError::InvalidInput(message))
                if message.contains("Invalid streaming pressure or material")
        ));
        assert_eq!(model.velocity(), &before);
    }
}
