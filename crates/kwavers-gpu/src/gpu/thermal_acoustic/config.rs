//! `GpuThermalAcousticConfig` — grid parameters and coupling coefficients.
//!
//! SRP: changes when the uniform buffer layout or CFL bounds change.

use kwavers_core::constants::fundamental::{DENSITY_TISSUE, SOUND_SPEED_TISSUE};
use kwavers_core::constants::thermodynamic::BODY_TEMPERATURE_C;
use kwavers_core::constants::{SPECIFIC_HEAT_BLOOD, SPECIFIC_HEAT_TISSUE};
use kwavers_core::error::{KwaversError, KwaversResult};

/// Configuration for GPU thermal-acoustic coupling.
///
/// Field names use physics notation (dc_dT = ∂c/∂T) to match the
/// mathematical specification and WGSL shader variable names.
///
/// The struct is uploaded raw (`bytemuck::bytes_of`) into the WGSL `Config`
/// uniform, so the field order here and in `shader.rs` must stay in sync.
/// New fields are appended at the end so existing field offsets never move.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
#[derive(bytemuck::Pod, bytemuck::Zeroable)]
#[allow(non_snake_case)]
pub struct GpuThermalAcousticConfig {
    /// Grid cells along x (count).
    pub nx: u32,
    /// Grid cells along y (count).
    pub ny: u32,
    /// Grid cells along z (count).
    pub nz: u32,
    /// Grid spacing along x (m).
    pub dx: f32,
    /// Grid spacing along y (m).
    pub dy: f32,
    /// Grid spacing along z (m).
    pub dz: f32,
    /// Time step (s).
    pub dt: f32,
    /// Sound speed at `T_ref` (m/s).
    pub c_ref: f32,
    /// Sound-speed temperature coefficient ∂c/∂T ((m/s)/K).
    pub dc_dT: f32,
    /// Density at `T_ref` (kg/m³).
    pub rho_ref: f32,
    /// Density temperature coefficient ∂ρ/∂T ((kg/m³)/K).
    pub drho_dT: f32,
    /// Reference temperature for the c(T), ρ(T) linearizations (°C).
    pub T_ref: f32,
    /// Thermal diffusivity α_th (m²/s).
    pub alpha_thermal: f32,
    /// Acoustic amplitude attenuation coefficient α_ac (Np/m).
    pub alpha_ac: f32,
    /// Arterial blood temperature (°C).
    pub T_arterial: f32,
    /// Blood perfusion rate w_b: blood mass flow per unit tissue volume
    /// (kg/(m³·s)). The Pennes sink enters the temperature rate as
    /// `w_b · c_b / (ρ · c_p) · (T_arterial − T)`.
    pub w_b: f32,
    /// Metabolic heat generation Q_met (W/m³).
    pub Q_met: f32,
    /// Tissue specific heat capacity c_p (J/(kg·K)). Every volumetric
    /// heating term (W/m³) is divided by ρ·c_p to become a temperature
    /// rate (K/s).
    pub c_p: f32,
    /// Blood specific heat capacity c_b (J/(kg·K)).
    pub c_b: f32,
}

impl Default for GpuThermalAcousticConfig {
    fn default() -> Self {
        Self {
            nx: 64,
            ny: 64,
            nz: 64,
            dx: 0.001,
            dy: 0.001,
            dz: 0.001,
            dt: 1e-8,
            c_ref: SOUND_SPEED_TISSUE as f32,
            dc_dT: 2.0,
            rho_ref: DENSITY_TISSUE as f32,
            drho_dT: -0.2,
            T_ref: BODY_TEMPERATURE_C as f32,
            alpha_thermal: 1.5e-7,
            alpha_ac: 0.5,
            T_arterial: BODY_TEMPERATURE_C as f32,
            w_b: 5.0,
            Q_met: 0.0,
            c_p: SPECIFIC_HEAT_TISSUE as f32,
            c_b: SPECIFIC_HEAT_BLOOD as f32,
        }
    }
}

impl GpuThermalAcousticConfig {
    /// Validate CFL conditions for acoustic and thermal stability.
    ///
    /// Acoustic CFL: c_max · Δt / Δx < 0.3.
    /// Thermal diffusion must satisfy both the original x-axis bound
    /// and the three-axis explicit stencil bound.
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn validate(&self) -> KwaversResult<()> {
        if self.nx == 0 || self.ny == 0 || self.nz == 0 {
            return Err(KwaversError::InvalidInput(
                "Grid dimensions must be positive".to_string(),
            ));
        }
        let spacing = [self.dx, self.dy, self.dz];
        if spacing.iter().any(|&h| h <= 0.0 || !(h * h).is_normal()) {
            return Err(KwaversError::InvalidInput(
                "Grid spacing must be positive".to_string(),
            ));
        }
        if !self.dt.is_finite() || self.dt <= 0.0 {
            return Err(KwaversError::InvalidInput(
                "Time step must be positive".to_string(),
            ));
        }
        if !self.c_p.is_finite() || self.c_p <= 0.0 {
            return Err(KwaversError::InvalidInput(
                "Tissue specific heat c_p must be positive (it divides every heating term)"
                    .to_string(),
            ));
        }
        if !self.c_b.is_finite() || self.c_b < 0.0 {
            return Err(KwaversError::InvalidInput(
                "Blood specific heat c_b must be non-negative".to_string(),
            ));
        }

        if !self.c_ref.is_finite()
            || self.c_ref <= 0.0
            || !self.rho_ref.is_finite()
            || self.rho_ref <= 0.0
            || [self.w_b, self.alpha_thermal, self.alpha_ac]
                .iter()
                .any(|&x| !x.is_finite() || x < 0.0)
        {
            return Err(KwaversError::InvalidInput(
                "Invalid thermal material coefficients".into(),
            ));
        }
        let max_c = self.c_ref + self.dc_dT.abs() * 10.0;
        let cfl_acoustic = max_c * self.dt / self.dx.min(self.dy).min(self.dz);
        if !cfl_acoustic.is_finite() || cfl_acoustic >= 0.3 {
            return Err(KwaversError::InvalidInput(format!(
                "CFL condition violated (acoustic): {:.4} >= 0.3",
                cfl_acoustic
            )));
        }

        let cfl_thermal = self.alpha_thermal * self.dt / (self.dx * self.dx);
        if cfl_thermal >= 0.25 {
            return Err(KwaversError::InvalidInput(format!(
                "CFL condition violated (thermal): {:.4} >= 0.25",
                cfl_thermal
            )));
        }

        // For the highest spatial mode the explicit Laplacian multiplies
        // amplitude by 1 - 4 * sum(alpha * dt / h_i²). Its magnitude must
        // not exceed one. A singleton axis has a zero clamped difference.
        let sum = spacing
            .into_iter()
            .zip([self.nx, self.ny, self.nz])
            .filter(|&(_, n)| n > 1)
            .map(|(h, _)| f64::from(self.alpha_thermal) * f64::from(self.dt) / f64::from(h * h))
            .sum::<f64>();
        if sum > 0.5 {
            return Err(KwaversError::InvalidInput(format!(
                "CFL condition violated (thermal): three-axis sum {sum} > 0.5"
            )));
        }
        Ok(())
    }

    /// Pennes perfusion rate coefficient (1/s) at density `density` (kg/m³):
    /// `w_b · c_b / (ρ · c_p)`. With the defaults (w_b = 5 kg/(m³·s),
    /// c_b = 3617 J/(kg·K), ρ = 1050 kg/m³, c_p = 3600 J/(kg·K)) this is
    /// ≈ 0.00478 s⁻¹ — not the bare `w_b` value.
    #[must_use]
    pub fn perfusion_rate_per_s(&self, density: f32) -> f32 {
        self.w_b * self.c_b / (density * self.c_p)
    }

    /// Volumetric acoustic heating (W/m³) for a field whose mean-square
    /// pressure is `mean_square_pressure` (Pa²) at density `density` (kg/m³)
    /// and sound speed `sound_speed` (m/s): intensity
    /// `I = ⟨p²⟩/(ρ·c)` decays as `exp(−2·α_ac·x)`, so the absorbed power
    /// density is `Q = 2·α_ac·⟨p²⟩/(ρ·c)`.
    #[must_use]
    pub fn acoustic_heating_w_per_m3(
        &self,
        mean_square_pressure: f32,
        density: f32,
        sound_speed: f32,
    ) -> f32 {
        2.0 * self.alpha_ac * mean_square_pressure / (density * sound_speed)
    }

    /// Host-side reference for the shader's `update_thermal` pass at a
    /// single cell (K/s):
    ///
    /// ```text
    /// dT/dt = α_th·∇²T + (w_b·c_b/(ρ·c_p))·(T_arterial − T)
    ///         + (Q_met + 2·Q_ac) / (ρ·c_p)
    /// ```
    ///
    /// where `q_ac` is the pass-1 buffer quantity `α_ac·p²/(ρ·c)` (W/m³
    /// before the factor 2), `laplacian_t` is ∇²T (K/m²), `temperature`
    /// is the cell temperature (°C), and `density` is ρ(T) (kg/m³). This
    /// mirrors the WGSL term for term so the thermal physics can be
    /// regression-tested on hosts without a GPU.
    #[must_use]
    pub fn thermal_rate_k_per_s(
        &self,
        laplacian_t: f32,
        temperature: f32,
        density: f32,
        q_ac: f32,
    ) -> f32 {
        let rho_cp = density * self.c_p;
        self.alpha_thermal * laplacian_t
            + self.perfusion_rate_per_s(density) * (self.T_arterial - temperature)
            + (self.Q_met + 2.0 * q_ac) / rho_cp
    }
}

use aequitas::systems::si::{quantities as si, units::DegreeCelsius};
/// Physical host input. Only the packed uniform uses absolute degrees Celsius.
#[derive(Debug, Clone, Copy)]
#[allow(non_snake_case)]
pub struct ThermalAcousticInput {
    /// Cells along x, y and z.
    pub cells: [u32; 3],
    /// Length corresponding to [`GpuThermalAcousticConfig::dx`].
    pub dx: si::Length,
    /// Length corresponding to [`GpuThermalAcousticConfig::dy`].
    pub dy: si::Length,
    /// Length corresponding to [`GpuThermalAcousticConfig::dz`].
    pub dz: si::Length,
    /// Time corresponding to [`GpuThermalAcousticConfig::dt`].
    pub dt: si::Time,
    /// Velocity corresponding to [`GpuThermalAcousticConfig::c_ref`].
    pub c_ref: si::Velocity,
    /// VelocityPerTemperature corresponding to [`GpuThermalAcousticConfig::dc_dT`].
    pub dc_dT: si::VelocityPerTemperature,
    /// MassDensity corresponding to [`GpuThermalAcousticConfig::rho_ref`].
    pub rho_ref: si::MassDensity,
    /// MassDensityPerTemperature corresponding to [`GpuThermalAcousticConfig::drho_dT`].
    pub drho_dT: si::MassDensityPerTemperature,
    /// ThermodynamicTemperature corresponding to [`GpuThermalAcousticConfig::T_ref`].
    pub T_ref: si::ThermodynamicTemperature,
    /// ThermalDiffusivity corresponding to [`GpuThermalAcousticConfig::alpha_thermal`].
    pub alpha_thermal: si::ThermalDiffusivity,
    /// ReciprocalLength corresponding to [`GpuThermalAcousticConfig::alpha_ac`].
    pub alpha_ac: si::ReciprocalLength,
    /// ThermodynamicTemperature corresponding to [`GpuThermalAcousticConfig::T_arterial`].
    pub T_arterial: si::ThermodynamicTemperature,
    /// MassDensityRate corresponding to [`GpuThermalAcousticConfig::w_b`].
    pub w_b: si::MassDensityRate,
    /// VolumetricPowerDensity corresponding to [`GpuThermalAcousticConfig::Q_met`].
    pub Q_met: si::VolumetricPowerDensity,
    /// SpecificHeatCapacity corresponding to [`GpuThermalAcousticConfig::c_p`].
    pub c_p: si::SpecificHeatCapacity,
    /// SpecificHeatCapacity corresponding to [`GpuThermalAcousticConfig::c_b`].
    pub c_b: si::SpecificHeatCapacity,
}
impl From<GpuThermalAcousticConfig> for ThermalAcousticInput {
    fn from(p: GpuThermalAcousticConfig) -> Self {
        Self {
            cells: [p.nx, p.ny, p.nz],
            dx: si::Length::from_base(f64::from(p.dx)),
            dy: si::Length::from_base(f64::from(p.dy)),
            dz: si::Length::from_base(f64::from(p.dz)),
            dt: si::Time::from_base(f64::from(p.dt)),
            c_ref: si::Velocity::from_base(f64::from(p.c_ref)),
            dc_dT: si::VelocityPerTemperature::from_base(f64::from(p.dc_dT)),
            rho_ref: si::MassDensity::from_base(f64::from(p.rho_ref)),
            drho_dT: si::MassDensityPerTemperature::from_base(f64::from(p.drho_dT)),
            T_ref: si::ThermodynamicTemperature::from_affine_unit::<DegreeCelsius>(f64::from(
                p.T_ref,
            )),
            alpha_thermal: si::ThermalDiffusivity::from_base(f64::from(p.alpha_thermal)),
            alpha_ac: si::ReciprocalLength::from_base(f64::from(p.alpha_ac)),
            T_arterial: si::ThermodynamicTemperature::from_affine_unit::<DegreeCelsius>(f64::from(
                p.T_arterial,
            )),
            w_b: si::MassDensityRate::from_base(f64::from(p.w_b)),
            Q_met: si::VolumetricPowerDensity::from_base(f64::from(p.Q_met)),
            c_p: si::SpecificHeatCapacity::from_base(f64::from(p.c_p)),
            c_b: si::SpecificHeatCapacity::from_base(f64::from(p.c_b)),
        }
    }
}
impl ThermalAcousticInput {
    /// Pack SI quantities once at the shader boundary.
    /// # Errors
    /// Rejects unphysical temperatures, nonfinite or overflowing fields and unstable settings.
    pub fn pack(self) -> KwaversResult<GpuThermalAcousticConfig> {
        let [nx, ny, nz] = self.cells;
        let p = GpuThermalAcousticConfig {
            nx,
            ny,
            nz,
            dx: self.dx.into_base() as f32,
            dy: self.dy.into_base() as f32,
            dz: self.dz.into_base() as f32,
            dt: self.dt.into_base() as f32,
            c_ref: self.c_ref.into_base() as f32,
            dc_dT: self.dc_dT.into_base() as f32,
            rho_ref: self.rho_ref.into_base() as f32,
            drho_dT: self.drho_dT.into_base() as f32,
            T_ref: self.T_ref.in_affine_unit::<DegreeCelsius>() as f32,
            alpha_thermal: self.alpha_thermal.into_base() as f32,
            alpha_ac: self.alpha_ac.into_base() as f32,
            T_arterial: self.T_arterial.in_affine_unit::<DegreeCelsius>() as f32,
            w_b: self.w_b.into_base() as f32,
            Q_met: self.Q_met.into_base() as f32,
            c_p: self.c_p.into_base() as f32,
            c_b: self.c_b.into_base() as f32,
        };
        if self.T_ref.into_base() < 0.
            || self.T_arterial.into_base() < 0.
            || ![
                p.dx,
                p.dy,
                p.dz,
                p.dt,
                p.c_ref,
                p.dc_dT,
                p.rho_ref,
                p.drho_dT,
                p.T_ref,
                p.alpha_thermal,
                p.alpha_ac,
                p.T_arterial,
                p.w_b,
                p.Q_met,
                p.c_p,
                p.c_b,
            ]
            .into_iter()
            .all(f32::is_finite)
        {
            return Err(KwaversError::InvalidInput("invalid thermal uniform".into()));
        }
        p.validate()?;
        Ok(p)
    }
}
#[test]
fn host_kelvin_to_shader_celsius() {
    let pod = GpuThermalAcousticConfig::default();
    let mut host = ThermalAcousticInput::from(pod);
    host.T_ref = si::ThermodynamicTemperature::from_base(310.15);
    host.T_arterial = si::ThermodynamicTemperature::from_base(273.15);
    let packed = host.pack().unwrap();
    assert_eq!((packed.T_ref, packed.T_arterial), (37., 0.));
    assert_eq!(core::mem::size_of_val(&packed), 76);
    host.T_ref = si::ThermodynamicTemperature::from_base(-1.);
    assert!(host.pack().is_err());
}

#[test]
fn thermal_packing_checks_all_stencil_axes_and_materials() {
    let base = GpuThermalAcousticConfig::default();
    for bad in [
        GpuThermalAcousticConfig {
            rho_ref: 0.,
            ..base
        },
        GpuThermalAcousticConfig { c_ref: 0., ..base },
        GpuThermalAcousticConfig {
            alpha_thermal: -1.,
            ..base
        },
        GpuThermalAcousticConfig {
            alpha_ac: -1.,
            ..base
        },
        GpuThermalAcousticConfig { w_b: -1., ..base },
    ] {
        assert!(ThermalAcousticInput::from(bad).pack().is_err());
    }
    // Along z alone the Fourier number is 1 and the x-only guard sees 0.01.
    let fine = GpuThermalAcousticConfig {
        dz: 1e-4,
        alpha_thermal: 1.,
        ..base
    };
    let err = ThermalAcousticInput::from(fine).pack().unwrap_err();
    assert!(format!("{err:?}").contains("three-axis"));
    assert!(GpuThermalAcousticConfig { nz: 1, ..fine }
        .validate()
        .is_ok());
    assert!(GpuThermalAcousticConfig {
        alpha_thermal: 0.4,
        ..fine
    }
    .validate()
    .is_ok());
    assert!(GpuThermalAcousticConfig {
        alpha_thermal: 20.,
        ..base
    }
    .validate()
    .is_err());
}
