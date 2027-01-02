//! `GpuThermalAcousticConfig` — grid parameters and coupling coefficients.
//!
//! SRP: changes when the uniform buffer layout or CFL bounds change.

use aequitas::systems::si::quantities::ThermodynamicTemperature;
use aequitas::systems::si::units::DegreeCelsius;
use kwavers_core::constants::fundamental::{DENSITY_TISSUE, SOUND_SPEED_TISSUE};
use kwavers_core::constants::thermodynamic::BODY_TEMPERATURE_C;
use kwavers_core::constants::{SPECIFIC_HEAT_BLOOD, SPECIFIC_HEAT_TISSUE};
use kwavers_core::error::{KwaversError, KwaversResult};

/// Configuration for GPU thermal-acoustic coupling.
///
/// Field names use physics notation (dc_dT = ∂c/∂T) to match the
/// mathematical specification and WGSL shader variable names.
///
/// The struct is uploaded raw (`eunomia::layout::bytes_of`) into the WGSL `Config`
/// uniform, so the field order here and in `shader.rs` must stay in sync.
/// New fields are appended at the end so existing field offsets never move.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
#[derive(eunomia::Pod, eunomia::Zeroable)]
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
    /// Set the shader uniform temperatures (`T_ref`, `T_arterial`) from typed
    /// [`ThermodynamicTemperature`] values, converting once to °C `f32` at the
    /// host-to-GPU upload boundary.
    #[must_use]
    pub fn with_temperatures(
        mut self,
        t_ref: ThermodynamicTemperature,
        t_arterial: ThermodynamicTemperature,
    ) -> Self {
        self.T_ref = t_ref.in_affine_unit::<DegreeCelsius>() as f32;
        self.T_arterial = t_arterial.in_affine_unit::<DegreeCelsius>() as f32;
        self
    }

    /// Return `T_ref` as a typed [`ThermodynamicTemperature`] (converted from the °C uniform field).
    #[must_use]
    pub fn reference_temperature(&self) -> ThermodynamicTemperature {
        ThermodynamicTemperature::from_affine_unit::<DegreeCelsius>(f64::from(self.T_ref))
    }

    /// Return `T_arterial` as a typed [`ThermodynamicTemperature`] (converted from the °C uniform field).
    #[must_use]
    pub fn arterial_temperature(&self) -> ThermodynamicTemperature {
        ThermodynamicTemperature::from_affine_unit::<DegreeCelsius>(f64::from(self.T_arterial))
    }

    /// Validate CFL conditions for acoustic and thermal stability.
    ///
    /// Acoustic CFL: c_max · Δt / Δx < 0.3.
    /// Thermal stability: α · Δt / Δx² < 0.25.
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn validate(&self) -> KwaversResult<()> {
        if self.nx == 0 || self.ny == 0 || self.nz == 0 {
            return Err(KwaversError::InvalidInput(
                "Grid dimensions must be positive".to_string(),
            ));
        }
        if self.dx <= 0.0 || self.dy <= 0.0 || self.dz <= 0.0 {
            return Err(KwaversError::InvalidInput(
                "Grid spacing must be positive".to_string(),
            ));
        }
        if self.dt <= 0.0 {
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

        let max_c = self.c_ref + self.dc_dT * 10.0;
        let cfl_acoustic = max_c * self.dt / self.dx.min(self.dy).min(self.dz);
        if cfl_acoustic >= 0.3 {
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
