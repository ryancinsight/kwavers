//! Constructor, nucleation detection, and coupling-interface factory for
//! [`CavitationCoupledDomain`].

use super::config::{CavitationCouplingConfig, CavitationCouplingType};
use super::domain::CavitationCoupledDomain;
use crate::inverse::pinn::ml::physics::{
    BoundaryPosition, PinnCouplingInterface, PinnPhysicsCouplingType,
};
use coeus_autograd::Var;
use kwavers_physics::acoustics::bubble_dynamics::{BubbleState, KellerMiksisModel};
use std::collections::HashMap;

impl<B: coeus_ops::BackendOps<f32> + coeus_ops::CpuBackend + Default> CavitationCoupledDomain<B>
where
    B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
{
    /// Create a cavitation-coupled domain.
    pub fn new(
        config: CavitationCouplingConfig,
        coupling_type: CavitationCouplingType,
        domain_dims: Vec<f64>,
    ) -> Self {
        let bubble_model = KellerMiksisModel::new(config.bubble_params.clone());

        let n_points = config.bubbles_per_point * 100;
        let mut bubble_states = Vec::with_capacity(n_points);
        for _ in 0..n_points {
            bubble_states.push(BubbleState::new(&config.bubble_params));
        }

        let coupling_interfaces = Self::create_coupling_interfaces(&config, &coupling_type);
        let bubble_locations = Self::initialize_bubble_locations(&domain_dims, n_points);

        Self {
            config,
            coupling_type,
            bubble_model,
            bubble_states,
            bubble_locations,
            coupling_interfaces,
            domain_dims,
            _backend: std::marker::PhantomData,
        }
    }

    /// Quasi-random uniform initial bubble placement across the domain volume.
    ///
    /// Actual nucleation sites are refined later by [`detect_nucleation_sites`].
    fn initialize_bubble_locations(domain_dims: &[f64], n_bubbles: usize) -> Vec<(f64, f64, f64)> {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let lx = domain_dims.first().copied().unwrap_or(0.01);
        let ly = domain_dims.get(1).copied().unwrap_or(0.01);
        let lz = domain_dims.get(2).copied().unwrap_or(0.01);
        (0..n_bubbles)
            .map(|_| {
                (
                    rng.gen::<f64>() * lx,
                    rng.gen::<f64>() * ly,
                    rng.gen::<f64>() * lz,
                )
            })
            .collect()
    }

    /// Blake acoustic-amplitude threshold for cavitation nucleation (Pa).
    ///
    /// ## Theorem (Blake 1949; Leighton 1994 §2.3)
    /// A gas nucleus of radius `R_n` with surface tension `σ` in a liquid at
    /// ambient pressure `P_0` and vapour pressure `P_v` grows explosively once
    /// the rarefaction amplitude exceeds
    ///
    /// ```text
    /// P_g0    = P_0 − P_v + 2σ/R_n
    /// P_Blake = P_0 − P_v + (4σ / 3R_n) · √(2σ / (3 P_g0 R_n))
    /// ```
    ///
    /// This delegates to the canonical
    /// `kwavers_physics::acoustics::mechanics::cavitation::core::thresholds::blake_threshold`.
    /// It previously evaluated `P_0 + (2σ/R_n)·[√(2σ/(3 R_n P_0)) − 1]`, which is
    /// not the Blake threshold: for a 5 µm nucleus in water it gave 81.2 kPa
    /// instead of 104.3 kPa, so nucleation was flagged about 22 % too early.
    ///
    /// Returns `f64::INFINITY` for a non-positive nucleus radius or a negative
    /// surface tension (no finite threshold), following the guard convention of
    /// the core cavitation thresholds.
    fn blake_threshold(
        r_nucleus: f64,
        surface_tension: f64,
        ambient_pressure: f64,
        vapor_pressure: f64,
    ) -> f64 {
        // With INFINITY, `detect_nucleation_sites`' magnitude comparison can
        // never fire, so a non-physical nucleus nucleates nothing.
        kwavers_physics::acoustics::mechanics::cavitation::core::thresholds::blake_threshold(
            surface_tension,
            r_nucleus,
            ambient_pressure,
            vapor_pressure,
        )
    }

    /// Detect cavitation nucleation sites from the acoustic pressure field.
    ///
    /// A voxel nucleates when the local pressure is negative and its magnitude
    /// exceeds the Blake threshold (Brennen 1995 §1.3).  New sites are appended
    /// to `self.bubble_locations`.
    ///
    /// # Arguments
    /// * `pressure_field` – acoustic pressure tensor `[N, 1]` (Pa)
    /// * `x`, `y`, `z`   – spatial coordinate tensors `[N, 1]` (m)
    /// # Panics
    /// - Panics if an internal invariant assumed to hold at this call site is violated.
    ///
    pub fn detect_nucleation_sites(
        &mut self,
        pressure_field: &Var<f32, B>,
        x: &Var<f32, B>,
        y: &Var<f32, B>,
        z: Option<&Var<f32, B>>,
    ) -> Vec<(f64, f64, f64)> {
        // Blake threshold of the configured nucleus (radius, surface tension,
        // ambient and vapour pressure all come from the bubble parameters).
        let bubble = &self.config.bubble_params;
        let p_blake = Self::blake_threshold(bubble.r0, bubble.sigma, bubble.p0, bubble.pv);

        let pressure_slice = pressure_field.tensor.as_slice();
        let x_slice = x.tensor.as_slice();
        let y_slice = y.tensor.as_slice();

        let z_vec: Vec<f32> = if let Some(z_var) = z {
            z_var.tensor.as_slice().to_vec()
        } else {
            vec![0.0; pressure_slice.len()]
        };

        let mut sites = Vec::new();
        for i in 0..(pressure_slice.len()) {
            let p = pressure_slice[i] as f64;
            if p < 0.0 && p.abs() > p_blake.abs() {
                sites.push((x_slice[i] as f64, y_slice[i] as f64, z_vec[i] as f64));
            }
        }

        if !sites.is_empty() {
            self.bubble_locations.extend(sites.iter().copied());
        }
        sites
    }

    /// Build the coupling interfaces for the domain.
    ///
    /// Always produces an acoustic–bubble interface; appends a Bjerknes-force
    /// multi-bubble interface when `config.multi_bubble_effects` is set.
    fn create_coupling_interfaces(
        config: &CavitationCouplingConfig,
        coupling_type: &CavitationCouplingType,
    ) -> Vec<PinnCouplingInterface> {
        let mut interfaces = Vec::new();

        let rect = BoundaryPosition::CustomRectangular {
            x_min: 0.0,
            x_max: config.domain_size[0],
            y_min: 0.0,
            y_max: config.domain_size[1],
        };

        let acoustic_coupling_type = match coupling_type {
            CavitationCouplingType::Weak => PinnPhysicsCouplingType::FluxContinuity,
            CavitationCouplingType::Strong => PinnPhysicsCouplingType::Conjugate,
            CavitationCouplingType::MultiBubble => {
                PinnPhysicsCouplingType::Custom("multi_bubble".to_string())
            }
        };

        let mut acoustic_params = HashMap::new();
        acoustic_params.insert("coupling_strength".to_string(), config.coupling_strength);
        acoustic_params.insert(
            "bubbles_per_point".to_string(),
            config.bubbles_per_point as f64,
        );
        acoustic_params.insert(
            "nonlinear_acoustic".to_string(),
            if config.nonlinear_acoustic { 1.0 } else { 0.0 },
        );

        interfaces.push(PinnCouplingInterface {
            name: "acoustic_bubble_coupling".to_string(),
            position: rect.clone(),
            coupled_domains: vec!["acoustic".to_string(), "cavitation".to_string()],
            coupling_type: acoustic_coupling_type,
            coupling_params: acoustic_params,
        });

        if config.multi_bubble_effects {
            let mut mb_params = HashMap::new();
            mb_params.insert("enable_bjerknes".to_string(), 1.0);
            mb_params.insert("collective_effects".to_string(), 1.0);

            interfaces.push(PinnCouplingInterface {
                name: "multi_bubble_interactions".to_string(),
                position: rect,
                coupled_domains: vec!["cavitation".to_string()],
                coupling_type: PinnPhysicsCouplingType::Custom("bjerknes_forces".to_string()),
                coupling_params: mb_params,
            });
        }

        interfaces
    }
}

#[cfg(test)]
mod tests {
    use super::super::domain::CavitationCoupledDomain;
    use kwavers_core::constants::cavitation::{SURFACE_TENSION_WATER, VAPOR_PRESSURE_WATER};
    use kwavers_core::constants::fundamental::ATMOSPHERIC_PRESSURE;

    type B = coeus_core::MoiraiBackend;

    fn blake(r: f64, sigma: f64) -> f64 {
        CavitationCoupledDomain::<B>::blake_threshold(
            r,
            sigma,
            ATMOSPHERIC_PRESSURE,
            VAPOR_PRESSURE_WATER,
        )
    }

    /// Blake threshold guard: a non-positive nucleus radius or a negative
    /// surface tension has no finite threshold (INFINITY ⇒ the nucleation
    /// comparison can never fire), mirroring the core cavitation thresholds.
    /// σ = 0 stays on the formula path, where the threshold reduces to P₀ − P_v.
    #[test]
    fn blake_threshold_infinite_for_nonphysical_inputs() {
        assert!(blake(0.0, SURFACE_TENSION_WATER).is_infinite());
        assert!(blake(-5e-6, SURFACE_TENSION_WATER).is_infinite());
        assert!(blake(5e-6, -SURFACE_TENSION_WATER).is_infinite());
        let sigma_zero = blake(5e-6, 0.0);
        let expected = ATMOSPHERIC_PRESSURE - VAPOR_PRESSURE_WATER;
        assert!(
            (sigma_zero - expected).abs() < 1.0e-9 * expected,
            "σ = 0 must give P₀ − P_v = {expected:.1}: got {sigma_zero:.1}"
        );
    }

    /// The threshold equals the closed-form Blake amplitude
    /// `P₀ − P_v + (4σ/3R)·√(2σ/(3 P_g0 R))`, `P_g0 = P₀ − P_v + 2σ/R`,
    /// evaluated independently here for several nucleus radii.
    #[test]
    fn blake_threshold_matches_closed_form() {
        let (p0, pv, sigma) = (
            ATMOSPHERIC_PRESSURE,
            VAPOR_PRESSURE_WATER,
            SURFACE_TENSION_WATER,
        );
        for r in [0.5e-6, 1e-6, 5e-6, 50e-6] {
            let laplace = 2.0 * sigma / r;
            let p_g0 = p0 - pv + laplace;
            let expected = p0 - pv + (2.0 * laplace / 3.0) * (laplace / (3.0 * p_g0)).sqrt();
            let got = blake(r, sigma);
            assert!(
                (got - expected).abs() <= 1.0e-9 * expected,
                "R = {r:e}: got {got}, expected {expected}"
            );
        }
    }

    /// Smaller nuclei are more strongly surface-tension stabilised, so the
    /// threshold falls monotonically with radius towards P₀ − P_v, and a 5 µm
    /// nucleus in water needs more than one atmosphere of rarefaction.
    #[test]
    fn blake_threshold_decreases_with_radius() {
        let radii = [0.2e-6, 0.5e-6, 1e-6, 5e-6, 50e-6, 5e-3];
        let values: Vec<f64> = radii
            .iter()
            .map(|&r| blake(r, SURFACE_TENSION_WATER))
            .collect();
        assert!(values.windows(2).all(|w| w[0] > w[1]), "{values:?}");
        assert!(values[3] > ATMOSPHERIC_PRESSURE, "5 µm: {}", values[3]);
        let floor = ATMOSPHERIC_PRESSURE - VAPOR_PRESSURE_WATER;
        assert!((values[5] - floor) / floor < 0.01, "5 mm: {}", values[5]);
    }
}
