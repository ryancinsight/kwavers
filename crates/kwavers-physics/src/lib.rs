#![doc = include_str!("../README.md")]

pub mod acoustics;
pub mod analytical; // Cross-domain analytical physics kernels
pub mod chemistry;
pub mod electromagnetic; // Electromagnetic wave implementations
pub mod factory; // Capability-driven plugin catalog (PhysicsConfig → PluginManager)
pub mod field_surrogate; // Cached focal-pressure kernels for fast planner queries
pub mod foundations; // Physics specifications and wave equation traits
pub mod optics; // Optical physics (elevated from electromagnetic)
pub mod photoacoustics; // Photoacoustic physics (thermoelastic coupling)
pub mod therapy; // Therapeutic-ultrasound domain models (microbubble dynamics, modality types)
pub mod thermal;

// ============================================================================
// CORE ACOUSTIC PHYSICS RE-EXPORTS
// ============================================================================
// Explicitly re-export only the most commonly used acoustic types to maintain
// a clean public API. Users needing specialized types should import directly
// from the acoustics submodules.

/// Core acoustic wave propagation, cavitation, traits, and conservation validation.
///
/// Consolidated single source of truth (SSOT) for acoustics re-exports.
/// Types are grouped logically; bubble dynamics items use the nested path
/// `acoustics::bubble_dynamics` for namespace clarity.
pub use acoustics::{
    // ── Conservation validation ───────────────────────────────────────
    validate_conservation,
    AcousticConservationMetrics,
    AcousticStateRefs,
    // ── Wave propagation ───────────────────────────────────────────────
    AcousticWaveModel,
    // ── Cavitation ────────────────────────────────────────────────────
    CavitationModelBehavior,
    // ── Physics traits ────────────────────────────────────────────────
    ChemicalModelTrait,
    ConservationParams,
    HasPhysicsState,
    HeterogeneityModelTrait,
    PhysicsState,
    PreviousFields,
    StreamingModelTrait,
    ThermalModelTrait,
    VelocityFieldRefs,
};

/// Bubble dynamics types (namespace:`acoustics::bubble_dynamics`).
pub use acoustics::bubble_dynamics::{
    BubbleParameters,      // Bubble physical parameters
    BubbleState,           // Bubble state representation
    InstantaneousPressure, // Instantaneous far-field acoustic pressure p∞(t) − p0
    KellerHerringModel,    // Keller-Herring equation model wrapper
    KellerMiksisModel,     // Keller-Miksis equation solver
    PressureAmplitude,     // Harmonic-drive pressure amplitude P_A
    RayleighPlessetSolver, // Rayleigh-Plesset equation solver
};

// Re-export core physics specifications from foundations
pub use foundations::{
    AcousticWaveEquation, AutodiffElasticWaveEquation, AutodiffWaveEquation, Domain,
    ElasticWaveEquation, SourceTerm, SpatialDimension, TimeIntegration, WaveEquation,
};

// Re-export coupling traits
pub use foundations::{
    AcousticElasticCoupling, AcousticThermalCoupling, CouplingInterfaceCondition, CouplingStrength,
    ElectromagneticAcousticCoupling, ElectromagneticThermalCoupling, MultiPhysicsCoupling,
};
