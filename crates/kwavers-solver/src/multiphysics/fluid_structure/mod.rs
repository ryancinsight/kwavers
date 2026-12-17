// Fluid-Structure Interface (FSI) Coupling
//
// Implements acoustic-elastic coupling at fluid-structure interfaces following
// rigorous interface conditions that preserve physical conservation laws.
//
// ## Mathematical Foundation
//
// ### Interface Conditions
//
// At the fluid-structure interface Γ, the following conditions must be satisfied:
//
// **1. Normal Stress Continuity (Dynamic Condition)**
// ```text
// σ_nn = −p_f   on Γ
// ```
// where p_f is fluid pressure and σ_nn = n·σ·n is the (tension-positive)
// normal stress in the solid.
//
// **2. Velocity Continuity (Kinematic Condition)**
// ```text
// v_f · n = ∂u_s/∂t · n   on Γ
// ```
// where v_f is fluid particle velocity, u_s is solid displacement, and n is the interface normal.
//
// **3. Traction Balance**
// ```text
// t_s = -p_f n + τ_f · n   on Γ
// ```
// where t_s is solid traction and τ_f is fluid viscous stress.
//
// ### Energy Conservation Theorem
//
// **Theorem**: Interface Energy Conservation
// For a coupled fluid-structure system with interface Γ, the total energy satisfies:
//
// ```text
// d/dt(E_f + E_s) = ∫_Γ (p_f v_f · n - σ_s : ε_s) dS + P_ext
// ```
//
// where E_f and E_s are fluid and solid energies, σ_s is solid stress, and ε_s is solid strain.
//
// **Proof Sketch**:
// 1. Fluid energy evolution from acoustic wave equation
// 2. Solid energy evolution from elastodynamic equations
// 3. Interface terms cancel due to pressure/velocity matching
// 4. Result: Global energy conservation if P_ext = 0 and boundaries are lossless
//
// **Reference**: Fahy, F. (2007). "Sound and Structural Vibration", Academic Press. ISBN: 978-0080480734
//
// ### Transmission and Reflection Coefficients
//
// For a plane wave incident from the fluid (ρ_f, c_f) at angle θ_i on a solid
// (ρ_s, c_l, c_t), with Snell angles θ_l, θ_t and obliquity impedances
// Z_f = ρ_f c_f / cos θ_i, Z_l = ρ_s c_l / cos θ_l, Z_t = ρ_s c_t / cos θ_t:
//
// ```text
// Z_tot = Z_l cos² 2θ_t + Z_t sin² 2θ_t
// R     = (Z_tot − Z_f) / (Z_tot + Z_f)
// |R|² + 4 Z_f Z_l cos² 2θ_t / (Z_tot + Z_f)² + 4 Z_f Z_t sin² 2θ_t / (Z_tot + Z_f)² = 1
// ```
//
// **References**:
// - Brekhovskikh, L. M., & Godin, O. A. (1990). "Acoustics of Layered Media I". Springer.
//   DOI: 10.1007/978-3-642-75129-8
// - de Hoop, A. T. (1995). "Handbook of Radiation and Scattering of Waves". Academic Press.
//   ISBN: 978-0122090521

pub mod coefficients;
pub mod interface;
pub mod solver;

pub use coefficients::ReflectionTransmissionCoefficients;
pub use interface::{FsiInterface, FsiInterfaceSpec};
pub use solver::FluidStructureSolver;
