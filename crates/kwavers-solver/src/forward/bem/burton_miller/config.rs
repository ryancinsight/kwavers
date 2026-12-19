use kwavers_core::constants::numerical::TWO_PI;
use kwavers_math::fft::Complex64;

/// Burton–Miller coupling constant α in `CBIE + α·HBIE`.
///
/// # Sign convention
///
/// The Green's function is G = e^{ikR}/(4πR), i.e. time dependence
/// e^{−iωt} (outgoing waves). The boundary equations are written with the
/// normal ν pointing **out of the acoustic domain** (into the scatterer for an
/// exterior problem):
/// ```text
/// CBIE: ½p + K_ν p = S q_ν          HBIE: ½q_ν + T p = K'_ν q_ν
/// ```
/// The combined equation is uniquely solvable at every real k for any
/// Im α ≠ 0 (Burton & Miller 1971, Proc. R. Soc. Lond. A 323:201, §4).
/// |α| = 1/k balances the orders of the CBIE and HBIE parts and is close to
/// the condition-number optimum (Amini 1990, Appl. Anal. 35:75; Kress 1985,
/// Q. J. Mech. Appl. Math. 38:323). With the normal pointing into the fluid
/// and both jump terms +½, the standard choice is η = +i/k (Marburg 2016,
/// J. Comput. Acoust. 24:1550016); since ν = −n_fluid that is
/// **α = −i/k** here, the [`Coupling::Optimal`] default. On a sphere the
/// two signs give spectra of equal modulus, so the sign is a convention
/// choice, not an accuracy one; the modulus is not.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Coupling {
    /// α = 0: the conventional BIE alone (not unique at interior
    /// eigenfrequencies).
    Cbie,
    /// α = −i/k (see the type docs); α = 0 at k = 0.
    #[default]
    Optimal,
    /// A caller-chosen α.
    Fixed(Complex64),
}

impl Coupling {
    /// The coupling constant at wavenumber `k`.
    #[must_use]
    pub fn alpha(self, k: f64) -> Complex64 {
        match self {
            Self::Cbie => Complex64::ZERO,
            Self::Optimal if k > 0.0 => Complex64::new(0.0, -1.0 / k),
            Self::Optimal => Complex64::ZERO,
            Self::Fixed(alpha) => alpha,
        }
    }
}

/// Which side of the closed boundary mesh holds the acoustic medium, for
/// mesh triangles wound counter-clockwise seen from outside (outward normal n).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AcousticSide {
    /// The medium is inside the mesh (ν = n).
    Interior,
    /// The medium is outside the mesh, as in scattering and radiation
    /// (ν = −n).
    #[default]
    Exterior,
}

impl AcousticSide {
    /// σ in ν = σ·n.
    #[must_use]
    pub fn sign(self) -> f64 {
        match self {
            Self::Interior => 1.0,
            Self::Exterior => -1.0,
        }
    }
}

/// How the boundary fields are represented and where the equations are
/// enforced. One assembler serves every variant (see
/// [`super::BurtonMillerAssembler`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Discretisation {
    /// Continuous linear elements collocated at the mesh nodes. CBIE only:
    /// the HBIE is undefined at the nodes of C⁰ elements (Martin & Rizzo
    /// 1996, Proc. R. Soc. Lond. A 452:2759), so α ≠ 0 is refused. The free
    /// term is the polyhedral solid angle from the rigid-body identity.
    NodalLinear,
    /// Discontinuous linear elements: three unknowns per triangle at the
    /// interior points with barycentric coordinates (⅔, ⅙, ⅙) and
    /// permutations. Every collocation point is a smooth point of the
    /// (flat) surface, so both jump terms are exactly ½ and the hypersingular
    /// self-integral is a Guiggiani finite part.
    DiscontinuousLinear,
    /// Continuous piecewise-linear elements tested by the same hat functions
    /// (Galerkin), one unknown per mesh node. The hypersingular operator is
    /// assembled in Maue's integration-by-parts form, which leaves only
    /// weakly singular kernels, and the touching element pairs are
    /// integrated by Sauter–Schwab rules, so α ≠ 0 is fully supported. The
    /// L² error of the surface pressure is O(h²) (Aubin–Nitsche duality,
    /// Sauter & Schwab 2011, ch. 4), against O(h) for discontinuous
    /// collocation of the HBIE. This is the default.
    #[default]
    GalerkinLinear,
}

/// Configuration of the Burton–Miller boundary-element assembler.
///
/// Equal configurations assemble equal systems on the same mesh, which is
/// what `BemSolver` keys its cached systems by.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurtonMillerConfig {
    /// Wavenumber k = 2πf/c (rad/m).
    pub wavenumber: f64,
    /// Frequency (Hz).
    pub frequency: f64,
    /// Sound speed (m/s).
    pub sound_speed: f64,
    /// Coupling constant α of `CBIE + α·HBIE`.
    pub coupling: Coupling,
    /// Side of the mesh that holds the medium.
    pub side: AcousticSide,
    /// Boundary discretisation.
    pub discretisation: Discretisation,
}

impl BurtonMillerConfig {
    /// Exterior problem at `frequency` in a medium of `sound_speed`, with the
    /// optimal coupling and Galerkin linear elements.
    #[must_use]
    pub fn new(frequency: f64, sound_speed: f64) -> Self {
        Self {
            wavenumber: TWO_PI * frequency / sound_speed,
            frequency,
            sound_speed,
            coupling: Coupling::Optimal,
            side: AcousticSide::Exterior,
            discretisation: Discretisation::GalerkinLinear,
        }
    }

    /// Use a fixed coupling constant α.
    #[must_use]
    pub fn with_coupling_alpha(mut self, alpha: Complex64) -> Self {
        self.coupling = Coupling::Fixed(alpha);
        self
    }

    /// Use the given coupling rule.
    #[must_use]
    pub fn with_coupling(mut self, coupling: Coupling) -> Self {
        self.coupling = coupling;
        self
    }

    /// Put the medium on the given side of the mesh.
    #[must_use]
    pub fn with_side(mut self, side: AcousticSide) -> Self {
        self.side = side;
        self
    }

    /// Use the given discretisation.
    #[must_use]
    pub fn with_discretisation(mut self, discretisation: Discretisation) -> Self {
        self.discretisation = discretisation;
        self
    }

    /// The coupling constant α at this configuration's wavenumber.
    #[must_use]
    pub fn alpha(&self) -> Complex64 {
        self.coupling.alpha(self.wavenumber)
    }
}
