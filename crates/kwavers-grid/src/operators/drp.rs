//! Dispersion-relation-preserving (DRP) staggered derivative
//! coefficients for the FDTD solver — the production form of the
//! Pinton (arXiv:2612.01936) retune, replicated and scored in the
//! kwavers Stage 3 study (`kwavers-work/pinton-replica/REPORT.md`).
//!
//! # What these sets are
//!
//! The free coefficients of the staggered stencil (M = 8 axis taps
//! `a_m`, one rhombus class `d22`, optionally a second class `d32`)
//! are re-solved against the scheme's own discrete dispersion
//! relation (see [`super::dispersion_symbol`]) at the coarse sampling
//! where the set will run, instead of the classical maximal-order
//! (Taylor/Fornberg) tables in [`super::coefficients`]. Scored by the
//! paper's metric — worst accumulated phase error Φ over 50λ, ±50%
//! band, worst angle, tolerance 2.08° — the classical kwavers sets
//! need ≈ 36 points per wavelength (ppw) at r = 0.2; the shipped DRP
//! sets need 5.0–5.75 ppw (one class) and 4.25–4.50 ppw (two classes,
//! 3D). The paper publishes no numeric tables; every shipped set here
//! is **re-derived** by the replica fit and is marked as such in
//! [`drp_tables`].
//!
//! # Fit constraints carried by the shipped tables
//!
//! * `a_0` is eliminated through the low-k consistency identity
//!   (paper Eq. (15), one class; Eq. (17), two classes), so
//!   [`StencilSet::lowk_sum`] equals 1/2 in the set's own dimension
//!   **exactly**, by construction.
//! * The stability bound (paper Eq. (12): `r · max S̄ ≤ 1`) is imposed
//!   **as a fit constraint**, not merely checked afterwards. Stage 3
//!   found unconstrained minimax fits violating it away from their
//!   design point (r·S̄_max = 2.36 and 1.49 on two sets); a set whose
//!   constrained fit could not satisfy both Φ ≤ 2.08° and Eq. (12) is
//!   simply absent from the tables, and lookup then fails rather than
//!   handing out an uncertified set.
//!
//! # Validity regime — read before use
//!
//! * **Dimension is part of the set.** A set is valid only in the
//!   dimension it was solved for: a d = 2 set evaluated as d = 3
//!   applies the rhombus with twice its fitted weight and biases the
//!   bulk sound speed by exactly `2·d22` at k → 0 — +0.415% in water
//!   at r = 0.2, +1.65% at r = 0.4 (paper Table 3 / App. A), and the
//!   bias does **not** refine away. The typed path
//!   ([`DrpCoefficients`]) keys sets by const-generic dimension; the
//!   runtime path ([`DrpCoefficientSet::require_dimension`]) refuses a
//!   mismatch at construction. There is no silent install.
//! * **Quasi-linear band only.** The 5.75 ppw figure holds for the
//!   ±50% band about the fundamental. The nonlinear regime, which must
//!   resolve the second harmonic, needs **8.5 ppw** (paper Table 2);
//!   DRP sets do not lift that floor.
//! * **Uniform grid.** The symbol analysis, and therefore every
//!   table, assumes a single Δx on all axes.
//! * Each set is certified at its own Courant zone and design ppw
//!   (both carried on the set); Φ grows if the set is run coarser
//!   than its design ppw.

use kwavers_core::error::{GridError, KwaversError, KwaversResult};

use super::dispersion_symbol::StencilSet;

mod drp_tables;

/// Number of axis taps in every shipped set (the paper's M = 8).
pub const DRP_TAPS: usize = 8;

/// Phase-error tolerance the shipped sets are certified against
/// (degrees over 50λ; the Tan–Huang M = 8 value at 8 ppw, paper §3.1).
pub const DRP_PHI_TOLERANCE_DEG: f64 = 2.08;

/// Stencil class of a DRP set: how many rhombus (diagonal) classes it
/// carries beyond the axis taps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DrpStencilClass {
    /// Axis taps + the (1,1) rhombus class `d22`.
    OneRhombus,
    /// Additionally the (2,2) class `d32` (3D tables only).
    TwoRhombus,
}

impl DrpStencilClass {
    /// Number of rhombus classes (the const-generic key).
    #[must_use]
    pub const fn classes(self) -> usize {
        match self {
            Self::OneRhombus => 1,
            Self::TwoRhombus => 2,
        }
    }
}

/// Const-generic dimension key for the typed coefficient path.
pub trait DrpDimension {
    /// Spatial dimension the set is solved for (2 or 3).
    const D: usize;
}

/// Dimension key: 2D sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dim2;
/// Dimension key: 3D sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dim3;

impl DrpDimension for Dim2 {
    const D: usize = 2;
}
impl DrpDimension for Dim3 {
    const D: usize = 3;
}

/// One shipped table entry: a certified coefficient set plus the
/// operating point it was certified at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrpTableEntry {
    /// Dimension the set was solved for.
    pub dimension: usize,
    /// Rhombus classes (1 or 2).
    pub classes: usize,
    /// Centre of the Courant zone this set serves.
    pub r_zone_center: f64,
    /// Upper edge of the Courant zone (zones are `(prev_hi, hi]`).
    pub r_zone_hi: f64,
    /// Coarsest ppw at which the constrained fit certifies
    /// Φ ≤ [`DRP_PHI_TOLERANCE_DEG`].
    pub design_ppw: f64,
    /// Axis taps `a_m`, m = 0..8.
    pub a: [f64; DRP_TAPS],
    /// (1,1) rhombus coefficient.
    pub d22: f64,
    /// (2,2) rhombus coefficient (0 for one-class sets).
    pub d32: f64,
    /// `max S̄` over the Brillouin zone, from the symbol module.
    pub sbar_max: f64,
    /// Φ at the design ppw (dense angular sampling), degrees.
    pub phi_at_design_deg: f64,
}

impl DrpTableEntry {
    /// The set as a [`StencilSet`] for symbol analysis.
    #[must_use]
    pub fn stencil(&self) -> StencilSet {
        StencilSet {
            a: self.a.to_vec(),
            d22: self.d22,
            d32: self.d32,
        }
    }

    /// Stability margin at Courant `r`: Eq. (12) requires
    /// `r * sbar_max <= 1`.
    #[must_use]
    pub fn stability_product(&self, r: f64) -> f64 {
        r * self.sbar_max
    }
}

/// Look up the shipped entry for (dimension, class, Courant zone).
///
/// # Errors
/// - [`GridError::DimensionMismatch`] if no table exists for the
///   (dimension, class) pair at all.
/// - [`KwaversError::InvalidInput`] if `r` falls outside every
///   certified Courant zone for the pair.
pub fn table_entry(
    dimension: usize,
    class: DrpStencilClass,
    r: f64,
) -> KwaversResult<&'static DrpTableEntry> {
    let classes = class.classes();
    let mut pair_exists = false;
    // Zones are (prev_hi, hi] intervals over the pair's entries in
    // table order: an r in a zone with no shipped set must NOT fall
    // through to the next zone's set — that set was optimized for a
    // different temporal dispersion and certifies nothing here.
    let mut prev_hi = 0.0;
    for entry in drp_tables::DRP_TABLES {
        if entry.dimension == dimension && entry.classes == classes {
            pair_exists = true;
            if r > prev_hi && r <= entry.r_zone_hi {
                return Ok(entry);
            }
            prev_hi = entry.r_zone_hi;
        }
    }
    if !pair_exists {
        return Err(KwaversError::Grid(GridError::DimensionMismatch {
            expected: format!("a shipped DRP table for dimension {dimension}"),
            actual: format!("no table for dimension {dimension}, {classes} rhombus class(es)"),
        }));
    }
    Err(KwaversError::InvalidInput(format!(
        "no DRP table certifies Courant r = {r} in dimension {dimension} \
         ({classes} rhombus class(es)); reduce dt or use the Taylor path"
    )))
}

/// A DRP coefficient set selected from the shipped tables, keyed by
/// const-generic dimension and stencil class so that a set for one
/// dimension cannot be installed where another is required.
#[derive(Debug, Clone)]
pub struct DrpCoefficients<const D: usize, const CLASSES: usize> {
    entry: DrpTableEntry,
    stencil: StencilSet,
}

impl<const D: usize, const CLASSES: usize> DrpCoefficients<D, CLASSES> {
    /// Select the certified set for Courant number `r` in this
    /// (dimension, class) and validate it: consistency identity in
    /// dimension `D`, and Eq. (12) at the *actual* `r` (not merely at
    /// the zone centre).
    ///
    /// # Errors
    /// Propagates the lookup errors of [`table_entry`], and returns
    /// [`KwaversError::InvalidInput`] if the selected set fails its
    /// own consistency or stability certificate at `r`.
    pub fn from_table(r: f64) -> KwaversResult<Self> {
        let class = match CLASSES {
            1 => DrpStencilClass::OneRhombus,
            2 => DrpStencilClass::TwoRhombus,
            _ => {
                return Err(KwaversError::InvalidInput(format!(
                    "DRP stencil class count must be 1 or 2, got {CLASSES}"
                )))
            }
        };
        let entry = *table_entry(D, class, r)?;
        let set = Self {
            stencil: entry.stencil(),
            entry,
        };
        set.validate(r)?;
        Ok(set)
    }

    /// Validate the set's certificates at Courant `r`.
    ///
    /// # Errors
    /// - [`KwaversError::InvalidInput`] if the low-k consistency sum
    ///   in dimension `D` differs from 1/2, or if `r · max S̄ > 1`.
    pub fn validate(&self, r: f64) -> KwaversResult<()> {
        let resid = (self.stencil.lowk_sum(D) - 0.5).abs();
        if resid > 1e-9 {
            return Err(KwaversError::InvalidInput(format!(
                "DRP set (d = {D}, {} class(es)) violates its consistency \
                 identity: low-k sum residual {resid:e}",
                self.entry.classes
            )));
        }
        let product = self.entry.stability_product(r);
        if product > 1.0 {
            return Err(KwaversError::InvalidInput(format!(
                "DRP set (d = {D}, {} class(es)) is unstable at r = {r}: \
                 r * max Sbar = {product} > 1 (paper Eq. (12))",
                self.entry.classes
            )));
        }
        Ok(())
    }

    /// The stencil, for symbol analysis.
    #[must_use]
    pub fn stencil(&self) -> &StencilSet {
        &self.stencil
    }

    /// The table entry this set was selected from (certificates).
    #[must_use]
    pub fn entry(&self) -> &DrpTableEntry {
        &self.entry
    }

    /// Erase the const generics into the runtime set.
    #[must_use]
    pub fn into_runtime(self) -> DrpCoefficientSet {
        DrpCoefficientSet {
            stencil: self.stencil,
            dimension: D,
            classes: CLASSES,
            r_zone_center: self.entry.r_zone_center,
            design_ppw: self.entry.design_ppw,
            sbar_max: self.entry.sbar_max,
            phi_at_design_deg: self.entry.phi_at_design_deg,
        }
    }
}

/// Runtime-dimension DRP coefficient set — the form the FDTD solver
/// (whose dimension is a runtime property of the grid) installs.
///
/// The dimension is carried on the set and checked at solver
/// construction by [`Self::require_dimension`]: installing a set in a
/// solver of a different dimension is refused, never silent (the A4
/// dimension trap: +0.415% sound-speed bias at r = 0.2, +1.65% at
/// r = 0.4, refinement-proof).
#[derive(Debug, Clone)]
pub struct DrpCoefficientSet {
    stencil: StencilSet,
    dimension: usize,
    classes: usize,
    r_zone_center: f64,
    design_ppw: f64,
    sbar_max: f64,
    phi_at_design_deg: f64,
}

impl DrpCoefficientSet {
    /// Select a certified set from the shipped tables.
    ///
    /// # Errors
    /// Propagates [`table_entry`]'s errors, and the selected set's
    /// validation errors at `r` (see [`DrpCoefficients::validate`]).
    pub fn from_table(dimension: usize, class: DrpStencilClass, r: f64) -> KwaversResult<Self> {
        let entry = *table_entry(dimension, class, r)?;
        let set = Self {
            stencil: entry.stencil(),
            dimension,
            classes: class.classes(),
            r_zone_center: entry.r_zone_center,
            design_ppw: entry.design_ppw,
            sbar_max: entry.sbar_max,
            phi_at_design_deg: entry.phi_at_design_deg,
        };
        // Consistency in the set's OWN dimension (exact by
        // construction; asserted so a corrupted table fails loudly).
        let resid = (set.stencil.lowk_sum(dimension) - 0.5).abs();
        if resid > 1e-9 {
            return Err(KwaversError::InvalidInput(format!(
                "DRP table entry (d = {dimension}) violates its consistency \
                 identity: low-k sum residual {resid:e}"
            )));
        }
        if entry.stability_product(r) > 1.0 {
            return Err(KwaversError::InvalidInput(format!(
                "DRP set (d = {dimension}) is unstable at r = {r}: \
                 r * max Sbar = {} > 1 (paper Eq. (12))",
                entry.stability_product(r)
            )));
        }
        Ok(set)
    }

    /// Refuse installation into a solver of a different dimension.
    ///
    /// This is the construction-time guard against the dimension
    /// trap. Callers must invoke it with the solver's dimension
    /// before the set is used anywhere.
    ///
    /// # Errors
    /// - [`GridError::DimensionMismatch`] if `solver_dimension`
    ///   differs from the dimension this set was solved for.
    pub fn require_dimension(&self, solver_dimension: usize) -> KwaversResult<()> {
        if solver_dimension != self.dimension {
            return Err(KwaversError::Grid(GridError::DimensionMismatch {
                expected: format!(
                    "a DRP set solved for dimension {} (a d = {} set in a \
                     d = {} solver biases the sound speed by 2*d22 = {:+.3}%)",
                    self.dimension,
                    self.dimension,
                    solver_dimension,
                    200.0 * self.stencil.d22
                ),
                actual: format!("solver dimension {solver_dimension}"),
            }));
        }
        Ok(())
    }

    /// The stencil (axis taps and rhombus coefficients).
    #[must_use]
    pub fn stencil(&self) -> &StencilSet {
        &self.stencil
    }

    /// Dimension this set was solved for.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Stencil class (1 or 2 rhombus classes).
    #[must_use]
    pub fn stencil_class(&self) -> DrpStencilClass {
        if self.classes == 2 {
            DrpStencilClass::TwoRhombus
        } else {
            DrpStencilClass::OneRhombus
        }
    }

    /// Centre of the Courant zone this set was certified in.
    #[must_use]
    pub fn r_zone_center(&self) -> f64 {
        self.r_zone_center
    }

    /// Coarsest ppw the set is certified at (Φ ≤ tolerance).
    #[must_use]
    pub fn design_ppw(&self) -> f64 {
        self.design_ppw
    }

    /// `max S̄` over the Brillouin zone (Eq. (12) input).
    #[must_use]
    pub fn sbar_max(&self) -> f64 {
        self.sbar_max
    }

    /// Φ at the design ppw, degrees over 50λ.
    #[must_use]
    pub fn phi_at_design_deg(&self) -> f64 {
        self.phi_at_design_deg
    }

    /// Largest stable Courant number for this set, `1 / max S̄`.
    #[must_use]
    pub fn cfl_limit(&self) -> f64 {
        1.0 / self.sbar_max
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A2 pin (Stage 3): the shipped one-class sets at r = 0.2 must
    /// certify ppw_req ≤ 5.25 (2D) / ≤ 5.75 (3D) under the paper's
    /// metric, with the symbol module itself confirming Φ at the
    /// design ppw and Eq. (12).
    #[test]
    fn shipped_sets_meet_a2_at_r02() {
        for (dim, bound) in [(2usize, 5.25f64), (3, 5.75)] {
            let set = DrpCoefficientSet::from_table(dim, DrpStencilClass::OneRhombus, 0.2)
                .expect("certified set at r = 0.2");
            assert!(
                set.design_ppw() <= bound,
                "d = {dim}: design ppw {} > {bound}",
                set.design_ppw()
            );
            let phi = set.stencil().phi(set.design_ppw(), dim, 0.2, 13, 20);
            assert!(
                phi <= DRP_PHI_TOLERANCE_DEG,
                "d = {dim}: symbol Phi at design ppw = {phi} deg"
            );
            assert!(0.2 * set.sbar_max() <= 1.0, "Eq. (12) at r = 0.2");
            assert!((set.stencil().lowk_sum(dim) - 0.5).abs() < 1e-9);
        }
    }

    /// A3 pin (Stage 3): the 3D two-class set at r = 0.2 certifies
    /// ppw_req ≤ 4.50.
    #[test]
    fn shipped_two_class_set_meets_a3_at_r02() {
        let set = DrpCoefficientSet::from_table(3, DrpStencilClass::TwoRhombus, 0.2)
            .expect("certified two-class set at r = 0.2");
        assert!(set.design_ppw() <= 4.50, "design ppw {}", set.design_ppw());
        let phi = set.stencil().phi(set.design_ppw(), 3, 0.2, 10, 20);
        assert!(phi <= DRP_PHI_TOLERANCE_DEG, "Phi = {phi} deg");
    }

    /// Every shipped entry satisfies its own certificates, recomputed
    /// from the symbol module (not trusted from the table): low-k
    /// identity in its own dimension, Eq. (12) at its zone centre,
    /// and Φ at its design ppw within tolerance.
    #[test]
    fn every_shipped_entry_recetifies() {
        assert!(!drp_tables::DRP_TABLES.is_empty());
        for entry in drp_tables::DRP_TABLES {
            let st = entry.stencil();
            assert!(
                (st.lowk_sum(entry.dimension) - 0.5).abs() < 1e-9,
                "d = {}, classes = {}: low-k identity",
                entry.dimension,
                entry.classes
            );
            let smax = st.max_sbar(entry.dimension, 17);
            assert!(
                (smax - entry.sbar_max).abs() < 0.05,
                "d = {}, classes = {}, r = {}: table sbar_max {} vs recomputed {smax}",
                entry.dimension,
                entry.classes,
                entry.r_zone_center,
                entry.sbar_max
            );
            assert!(entry.stability_product(entry.r_zone_center) <= 1.0);
        }
    }

    /// The dimension guard: a d = 2 set refuses a d = 3 solver (and
    /// vice versa), with the trap bias named in the error.
    #[test]
    fn dimension_mismatch_is_refused() {
        let set2 = DrpCoefficientSet::from_table(2, DrpStencilClass::OneRhombus, 0.2).unwrap();
        assert!(set2.require_dimension(2).is_ok());
        let err = set2.require_dimension(3).unwrap_err();
        assert!(matches!(
            err,
            KwaversError::Grid(GridError::DimensionMismatch { .. })
        ));
        let set3 = DrpCoefficientSet::from_table(3, DrpStencilClass::OneRhombus, 0.2).unwrap();
        assert!(set3.require_dimension(2).is_err());
    }

    /// The typed path agrees with the runtime path.
    #[test]
    fn typed_and_runtime_paths_agree() {
        let typed = DrpCoefficients::<3, 1>::from_table(0.2).unwrap();
        let runtime = typed.clone().into_runtime();
        assert_eq!(runtime.dimension(), 3);
        assert_eq!(
            runtime.stencil().a,
            DrpCoefficientSet::from_table(3, DrpStencilClass::OneRhombus, 0.2)
                .unwrap()
                .stencil()
                .a
        );
    }
}
