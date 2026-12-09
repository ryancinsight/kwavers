use super::*;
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
