//! Decoupling-capacitor audit detectors, migrated to [`electra_board::audit`].

#[cfg(test)]
mod tests {
    use crate::audit::audit;
    use crate::board::Board;
    use crate::geom::{GridSpec, Nm};
    use crate::place::{Component, FootprintDef, PadDef, Placement, Role};
    use crate::rules::{DesignRules, DielectricGrade};

    fn make_board() -> Board {
        let spec =
            GridSpec::cover(Nm::from_mm(50.0), Nm::from_mm(50.0), Nm::from_mm(0.5), 2).unwrap();
        Board::new(spec)
    }

    fn ic_fp() -> FootprintDef {
        FootprintDef::new(
            "U",
            (Nm::from_mm(4.0), Nm::from_mm(4.0)),
            Role::ActiveIc,
            vec![PadDef {
                offset: crate::geom::Point::new(Nm(0), Nm(0)),
                size: (Nm::from_mm(0.5), Nm::from_mm(0.5)),
                layers: vec![crate::board::LayerId(0)],
                power_pin: true,
            }],
        )
    }

    fn cap_fp() -> FootprintDef {
        FootprintDef::new(
            "C",
            (Nm::from_mm(1.0), Nm::from_mm(0.5)),
            Role::Decoupling,
            vec![],
        )
    }

    fn make_comp(fp: usize, x: f64, y: f64, assoc: Option<usize>) -> Component {
        Component {
            fp,
            refdes: String::new(),
            nets: vec![],
            placement: Placement {
                pos: crate::geom::Point::new(Nm::from_mm(x), Nm::from_mm(y)),
                ..Placement::default()
            },
            assoc_ic: assoc,
            ..Component::default()
        }
    }

    /// IC at (10,10); cap at (10,10) is 0 mm from the power pin — passes the 3 mm budget.
    /// Cap at (20,10) is 10 mm away — exceeds the 3 mm budget.
    #[test]
    fn flags_cap_too_far_from_ic_power_pin() {
        let b = make_board();
        let lib = vec![ic_fp(), cap_fp()];
        let comps = vec![
            make_comp(0, 10.0, 10.0, None),    // IC (index 0)
            make_comp(1, 10.0, 10.0, Some(0)), // NEAR cap: 0 mm from pin
            make_comp(1, 20.0, 10.0, Some(0)), // FAR cap: 10 mm from pin
        ];
        let mut rules = DesignRules::holohv();
        rules.max_decoupling_cap_distance = Nm::from_mm(3.0);
        let rep = audit(&b, &comps, &lib, &rules);
        assert_eq!(
            rep.decoupling_cap_distance_violations, 1,
            "only the far cap must be flagged"
        );
        assert!(
            rep.hotspots
                .iter()
                .any(|p| (p.x.to_mm() - 20.0).abs() < 1e-3),
            "hotspot should include far cap at x=20 mm"
        );
    }

    #[test]
    fn passes_when_all_caps_within_budget() {
        let b = make_board();
        let lib = vec![ic_fp(), cap_fp()];
        let comps = vec![
            make_comp(0, 10.0, 10.0, None),    // IC
            make_comp(1, 11.0, 10.0, Some(0)), // 1 mm away — passes 3 mm budget
        ];
        let rules = DesignRules::holohv();
        let n = audit(&b, &comps, &lib, &rules).decoupling_cap_distance_violations;
        assert_eq!(n, 0);
    }

    // ---- dielectric grade tests ------------------------------------------

    fn make_decoupling_fp_with_grade(grade: DielectricGrade) -> FootprintDef {
        cap_fp().with_dielectric_grade(grade)
    }

    fn make_decoupling_comp(fp: usize) -> Component {
        make_comp(fp, 5.0, 5.0, None)
    }

    /// A Y5V cap must be flagged when min_grade is X7R.
    #[test]
    fn flags_y5v_cap_when_min_grade_is_x7r() {
        let b = make_board();
        let lib = vec![make_decoupling_fp_with_grade(DielectricGrade::Y5v)];
        let comps = vec![make_decoupling_comp(0)];
        let rules = DesignRules::holohv(); // min_decoupling_cap_grade = X7r
        let n = audit(&b, &comps, &lib, &rules).cap_dielectric_grade_violations;
        assert_eq!(n, 1, "Y5V is below X7R floor and must be flagged");
    }

    /// A Z5U cap must also be flagged when min_grade is X7R.
    #[test]
    fn flags_z5u_cap_when_min_grade_is_x7r() {
        let b = make_board();
        let lib = vec![make_decoupling_fp_with_grade(DielectricGrade::Z5u)];
        let comps = vec![make_decoupling_comp(0)];
        let rules = DesignRules::holohv();
        let n = audit(&b, &comps, &lib, &rules).cap_dielectric_grade_violations;
        assert_eq!(n, 1, "Z5U is below X7R floor and must be flagged");
    }

    /// An X7R cap exactly meets the floor — must pass.
    #[test]
    fn passes_x7r_cap_at_x7r_floor() {
        let b = make_board();
        let lib = vec![make_decoupling_fp_with_grade(DielectricGrade::X7r)];
        let comps = vec![make_decoupling_comp(0)];
        let rules = DesignRules::holohv();
        let n = audit(&b, &comps, &lib, &rules).cap_dielectric_grade_violations;
        assert_eq!(n, 0, "X7R at X7R floor must pass");
    }

    /// A COG cap exceeds the floor — must pass.
    #[test]
    fn passes_cog_cap_at_x7r_floor() {
        let b = make_board();
        let lib = vec![make_decoupling_fp_with_grade(DielectricGrade::Cog)];
        let comps = vec![make_decoupling_comp(0)];
        let rules = DesignRules::holohv();
        let n = audit(&b, &comps, &lib, &rules).cap_dielectric_grade_violations;
        assert_eq!(n, 0, "COG is better than X7R floor — must pass");
    }

    /// An Unknown-grade cap is vacuous — must pass regardless of floor.
    #[test]
    fn passes_unknown_grade_regardless_of_floor() {
        let b = make_board();
        let lib = vec![cap_fp()]; // DielectricGrade::Unknown (default)
        let comps = vec![make_decoupling_comp(0)];
        let rules = DesignRules::holohv();
        let n = audit(&b, &comps, &lib, &rules).cap_dielectric_grade_violations;
        assert_eq!(n, 0, "Unknown grade is vacuous — must not be flagged");
    }

    /// min_decoupling_cap_grade == Unknown makes the entire check vacuous.
    #[test]
    fn vacuous_when_min_grade_is_unknown() {
        let b = make_board();
        let lib = vec![make_decoupling_fp_with_grade(DielectricGrade::Y5v)];
        let comps = vec![make_decoupling_comp(0)];
        let mut rules = DesignRules::holohv();
        rules.min_decoupling_cap_grade = DielectricGrade::Unknown;
        let n = audit(&b, &comps, &lib, &rules).cap_dielectric_grade_violations;
        assert_eq!(n, 0, "Unknown min grade makes check vacuous");
    }
}
