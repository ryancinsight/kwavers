//! High-speed package-form detectors, migrated to [`electra_board::audit`].

#[cfg(test)]
mod tests {
    use crate::audit::audit;
    use crate::board::{Board, NetClassKind};
    use crate::geom::{GridSpec, Nm};
    use crate::place::rotation::Rot;
    use crate::place::{Component, FootprintDef, PackageFormFactor, Placement, Role};
    use crate::rules::DesignRules;

    fn make_board() -> Board {
        let spec =
            GridSpec::cover(Nm::from_mm(50.0), Nm::from_mm(50.0), Nm::from_mm(0.5), 2).unwrap();
        Board::new(spec)
    }

    fn make_fp(role: Role, form: PackageFormFactor) -> FootprintDef {
        FootprintDef::new("TEST", (Nm::from_mm(2.0), Nm::from_mm(2.0)), role, vec![])
            .with_package_form_factor(form)
    }

    fn make_comp(fp: usize, net: Option<crate::board::NetId>) -> Component {
        Component {
            fp,
            refdes: String::new(),
            nets: vec![net],
            placement: Placement {
                pos: crate::geom::Point::new(Nm::from_mm(10.0), Nm::from_mm(10.0)),
                rot: Rot::R0,
            },
            assoc_ic: None,
            ..Component::default()
        }
    }

    /// A through-hole ActiveIc must be flagged.
    #[test]
    fn flags_through_hole_active_ic() {
        let b = make_board();
        let lib = vec![make_fp(Role::ActiveIc, PackageFormFactor::ThroughHole)];
        let comps = vec![make_comp(0, None)];
        let n = audit(&b, &comps, &lib, &DesignRules::holohv()).through_hole_high_speed_violations;
        assert_eq!(n, 1, "through-hole ActiveIc must be flagged");
    }

    /// A through-hole Decoupling cap must be flagged.
    #[test]
    fn flags_through_hole_decoupling_cap() {
        let b = make_board();
        let lib = vec![make_fp(Role::Decoupling, PackageFormFactor::ThroughHole)];
        let comps = vec![make_comp(0, None)];
        let n = audit(&b, &comps, &lib, &DesignRules::holohv()).through_hole_high_speed_violations;
        assert_eq!(n, 1, "through-hole Decoupling cap must be flagged");
    }

    /// A through-hole Passive on a CLK net must be flagged.
    #[test]
    fn flags_through_hole_passive_on_clk_net() {
        let mut b = make_board();
        let clk_net = b.add_net("CLK", NetClassKind::Signal);
        let lib = vec![make_fp(Role::Passive, PackageFormFactor::ThroughHole)];
        let comps = vec![make_comp(0, Some(clk_net))];
        let n = audit(&b, &comps, &lib, &DesignRules::holohv()).through_hole_high_speed_violations;
        assert_eq!(n, 1, "through-hole passive on CLK net must be flagged");
    }

    /// An SMT ActiveIc on a CLK net must NOT be flagged.
    #[test]
    fn passes_smt_active_ic() {
        let mut b = make_board();
        let clk_net = b.add_net("CLK", NetClassKind::Signal);
        let lib = vec![make_fp(Role::ActiveIc, PackageFormFactor::Smt)];
        let comps = vec![make_comp(0, Some(clk_net))];
        let n = audit(&b, &comps, &lib, &DesignRules::holohv()).through_hole_high_speed_violations;
        assert_eq!(n, 0, "SMT ActiveIc must not be flagged");
    }

    /// A through-hole Passive on a low-speed net must NOT be flagged.
    #[test]
    fn passes_through_hole_passive_on_low_speed_net() {
        let mut b = make_board();
        let uart_net = b.add_net("UART_TX", NetClassKind::Signal);
        let lib = vec![make_fp(Role::Passive, PackageFormFactor::ThroughHole)];
        let comps = vec![make_comp(0, Some(uart_net))];
        let n = audit(&b, &comps, &lib, &DesignRules::holohv()).through_hole_high_speed_violations;
        assert_eq!(n, 0, "through-hole passive on low-speed net must pass");
    }

    /// A component with Unknown package form factor must not be flagged.
    #[test]
    fn passes_unknown_package_form_factor() {
        let b = make_board();
        let lib = vec![make_fp(Role::ActiveIc, PackageFormFactor::Unknown)];
        let comps = vec![make_comp(0, None)];
        let n = audit(&b, &comps, &lib, &DesignRules::holohv()).through_hole_high_speed_violations;
        assert_eq!(
            n, 0,
            "Unknown package form factor is vacuous — must not flag"
        );
    }
}
