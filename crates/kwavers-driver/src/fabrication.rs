//! Fabrication-readiness verification, delegating to [`electra_board::fabrication`].

pub use electra_board::fabrication::FabReadiness;

use crate::place::component::Component;
use crate::place::footprint::FootprintDef;

/// Whether `fp` carries pin identifiers (`pad_names`), distinguishing real imported footprints
/// from synthesized abstractions.
#[must_use]
pub fn is_exact_footprint(fp: &FootprintDef) -> bool {
    electra_board::fabrication::is_exact_footprint(&fp.to_electra())
}

/// Assess whether the placed design is fabrication-ready: every component on a real imported footprint.
#[must_use]
pub fn fabrication_readiness(comps: &[Component], lib: &[FootprintDef]) -> FabReadiness {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::fabrication::fabrication_readiness(&e_comps, &e_lib)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::{Nm, Point};
    use crate::place::component::Placement;
    use crate::place::footprint::{PadDef, Role};
    use crate::place::rotation::Rot;

    fn fp_named(name: &str, with_names: bool) -> FootprintDef {
        let mut fp = FootprintDef::new(
            name,
            (Nm::from_mm(2.0), Nm::from_mm(2.0)),
            Role::ActiveIc,
            vec![PadDef {
                offset: Point::new(Nm(0), Nm(0)),
                size: (Nm::from_mm(0.4), Nm::from_mm(0.4)),
                layers: vec![crate::board::LayerId(0)],
                power_pin: false,
            }],
        );
        if with_names {
            fp.pad_names = vec!["1".into()]; // as the importer would populate
        }
        fp
    }

    fn comp(fp: usize) -> Component {
        Component {
            fp,
            nets: vec![None],
            refdes: "U".into(),
            placement: Placement {
                pos: Point::new(Nm(0), Nm(0)),
                rot: Rot::R0,
            },
            assoc_ic: None,
            locked: false,
            ..Default::default()
        }
    }

    #[test]
    fn flags_abstraction_footprints_as_not_ready() {
        let lib = vec![
            fp_named("HV7355-abstract", false),
            fp_named("ISO7740-real", true),
        ];
        let comps = vec![comp(0), comp(0), comp(1)];
        let r = fabrication_readiness(&comps, &lib);
        assert_eq!(r.exact, 1);
        assert_eq!(r.abstraction, 2);
        assert_eq!(
            r.abstraction_footprints,
            vec!["HV7355-abstract".to_string()]
        );
        assert!(
            !r.ready,
            "any abstraction footprint ⇒ not fabrication-ready"
        );
    }

    #[test]
    fn all_exact_is_ready() {
        let lib = vec![fp_named("HV7355-real", true)];
        let comps = vec![comp(0), comp(0)];
        let r = fabrication_readiness(&comps, &lib);
        assert!(r.ready && r.abstraction == 0 && r.exact == 2);
    }
}
