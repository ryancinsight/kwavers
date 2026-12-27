//! Native SVG renderer for routed PCB boards, delegating to [`electra_board::render`].

use crate::board::Board;
use crate::place::component::Component;
use crate::place::footprint::FootprintDef;

/// Render the routed board as an SVG string.
#[must_use]
pub fn render_board_svg(board: &Board, comps: &[Component], lib: &[FootprintDef]) -> String {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::render::render_board_svg(board, &e_comps, &e_lib)
}

/// Write [`render_board_svg`] output to `path`.
///
/// # Errors
///
/// Returns `Err(String)` when a parent directory cannot be created or the SVG cannot be written.
pub fn save_board_svg(
    path: &std::path::Path,
    board: &Board,
    comps: &[Component],
    lib: &[FootprintDef],
) -> Result<(), String> {
    let e_comps: Vec<_> = comps.iter().map(Component::to_electra).collect();
    let e_lib: Vec<_> = lib.iter().map(FootprintDef::to_electra).collect();
    electra_board::render::save_board_svg(path, board, &e_comps, &e_lib)
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{LayerId, NetClassKind};
    use crate::geom::{GridSpec, Nm, Point};
    use crate::place::component::{Component, Placement};
    use crate::place::footprint::{PadDef, Role};
    use crate::place::rotation::Rot;

    #[test]
    fn render_uses_real_rotated_pad_size() {
        let spec =
            GridSpec::cover(Nm::from_mm(12.0), Nm::from_mm(12.0), Nm::from_mm(1.0), 2).unwrap();
        let mut board = Board::new(spec);
        let net = board.add_net("PWR", NetClassKind::Power);
        let footprint = FootprintDef::new(
            "J",
            (Nm::from_mm(4.0), Nm::from_mm(4.0)),
            Role::Connector,
            vec![PadDef {
                offset: Point::new(Nm(0), Nm(0)),
                size: (Nm::from_mm(3.0), Nm::from_mm(1.0)),
                layers: vec![LayerId(0)],
                power_pin: false,
            }],
        );
        let component = Component {
            fp: 0,
            nets: vec![Some(net)],
            refdes: "J1".into(),
            placement: Placement {
                pos: Point::new(Nm::from_mm(5.0), Nm::from_mm(5.0)),
                rot: Rot::R90,
            },
            assoc_ic: None,
            locked: true,
            ..Default::default()
        };

        let svg = render_board_svg(&board, &[component], &[footprint]);

        assert!(
            svg.contains("width=\"1.0000\" height=\"3.0000\""),
            "R90 pad render must swap footprint pad width/height instead of using fixed pseudo-pad size"
        );
        assert!(
            svg.contains("<title>J1 pad ? at 5.000,5.000 mm</title>"),
            "pad tooltip must identify the real refdes/pad coordinate"
        );
    }
}
