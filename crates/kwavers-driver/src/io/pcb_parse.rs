//! Minimal KiCad `.kicad_pcb` board reader, delegating to [`electra_board::kicad::parse_kicad_pcb_on_grid`].

use electra_board::kicad::PcbGridError;

use crate::board::Board;
use crate::geom::Nm;

/// Default grid pitch used when reading a `.kicad_pcb` onto a discrete grid (0.25 mm = 250_000 nm).
const PITCH_NM: i64 = 250_000;

/// Parse a KiCad `.kicad_pcb` (v6–v10) S-expression document into a [`Board`].
///
/// # Errors
///
/// Returns [`crate::Error::Manifest`] if the S-expression syntax is invalid or the root form is not
/// `(kicad_pcb …)`, or [`crate::Error::Geometry`] if the computed grid would be empty.
pub fn parse_kicad_pcb(text: &str) -> crate::Result<Board> {
    let root = crate::place::sexpr::parse_sexpr(text)?;
    let _items = root
        .as_list()
        .ok_or_else(|| crate::error::manifest::parse_msg("kicad_pcb root must be a list"))?;
    electra_board::kicad::parse_kicad_pcb_on_grid(text, Nm(PITCH_NM)).map_err(|err| match err {
        PcbGridError::Parse(e) => crate::error::manifest::parse_msg(e.to_string()),
        PcbGridError::Grid(_) => crate::Error::Geometry(crate::error::Geometry::EmptyGrid),
    })
}

#[cfg(test)]
fn nm(mm: f64) -> Nm {
    Nm((mm * 1.0e6).round() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{LayerId, ViaKind};

    /// A minimal 2-layer PCB: one net, one pad, one segment.
    const MINIMAL_PCB: &str = r#"(kicad_pcb
  (version 20241229)
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (25 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "GND")
  (footprint "Test:R"
    (layer "F.Cu")
    (at 10 10 0)
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "GND"))
    (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net 1 "GND"))
  )
  (segment (start 10 10) (end 12 10) (width 0.25) (layer "F.Cu") (net 1))
  (gr_line (start 0 0) (end 20 0) (layer "Edge.Cuts"))
  (gr_line (start 20 0) (end 20 20) (layer "Edge.Cuts"))
  (gr_line (start 20 20) (end 0 20) (layer "Edge.Cuts"))
  (gr_line (start 0 20) (end 0 0) (layer "Edge.Cuts"))
)"#;

    #[test]
    fn parse_minimal_pcb_net_count() {
        let board = parse_kicad_pcb(MINIMAL_PCB).expect("minimal PCB must parse");
        assert_eq!(board.nets.len(), 1, "one net (GND)");
        assert_eq!(board.nets[0].name, "GND");
    }

    #[test]
    fn parse_minimal_pcb_pad_count() {
        let board = parse_kicad_pcb(MINIMAL_PCB).expect("minimal PCB must parse");
        assert_eq!(board.pads.len(), 2, "two pads on the resistor");
        // The fixture declares one net, GND, and wires both pads to it. A bare
        // `is_some` would hold for any net the parser happened to attach.
        let gnd = board.nets[0].id;
        for pad in &board.pads {
            assert_eq!(pad.net, Some(gnd), "pad must be assigned to GND");
        }
    }

    #[test]
    fn parse_minimal_pcb_track_count() {
        let board = parse_kicad_pcb(MINIMAL_PCB).expect("minimal PCB must parse");
        assert_eq!(board.tracks.len(), 1, "one track segment");
        let t = &board.tracks[0];
        assert_eq!(t.width, nm(0.25), "track width 0.25 mm");
        assert_eq!(t.layer, LayerId(0), "track on F.Cu");
    }

    #[test]
    fn parse_minimal_pcb_board_dimensions() {
        let board = parse_kicad_pcb(MINIMAL_PCB).expect("minimal PCB must parse");
        // Edge.Cuts spans (0,0)→(20,20) mm → 20_000_000 nm in each axis.
        let width = board.spec.nx as i64 * board.spec.pitch.0;
        let height = board.spec.ny as i64 * board.spec.pitch.0;
        assert!(
            width >= 20_000_000,
            "board width must cover 20 mm; got {} nm",
            width
        );
        assert!(
            height >= 20_000_000,
            "board height must cover 20 mm; got {} nm",
            height
        );
    }

    #[test]
    fn parse_minimal_pcb_layer_count() {
        let board = parse_kicad_pcb(MINIMAL_PCB).expect("minimal PCB must parse");
        assert_eq!(board.spec.nlayers, 2, "2-layer board");
    }

    #[test]
    fn parse_pcb_with_thru_hole_via() {
        let src = r#"(kicad_pcb
  (version 20241229)
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
  )
  (net 1 "VCC")
  (via (at 5 5) (size 0.8) (drill 0.4) (layers "F.Cu" "B.Cu") (net 1))
)"#;
        let board = parse_kicad_pcb(src).expect("via PCB must parse");
        assert_eq!(board.vias.len(), 1, "one via");
        let v = &board.vias[0];
        assert_eq!(v.kind, ViaKind::Through, "F.Cu → B.Cu is Through");
        assert_eq!(v.diameter, nm(0.8));
        assert_eq!(v.drill, nm(0.4));
    }

    #[test]
    fn parse_pcb_np_thru_hole_not_included() {
        let src = r#"(kicad_pcb
  (version 20241229)
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))
  (footprint "Test:MH"
    (layer "F.Cu")
    (at 5 5 0)
    (pad "1" np_thru_hole circle (at 0 0) (size 3 3) (drill 3) (layers "*.Cu"))
  )
)"#;
        let board = parse_kicad_pcb(src).expect("must parse");
        assert_eq!(board.pads.len(), 0, "np_thru_hole pads must be excluded");
    }

    #[test]
    fn parse_pcb_wildcard_layers_assigns_all_copper() {
        let src = r#"(kicad_pcb
  (version 20241229)
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))
  (net 1 "GND")
  (footprint "Test:CONN"
    (layer "F.Cu")
    (at 0 0 0)
    (pad "1" thru_hole circle (at 0 0) (size 1.6 1.6) (drill 0.8) (layers "*.Cu") (net 1 "GND"))
  )
)"#;
        let board = parse_kicad_pcb(src).expect("must parse");
        assert_eq!(board.pads.len(), 1);
        // A wildcard "*.Cu" pad on a 2-layer board must have 2 layer entries.
        assert_eq!(
            board.pads[0].layers.len(),
            2,
            "*.Cu wildcard must expand to all copper layers"
        );
    }

    #[test]
    fn parse_pcb_footprint_rotation_applied() {
        // Footprint at (10, 10) rotated 90°; pad at relative (2, 0).
        // After 90° KiCad-CW rotation: (dx, dy) → (dy, -dx) for CW convention.
        // Using the KiCad convention: CW positive → we negate theta in rotate_pad,
        // so theta = -90° → cos(-90°) = 0, sin(-90°) = -1.
        // abs_x = 10 + 2 * 0   - 0 * (-1) = 10
        // abs_y = 10 + 2 * (-1) + 0 * 0   =  8
        let src = r#"(kicad_pcb
  (version 20241229)
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))
  (net 1 "SIG")
  (footprint "Test:R"
    (layer "F.Cu")
    (at 10 10 90)
    (pad "1" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net 1 "SIG"))
  )
)"#;
        let board = parse_kicad_pcb(src).expect("must parse");
        assert_eq!(board.pads.len(), 1);
        let p = &board.pads[0];
        // Allow ±1 nm rounding tolerance.
        let expected_x = nm(10.0);
        let expected_y = nm(8.0);
        let dx = (p.pos.x.0 - expected_x.0).abs();
        let dy = (p.pos.y.0 - expected_y.0).abs();
        assert!(
            dx <= 1,
            "pad X after 90° rotation: expected {}, got {}",
            expected_x.0,
            p.pos.x.0
        );
        assert!(
            dy <= 1,
            "pad Y after 90° rotation: expected {}, got {}",
            expected_y.0,
            p.pos.y.0
        );
    }

    #[test]
    fn parse_pcb_malformed_input_returns_error() {
        let err = parse_kicad_pcb("(kicad_pcb (broken").expect_err("unclosed must fail");
        let msg = format!("{err}");
        assert!(
            msg.contains("manifest"),
            "error must be a Manifest parse error: {msg}"
        );
    }
}
