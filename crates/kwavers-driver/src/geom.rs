//! Board geometry primitives, grid mapping, and mechanical keepout features.

use aequitas_014::systems::si::units::{Millimeter, Nanometer};
pub use electra_board::geom::{
    convex_hull, segments_cross, GridError, GridSpec, MechKind, Nm, Point,
};

/// Minimum Euclidean distance from point `p` to closed segment `[a, b]` in nm.
#[must_use]
pub fn dist_point_seg(p: Point, a: Point, b: Point) -> f64 {
    electra_board::geom::dist_point_seg(p, a, b).in_unit::<Nanometer>()
}

/// Minimum Euclidean distance between closed segments `[a, b]` and `[c, d]` in nm.
#[must_use]
pub fn dist_seg_seg(a: Point, b: Point, c: Point, d: Point) -> f64 {
    electra_board::geom::dist_seg_seg(a, b, c, d).in_unit::<Nanometer>()
}

/// A fixed mechanical feature on the board in millimetres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MechFeature {
    /// Feature X coordinate from board origin (mm).
    pub x: f64,
    /// Feature Y coordinate from board origin (mm).
    pub y: f64,
    /// Feature kind.
    pub kind: MechKind,
}

impl MechFeature {
    /// Keepout radius around the mechanical feature (mm).
    #[must_use]
    pub fn keepout_mm(&self) -> f64 {
        let inner = electra_board::geom::MechFeature {
            pos: Point::new(Nm::from_mm(self.x), Nm::from_mm(self.y)),
            kind: self.kind,
        };
        inner.keepout().in_unit::<Millimeter>()
    }
}

/// Generate the complete mounting and fiducial layout. An empty result
/// means the automatic template does not fit at KiCad output precision.
/// Confirm the required mounting features separately before fabrication.
#[must_use]
pub fn mechanical_features(w_mm: f64, h_mm: f64) -> Vec<MechFeature> {
    electra_board::geom::mechanical_features(Nm::from_mm(w_mm), Nm::from_mm(h_mm))
        .into_iter()
        .map(|f| MechFeature {
            x: f.pos.x.to_mm(),
            y: f.pos.y.to_mm(),
            kind: f.kind,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nm_mm_roundtrip_is_exact_at_micron() {
        assert_eq!(Nm::from_mm(1.27), Nm(1_270_000));
        assert_eq!(Nm(1_270_000).to_mm(), 1.27);
    }

    #[test]
    fn cell_index_roundtrip() {
        let g = GridSpec::cover(Nm::from_mm(10.0), Nm::from_mm(5.0), Nm::from_mm(0.5), 4).unwrap();
        for layer in 0..g.nlayers {
            for iy in 0..g.ny {
                for ix in 0..g.nx {
                    let n = g.node_index(ix, iy, layer);
                    assert_eq!(g.node_coords(n), (ix, iy, layer));
                    assert_eq!(g.cell_of(g.point_of(ix, iy)), (ix, iy));
                }
            }
        }
        assert_eq!(g.len(), g.nx * g.ny * g.nlayers);
    }

    #[test]
    fn cell_of_clamps_out_of_bounds() {
        let g = GridSpec::cover(Nm::from_mm(2.0), Nm::from_mm(2.0), Nm::from_mm(1.0), 1).unwrap();
        let far = Point::new(Nm::from_mm(99.0), Nm::from_mm(-99.0));
        let (ix, iy) = g.cell_of(far);
        assert!(ix < g.nx && iy < g.ny);
        assert_eq!((ix, iy), (g.nx - 1, 0));
    }
}
