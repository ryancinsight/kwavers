use aequitas_014::systems::si::quantities::Length;

/// Radial annular ring width (mm) of a via or through-hole pad: `(diameter - drill) / 2`.
#[inline]
#[must_use]
pub fn annular_ring_mm(diameter_mm: f64, drill_mm: f64) -> f64 {
    electra_board_field::ampacity::annular_ring(
        Length::from_base(diameter_mm * 1.0e-3),
        Length::from_base(drill_mm * 1.0e-3),
    )
    .into_base()
        * 1.0e3
}

/// Plated-through-hole aspect ratio `board_thickness / drill`.
#[inline]
#[must_use]
pub fn pth_aspect_ratio(board_thickness_m: f64, drill_m: f64) -> f64 {
    electra_board_field::ampacity::pth_aspect_ratio(
        Length::from_base(board_thickness_m),
        Length::from_base(drill_m),
    )
    .into_base()
}
