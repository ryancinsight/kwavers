//! Scan conversion: polar beam space → Cartesian display.
//!
//! Sector (phased) and convex-array probes acquire data along beams that fan out
//! at different angles. Each beam is a column of samples in `(range, angle)`
//! space; the display, however, is a rectangular Cartesian image. Scan
//! conversion resamples the polar beam grid onto Cartesian pixels by bilinear
//! interpolation.
//!
//! # Geometry
//!
//! Beams emanate from an apex. A beam at angle `θ` (measured from the axial `z`
//! axis) samples range `r = r₀ + i·Δr`, where `r₀` is the apex-to-aperture
//! radius (`0` for a sector phased array, `> 0` for a convex array). A Cartesian
//! pixel at `(x, z)` maps back to `r = √(x²+z²)`, `θ = atan(x/z)`; if `(r, θ)`
//! falls inside the acquired fan it is bilinearly interpolated from the four
//! surrounding beam samples, otherwise it is background (`0`). Pixels at or
//! behind the apex plane (`z ≤ 0`) have no beam and are always background.
//!
//! # Geometry ownership
//!
//! The polar map itself is **not** implemented here. `ritk_spatial::CurvilinearArray`
//! is the stack's single source of truth for curvilinear acquisition geometry
//! (atlas ADR 0042); this module converts the Aequitas-typed [`ScanGeometry`]
//! into it once at construction and then asks it for the beam index of each
//! Cartesian pixel. Storage stays Leto and the public surface stays typed.
//!
//! # Reference
//! - Szabo, T. L. (2014). *Diagnostic Ultrasound Imaging: Inside Out* (2nd ed.),
//!   §10.4 (scan conversion). Academic Press.

use aequitas::systems::si::quantities::{Angle, Length};
use aequitas::systems::si::units::{Meter, Millimeter, Radian};
use gaia_cartesian::{uniform_interval_spacing, uniform_position, AxisSpacing, WorldPosition};
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::{Array2, ArrayView2};
use ritk_spatial::CurvilinearArray;

/// Polar acquisition geometry: uniformly-spaced beams, uniform range sampling.
#[derive(Debug, Clone, Copy)]
pub struct ScanGeometry {
    /// First beam angle (from the axial axis; negative = left of center).
    pub angle_min: Angle<f64>,
    /// Angular spacing between beams.
    pub angle_step: Angle<f64>,
    /// Apex-to-first-sample radius (zero for a sector phased array).
    pub radius_offset: Length<f64>,
    /// Range sampling step.
    pub range_step: Length<f64>,
}

/// Output Cartesian raster specification with each axis sampled across its endpoints.
#[derive(Debug, Clone, Copy)]
pub struct CartesianGrid {
    /// Image width `pixels` (lateral, `x`).
    pub width: usize,
    /// Image height `pixels` (axial, `z`).
    pub height: usize,
    /// Lateral extent `[x_min, x_max]`.
    pub x_range: (Length<f64>, Length<f64>),
    /// Axial extent `[z_min, z_max]`.
    pub z_range: (Length<f64>, Length<f64>),
}

/// Sector/convex scan converter.
#[derive(Debug, Clone, Copy)]
pub struct ScanConverter {
    /// Geometry SSOT, built from `ScanGeometry` at construction.
    fan: CurvilinearArray,
    shape: [usize; 2],
    origin: [Length<f64>; 2],
    spacing: [Length<f64>; 2],
}

impl ScanConverter {
    /// Create a scan converter.
    ///
    /// # Errors
    /// Returns `KwaversError::InvalidInput` for a non-positive range/angle
    /// step or a degenerate output grid.
    pub fn new(geometry: ScanGeometry, grid: CartesianGrid) -> KwaversResult<Self> {
        let angle_min = geometry.angle_min.in_unit::<Radian>();
        let angle_step = geometry.angle_step.in_unit::<Radian>();
        let radius_offset = geometry.radius_offset.in_unit::<Meter>();
        let range_step = geometry.range_step.in_unit::<Meter>();
        let [x_origin, z_origin] = [grid.x_range.0, grid.z_range.0];
        let x_span = grid.x_range.1 - x_origin;
        let z_span = grid.z_range.1 - z_origin;
        if !angle_min.is_finite()
            || !angle_step.is_finite()
            || !radius_offset.is_finite()
            || !range_step.is_finite()
            || !x_span.as_base().is_finite()
            || !z_span.as_base().is_finite()
            || angle_step <= 0.0
            || radius_offset < 0.0
            || range_step <= 0.0
            || *x_span.as_base() <= 0.0
            || *z_span.as_base() <= 0.0
        {
            return Err(KwaversError::InvalidInput(
                "scan geometry and Cartesian extents must be finite and ordered; range and angle steps must be positive".to_owned(),
            ));
        }
        if grid.width < 2 || grid.height < 2 {
            return Err(KwaversError::InvalidInput(
                "Cartesian grid must be at least 2×2".to_owned(),
            ));
        }
        let spacing = [
            uniform_interval_spacing(x_span, (grid.width - 1) as f64),
            uniform_interval_spacing(z_span, (grid.height - 1) as f64),
        ];
        if spacing.iter().any(|step| *step.as_base() <= 0.0) {
            return Err(KwaversError::InvalidInput(
                "Cartesian pixel spacing must be positive".to_owned(),
            ));
        }
        // `angle_min` is the fan's angular origin, which the geometry carries
        // explicitly — a centred fan is not assumed.
        // ritk-spatial reads the fan's lengths in millimetres (its ADR 0074
        // image-length convention) — the same interpretation the previous
        // f64 signature applied to these values.
        let fan = CurvilinearArray::try_new(
            Length::from_unit::<Millimeter>(range_step),
            Length::from_unit::<Millimeter>(radius_offset),
            Angle::from_base(angle_step),
            Angle::from_base(angle_min),
        )
        .map_err(|error| KwaversError::InvalidInput(error.to_string()))?;
        Ok(Self {
            fan,
            shape: [grid.height, grid.width],
            origin: [x_origin, z_origin],
            spacing,
        })
    }

    /// Bilinear sample of the beam grid at fractional `(line, sample)`; returns
    /// `None` when outside the acquired fan.
    fn sample(beam: ArrayView2<f64>, line: f64, sample: f64) -> Option<f64> {
        let [n_lines, n_samples] = beam.shape();
        if line < 0.0 || sample < 0.0 {
            return None;
        }
        let l0 = line.floor() as usize;
        let s0 = sample.floor() as usize;
        if l0 + 1 >= n_lines || s0 + 1 >= n_samples {
            return None;
        }
        let fl = line - l0 as f64;
        let fs = sample - s0 as f64;
        let v = beam[[l0, s0]] * (1.0 - fl) * (1.0 - fs)
            + beam[[l0 + 1, s0]] * fl * (1.0 - fs)
            + beam[[l0, s0 + 1]] * (1.0 - fl) * fs
            + beam[[l0 + 1, s0 + 1]] * fl * fs;
        Some(v)
    }

    /// Convert polar `beam_data` `[n_lines, n_samples]` to a Cartesian image
    /// `[height, width]` (row-major, row = axial `z`, column = lateral `x`).
    ///
    /// # Errors
    /// Returns `KwaversError::InvalidInput` when `beam_data` has fewer than two
    /// beams or two samples (interpolation needs a 2×2 neighbourhood).
    pub fn convert(&self, beam_data: ArrayView2<f64>) -> KwaversResult<Array2<f64>> {
        let [n_lines, n_samples] = beam_data.shape();
        if n_lines < 2 || n_samples < 2 {
            return Err(KwaversError::InvalidInput(
                "scan conversion needs at least 2 beams and 2 samples".to_owned(),
            ));
        }
        let [height, width] = self.shape;
        let [x_origin, z_origin] = self.origin;
        let [dx, dz] = self.spacing;
        let mut image = Array2::zeros((height, width));
        for row in 0..height {
            let z = uniform_position(
                WorldPosition::from_length(z_origin),
                AxisSpacing::from_length(dz),
                row as f64,
            )
            .length();
            for col in 0..width {
                let x = uniform_position(
                    WorldPosition::from_length(x_origin),
                    AxisSpacing::from_length(dx),
                    col as f64,
                )
                .length();
                // Lateral = x, axial = z. Points behind the apex plane have no
                // beam and stay background.
                let Some((sample, line)) = self
                    .fan
                    .index_from_cartesian(x.in_unit::<Meter>(), z.in_unit::<Meter>())
                else {
                    continue;
                };
                if let Some(v) = Self::sample(beam_data, line, sample) {
                    image[[row, col]] = v;
                }
            }
        }
        Ok(image)
    }
}
