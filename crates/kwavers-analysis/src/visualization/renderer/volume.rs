//! Volume rendering implementation

use crate::visualization::{ColorScheme, VisualizationConfig};
use iris::color::{ColorMap, NamedColorMap, Normalized, Rgba};
use kwavers_core::error::KwaversResult;
use kwavers_field::UnifiedFieldType;
use kwavers_grid::Grid;
use leto::Array3;

/// Volume renderer for 3D fields
#[derive(Debug)]
pub struct VolumeRenderer {
    config: VisualizationConfig,
    transfer_function: TransferFunction,
}

impl VolumeRenderer {
    /// Create a new volume renderer
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn new(config: &VisualizationConfig) -> KwaversResult<Self> {
        Ok(Self {
            config: config.clone(),
            transfer_function: TransferFunction::new(config.color_scheme),
        })
    }

    /// Render with draft quality
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn render_draft(
        &self,
        field: &Array3<f64>,
        field_type: UnifiedFieldType,
        grid: &Grid,
    ) -> KwaversResult<Vec<u8>> {
        self.render_internal(field, field_type, grid, 32)
    }

    /// Render with production quality
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn render_production(
        &self,
        field: &Array3<f64>,
        field_type: UnifiedFieldType,
        grid: &Grid,
    ) -> KwaversResult<Vec<u8>> {
        self.render_internal(field, field_type, grid, 128)
    }

    /// Render with publication quality
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub fn render_publication(
        &self,
        field: &Array3<f64>,
        field_type: UnifiedFieldType,
        grid: &Grid,
    ) -> KwaversResult<Vec<u8>> {
        self.render_internal(field, field_type, grid, 256)
    }

    /// Internal rendering implementation
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    fn render_internal(
        &self,
        field: &Array3<f64>,
        _field_type: UnifiedFieldType,
        _grid: &Grid,
        samples: usize,
    ) -> KwaversResult<Vec<u8>> {
        let [nx, ny, nz] = field.shape();
        let mut image = vec![0u8; nx * ny * 4]; // RGBA

        let global_max = field
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs() as f32));

        let step = nz.checked_div(samples).map_or(1, |q| q.max(1));

        for i in 0..nx {
            for j in 0..ny {
                let mut max_val = 0.0_f32;
                for k in (0..nz).step_by(step) {
                    max_val = max_val.max(field[[i, j, k]].abs() as f32);
                }

                let normalized = if global_max > 0.0 {
                    max_val / global_max
                } else {
                    0.0
                };
                let [red, green, blue, _] = self.transfer_function.map_value(normalized).to_rgba8();
                let idx = (j * nx + i) * 4;
                image[idx] = red;
                image[idx + 1] = green;
                image[idx + 2] = blue;
                image[idx + 3] = if self.config.enable_transparency {
                    (normalized.clamp(0.0, 1.0) * 255.0) as u8
                } else {
                    255
                };
            }
        }

        Ok(image)
    }

    /// Get memory usage
    pub fn memory_usage(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}

/// Transfer function for mapping values to colors.
#[derive(Debug)]
struct TransferFunction {
    color_map: NamedColorMap,
}

impl TransferFunction {
    fn new(scheme: ColorScheme) -> Self {
        let color_map = match scheme {
            ColorScheme::Viridis | ColorScheme::Custom => NamedColorMap::Viridis,
            ColorScheme::Plasma => NamedColorMap::Plasma,
            ColorScheme::Inferno => NamedColorMap::Inferno,
            ColorScheme::Magma => NamedColorMap::Magma,
            ColorScheme::Turbo => NamedColorMap::Turbo,
            ColorScheme::Grayscale => NamedColorMap::Grayscale,
        };
        Self { color_map }
    }

    fn map_value(&self, value: f32) -> Rgba {
        let normalized = Normalized::new(value.clamp(0.0, 1.0))
            .unwrap_or(Normalized::from_u8(0));
        self.color_map.sample(normalized)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent Matplotlib 3.11.2 fixture colors at j/32, quantized to RGB8.
    #[test]
    fn scientific_palette_transfer_matches_reference() {
        let cases = [
            (
                ColorScheme::Plasma,
                [
                    [13, 8, 135],
                    [126, 3, 168],
                    [204, 71, 120],
                    [248, 149, 64],
                    [240, 249, 33],
                ],
            ),
            (
                ColorScheme::Viridis,
                [
                    [68, 1, 84],
                    [59, 82, 139],
                    [33, 145, 140],
                    [94, 201, 98],
                    [253, 231, 37],
                ],
            ),
            (
                ColorScheme::Inferno,
                [
                    [0, 0, 4],
                    [87, 16, 110],
                    [188, 55, 84],
                    [249, 142, 9],
                    [252, 255, 164],
                ],
            ),
            (
                ColorScheme::Magma,
                [
                    [0, 0, 4],
                    [81, 18, 124],
                    [183, 55, 121],
                    [252, 137, 97],
                    [252, 253, 191],
                ],
            ),
            (
                ColorScheme::Turbo,
                [
                    [48, 18, 59],
                    [40, 188, 235],
                    [164, 252, 60],
                    [251, 126, 33],
                    [122, 4, 3],
                ],
            ),
        ];
        for (scheme, colors) in cases {
            let transfer = TransferFunction::new(scheme);
            for (value, [red, green, blue]) in [0.0, 0.25, 0.5, 0.75, 1.0]
                .into_iter()
                .zip(colors)
            {
                assert_eq!(transfer.map_value(value).to_rgba8(), [red, green, blue, 255]);
            }
        }
    }

    #[test]
    fn transfer_retains_custom_fallback_and_clamping() {
        let transfer = TransferFunction::new(ColorScheme::Custom);
        for value in [f32::NAN, f32::NEG_INFINITY, -1.0, 0.0] {
            assert_eq!(transfer.map_value(value).to_rgba8(), [68, 1, 84, 255]);
        }
        for value in [1.0, 2.0, f32::INFINITY] {
            assert_eq!(transfer.map_value(value).to_rgba8(), [253, 231, 37, 255]);
        }
    }

    #[test]
    fn volume_projection_preserves_xy_order_and_opacity() {
        let mut field = Array3::zeros((3, 2, 2));
        field[[1, 0, 1]] = -0.25;
        field[[2, 0, 0]] = 0.5;
        field[[0, 1, 1]] = -0.75;
        field[[1, 1, 0]] = 1.0;
        field[[2, 1, 1]] = -0.5;
        let grid = Grid::new(3, 2, 2, 1e-3, 1e-3, 1e-3).expect("grid");
        let config = VisualizationConfig {
            color_scheme: ColorScheme::Viridis,
            enable_transparency: true,
            ..VisualizationConfig::default()
        };
        let renderer = VolumeRenderer::new(&config).expect("renderer");
        let rgba = renderer
            .render_draft(&field, UnifiedFieldType::Pressure, &grid)
            .expect("projection");
        assert_eq!(
            rgba,
            [
                68, 1, 84, 0, 59, 82, 139, 63, 33, 145, 140, 127,
                94, 201, 98, 191, 253, 231, 37, 255, 33, 145, 140, 127,
            ]
        );
    }
}
