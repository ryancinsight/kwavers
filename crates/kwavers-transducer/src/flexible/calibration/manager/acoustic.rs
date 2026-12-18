//! Acoustic peak detection and quality metric helpers for [`CalibrationManager`].

use super::CalibrationManager;
use aequitas::systems::si::quantities::{Angle, Dimensionless, Length};
use aequitas::systems::si::units::{Meter, Radian};
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use leto::{Array2, Array3};

impl CalibrationManager {
    /// Echo peaks of `pressure_field` (sampled on `grid`) at physical
    /// coordinates \[m\], in raster order.
    ///
    /// A peak is an interior voxel whose `|p|` exceeds 3 × RMS, with
    /// `RMS = √(Σp²/N)`, and is not below any of its 26 neighbours. Peaks are
    /// accepted strongest first, and a weaker one is dropped when it lies
    /// closer than `⌈λ/(2 d_a)⌉ ≥ 1` cells to an accepted peak along every axis
    /// `a`, so accepted peaks are at least half a wavelength apart on some
    /// axis (#1357). Face voxels have no full neighbourhood and are never
    /// peaks; the scan never indexes outside the field.
    pub(super) fn extract_peaks(
        pressure_field: &Array3<f64>,
        grid: &Grid,
        wavelength: f64,
    ) -> Vec<[f64; 3]> {
        let [nx, ny, nz] = pressure_field.shape();
        let count = nx * ny * nz;
        if count == 0 {
            return Vec::new();
        }
        let rms = (pressure_field.iter().map(|&x| x * x).sum::<f64>() / count as f64).sqrt();
        let threshold = 3.0 * rms;
        let separation = [grid.dx, grid.dy, grid.dz]
            .map(|spacing| ((wavelength / (2.0 * spacing)).ceil() as usize).max(1));

        let mut candidates = Vec::new();
        for i in 1..nx.saturating_sub(1) {
            for j in 1..ny.saturating_sub(1) {
                for k in 1..nz.saturating_sub(1) {
                    let value = pressure_field[[i, j, k]].abs();
                    if value > threshold && Self::is_local_maximum(pressure_field, [i, j, k], value)
                    {
                        candidates.push((value, [i, j, k]));
                    }
                }
            }
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut accepted: Vec<[usize; 3]> = Vec::new();
        for (_, index) in candidates {
            let separated = accepted.iter().all(|peak| {
                (0..3).any(|axis| peak[axis].abs_diff(index[axis]) >= separation[axis])
            });
            if separated {
                accepted.push(index);
            }
        }
        accepted.sort_unstable();
        accepted
            .into_iter()
            .map(|[i, j, k]| {
                let (x, y, z) = grid.indices_to_coordinates(i, j, k);
                [x, y, z]
            })
            .collect()
    }

    /// Whether no 26-neighbour of the interior voxel `centre` exceeds `value`.
    fn is_local_maximum(field: &Array3<f64>, centre: [usize; 3], value: f64) -> bool {
        let [i, j, k] = centre;
        (i - 1..=i + 1).all(|ni| {
            (j - 1..=j + 1).all(|nj| (k - 1..=k + 1).all(|nk| field[[ni, nj, nk]].abs() <= value))
        })
    }

    /// Match detected peaks to known reflectors by nearest-neighbour Euclidean distance.
    pub(super) fn match_reflectors(
        peaks: &[[f64; 3]],
        reflectors: &[[f64; 3]],
    ) -> KwaversResult<Vec<(usize, usize)>> {
        let mut correspondences = Vec::new();

        for (i, peak) in peaks.iter().enumerate() {
            let mut min_dist = f64::INFINITY;
            let mut best_match = 0;

            for (j, reflector) in reflectors.iter().enumerate() {
                let dist = (peak[2] - reflector[2])
                    .mul_add(
                        peak[2] - reflector[2],
                        (peak[1] - reflector[1])
                            .mul_add(peak[1] - reflector[1], (peak[0] - reflector[0]).powi(2)),
                    )
                    .sqrt();

                if dist < min_dist {
                    min_dist = dist;
                    best_match = j;
                }
            }

            correspondences.push((i, best_match));
        }

        Ok(correspondences)
    }

    /// Construct element position array from peak–reflector correspondences.
    pub(super) fn estimate_positions(
        correspondences: &[(usize, usize)],
        reflectors: &[[f64; 3]],
    ) -> KwaversResult<Array2<f64>> {
        let num_elements = correspondences.len();
        let mut positions = Array2::zeros([num_elements, 3]);

        for (i, &(_, reflector_idx)) in correspondences.iter().enumerate() {
            if reflector_idx < reflectors.len() {
                positions[[i, 0]] = reflectors[reflector_idx][0];
                positions[[i, 1]] = reflectors[reflector_idx][1];
                positions[[i, 2]] = reflectors[reflector_idx][2];
            }
        }

        Ok(positions)
    }

    /// Update `quality_metrics` from correspondence ratio.
    pub(super) fn update_quality_metrics(
        &mut self,
        positions: &Array2<f64>,
        correspondences: &[(usize, usize)],
    ) {
        let num_correspondences = correspondences.len();
        let num_elements = positions.shape()[0];
        let correspondence_ratio = num_correspondences as f64 / num_elements.max(1) as f64;

        self.data.quality_metrics.position_uncertainty =
            Length::from_unit::<Meter>(1e-3 / correspondence_ratio);
        self.data.quality_metrics.orientation_uncertainty =
            Angle::from_unit::<Radian>(1e-2 / correspondence_ratio);
        self.data.quality_metrics.confidence =
            Dimensionless::from_base(correspondence_ratio.min(1.0));
    }
}
