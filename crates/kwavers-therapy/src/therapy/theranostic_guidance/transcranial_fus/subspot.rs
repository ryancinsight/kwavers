use leto::{Array2, Array3};

use kwavers_core::error::{KwaversError, KwaversResult};

/// Generate GBM subspot raster positions within a tumour mask.
///
/// Iterates the tumour bounding box at a stride derived from `pitch_m` /
/// `spacing_m` and keeps only active mask voxels. The rounded centroid is
/// appended only if active. If neither sampling nor the centroid selects a
/// voxel, the lexicographically first active voxel is used.
///
/// # Returns
/// `(M, 3)` array of voxel indices `[ix, iy, iz]`.
///
/// # Errors
///
/// Returns an error when spacing, pitch, or tumor support is invalid.
pub fn gbm_subspot_raster(
    tumor_mask: &Array3<bool>,
    spacing_m: [f64; 3],
    pitch_m: f64,
) -> KwaversResult<Array2<usize>> {
    if !pitch_m.is_finite()
        || pitch_m <= 0.0
        || spacing_m.iter().any(|h| !h.is_finite() || *h <= 0.0)
    {
        return Err(KwaversError::InvalidInput(
            "Subspot pitch and spacing must be finite and positive".to_owned(),
        ));
    }
    let [nx, ny, nz] = tumor_mask.shape();
    let mut first_active: Option<[usize; 3]> = None;

    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    let mut count = 0_usize;
    let mut lo = [nx, ny, nz];
    let mut hi = [0_usize; 3];
    for ([ix, iy, iz], &active) in tumor_mask.indexed_iter() {
        if active {
            let index = [ix, iy, iz];
            first_active = Some(first_active.map_or(index, |first| first.min(index)));
            cx += ix as f64;
            cy += iy as f64;
            cz += iz as f64;
            count += 1;
            lo[0] = lo[0].min(ix);
            lo[1] = lo[1].min(iy);
            lo[2] = lo[2].min(iz);
            hi[0] = hi[0].max(ix);
            hi[1] = hi[1].max(iy);
            hi[2] = hi[2].max(iz);
        }
    }
    if count == 0 {
        return Err(KwaversError::InvalidInput(
            "tumor mask contains no active voxels".to_owned(),
        ));
    }
    let centroid = [
        (cx / count as f64).round() as usize,
        (cy / count as f64).round() as usize,
        (cz / count as f64).round() as usize,
    ];

    let stride = [
        (pitch_m / spacing_m[0]).round() as usize,
        (pitch_m / spacing_m[1]).round() as usize,
        (pitch_m / spacing_m[2]).round() as usize,
    ];
    let stride = [stride[0].max(1), stride[1].max(1), stride[2].max(1)];

    let mut candidates: Vec<[usize; 3]> = Vec::new();
    // Clamp strides to the bounding-box extent. Huge finite pitch-to-spacing
    // ratios cannot overflow an index increment.
    let stride =
        std::array::from_fn::<_, 3, _>(|axis| stride[axis].min(hi[axis] - lo[axis] + 1));
    for ix in (lo[0]..=hi[0]).step_by(stride[0]) {
        for iy in (lo[1]..=hi[1]).step_by(stride[1]) {
            for iz in (lo[2]..=hi[2]).step_by(stride[2]) {
                if tumor_mask[[ix, iy, iz]] {
                    candidates.push([ix, iy, iz]);
                }
            }
        }
    }

    if tumor_mask[centroid] && !candidates.contains(&centroid) {
        candidates.push(centroid);
    }
    if candidates.is_empty() {
        candidates.push(first_active.expect("nonempty mask validated"));
    }

    candidates.sort_unstable();
    candidates.dedup();

    let m = candidates.len();
    let arr = Array2::from_shape_fn((m, 3), |[row, col]| candidates[row][col]);
    Ok(arr)
}

/// Fraction of tumour voxels covered by spherical subspot support.
///
/// Uses radius `0.5 * pitch_m`, matching the book Chapter 25 planning
/// convention for visual GBM subspot coverage.
///
/// # Panics
///
/// Panics if a subspot coordinate is outside the validated tumor-mask shape.
#[must_use]
pub fn gbm_subspot_covered_fraction(
    tumor_mask: &Array3<bool>,
    subspot_indices: &Array2<usize>,
    spacing_m: [f64; 3],
    pitch_m: f64,
) -> f64 {
    let tumor_count = tumor_mask.iter().filter(|&&active| active).count();
    if tumor_count == 0 {
        return 0.0;
    }
    let radius2 = 0.25 * pitch_m * pitch_m;
    let covered_count = tumor_mask
        .indexed_iter()
        .filter(|&([ix, iy, iz], &active)| {
            active
                && subspot_indices
                    .rows()
                    .expect("invariant: subspot_indices is rank-2")
                    .any(|spot| {
                        let dx = (ix as f64 - spot[0] as f64) * spacing_m[0];
                        let dy = (iy as f64 - spot[1] as f64) * spacing_m[1];
                        let dz = (iz as f64 - spot[2] as f64) * spacing_m[2];
                        dx * dx + dy * dy + dz * dz <= radius2
                    })
        })
        .count();
    covered_count as f64 / tumor_count as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hollow_mask_never_adds_inactive_centroid() {
        let mut mask = Array3::from_elem([5, 5, 3], false);
        let mut expected = Vec::new();
        for x in 1..=3 {
            for y in 1..=3 {
                if [x, y] != [2, 2] {
                    mask[[x, y, 1]] = true;
                    expected.extend([x, y, 1]);
                }
            }
        }
        let spots = gbm_subspot_raster(&mask, [1e-3; 3], 1e-3).unwrap();
        assert_eq!(spots.shape(), [8, 3]);
        assert_eq!(spots.as_slice().unwrap(), expected.as_slice());
        assert_eq!(
            gbm_subspot_covered_fraction(&mask, &spots, [1e-3; 3], 1e-3),
            1.0
        );
    }

    #[test]
    fn sparse_mask_uses_deterministic_active_fallback() {
        let mut mask = Array3::from_elem([5, 5, 3], false);
        mask[[1, 2, 1]] = true;
        mask[[2, 1, 1]] = true;
        for pitch in [4e-3, f64::MAX] {
            let spots = gbm_subspot_raster(&mask, [1e-3; 3], pitch).unwrap();
            assert_eq!(spots.shape(), [1, 3]);
            assert_eq!(spots.as_slice().unwrap(), &[1, 2, 1]);
        }
    }

    #[test]
    fn filled_support_preserves_active_centroid_and_lattice() {
        let mut mask = Array3::from_elem([5, 5, 3], false);
        for x in 1..=3 {
            for y in 1..=3 {
                mask[[x, y, 1]] = true;
            }
        }
        let spots = gbm_subspot_raster(&mask, [1e-3; 3], 4e-3).unwrap();
        assert_eq!(spots.shape(), [2, 3]);
        assert_eq!(spots.as_slice().unwrap(), &[1, 1, 1, 2, 2, 1]);
    }

    #[test]
    fn invalid_pitch_or_spacing_is_rejected() {
        let mask = Array3::from_elem([3, 3, 3], true);
        for (spacing, pitch) in [([0.0, 1e-3, 1e-3], 1e-3), ([1e-3; 3], f64::NAN)] {
            assert!(matches!(
                gbm_subspot_raster(&mask, spacing, pitch),
                Err(KwaversError::InvalidInput(message))
                    if message == "Subspot pitch and spacing must be finite and positive"
            ));
        }
    }
}
