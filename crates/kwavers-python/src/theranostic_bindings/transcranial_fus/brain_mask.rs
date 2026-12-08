//! Integer voxel geometry of the brain mask.

/// Compute the centroid of the brain mask as integer voxel indices.
/// Falls back to the array centre if the mask is empty.
pub(super) fn brain_centroid(brain_mask: &leto::Array3<bool>) -> [usize; 3] {
    let [nx, ny, nz] = brain_mask.shape();
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut sz = 0.0_f64;
    let mut n = 0_usize;
    for ([ix, iy, iz], &active) in brain_mask.indexed_iter() {
        if active {
            sx += ix as f64;
            sy += iy as f64;
            sz += iz as f64;
            n += 1;
        }
    }
    if n == 0 {
        return [nx / 2, ny / 2, nz / 2];
    }
    [
        (sx / n as f64).round() as usize,
        (sy / n as f64).round() as usize,
        (sz / n as f64).round() as usize,
    ]
}
