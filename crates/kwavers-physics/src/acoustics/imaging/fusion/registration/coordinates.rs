/// Generate coordinate arrays for a given grid dimension, spacing, and origin.
///
/// Creates uniformly spaced coordinate arrays for each spatial dimension.
///
/// # Arguments
///
/// * `dims` - Grid dimensions (nx, ny, nz)
/// * `resolution` - Spatial resolution in each dimension [dx, dy, dz] (metres)
/// * `origin` - Grid origin in each dimension [x0, y0, z0] (metres)
///
/// # Returns
///
/// Array of coordinate vectors [x_coords, y_coords, z_coords]
#[must_use]
pub fn generate_coordinate_arrays_with_origin(
    dims: [usize; 3],
    resolution: [f64; 3],
    origin: [f64; 3],
) -> [Vec<f64>; 3] {
    let x_coords: Vec<f64> = (0..dims[0])
        .map(|i| origin[0] + i as f64 * resolution[0])
        .collect();
    let y_coords: Vec<f64> = (0..dims[1])
        .map(|j| origin[1] + j as f64 * resolution[1])
        .collect();
    let z_coords: Vec<f64> = (0..dims[2])
        .map(|k| origin[2] + k as f64 * resolution[2])
        .collect();

    [x_coords, y_coords, z_coords]
}

/// Generate coordinate arrays for a given grid dimension starting at the origin.
///
/// Creates uniformly spaced coordinate arrays for each spatial dimension.
///
/// # Arguments
///
/// * `dims` - Grid dimensions (nx, ny, nz)
/// * `resolution` - Spatial resolution in each dimension [dx, dy, dz]
///
/// # Returns
///
/// Array of coordinate vectors [x_coords, y_coords, z_coords]
#[must_use]
pub fn generate_coordinate_arrays(dims: [usize; 3], resolution: [f64; 3]) -> [Vec<f64>; 3] {
    generate_coordinate_arrays_with_origin(dims, resolution, [0.0, 0.0, 0.0])
}
