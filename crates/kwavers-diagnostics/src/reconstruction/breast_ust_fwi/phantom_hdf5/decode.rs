//! From the numbers in the file to a sound-speed volume.

use crate::reconstruction::breast_ust_fwi::phantom_types::{
    BreastUstPhantomStorageOrder, BreastUstSoundSpeedUnit,
};
use consus_core::Layout;
use consus_hdf5::file::Hdf5Array;
use kwavers_core::error::{KwaversError, KwaversResult};
use leto::Array3;

/// Arrange the values of a dataset as `[nx, ny, nz]` in meters per second.
///
/// HDF5 dimensions are row-major. MATLAB and Fortran store a column-major array
/// with its dimensions reversed, so its dataset is `[nz, ny, nx]`.
pub(super) fn sound_speed_volume(
    dataset: Hdf5Array<f64>,
    order: BreastUstPhantomStorageOrder,
    unit: BreastUstSoundSpeedUnit,
) -> KwaversResult<Array3<f64>> {
    let layout = match order {
        BreastUstPhantomStorageOrder::CContiguous => Layout::RowMajor,
        BreastUstPhantomStorageOrder::FortranContiguous => Layout::ColumnMajor,
    };
    let dims: [usize; 3] = dataset.dims(layout).map_err(|err| {
        KwaversError::DimensionMismatch(format!(
            "breast phantom sound-speed dataset must be rank 3: {err}"
        ))
    })?;
    if dims.contains(&0) {
        return Err(KwaversError::InvalidInput(format!(
            "breast phantom dimensions must be nonzero, got {dims:?}"
        )));
    }

    let scale = unit.scale_to_meters_per_second();
    let mut values = dataset.into_values();
    for value in &mut values {
        *value *= scale;
    }
    let [nx, ny, nz] = dims;
    match layout {
        Layout::RowMajor => Array3::from_shape_vec((nx, ny, nz), values)
            .map_err(|err| KwaversError::Shape(err.to_string())),
        Layout::ColumnMajor => Ok(Array3::from_shape_fn((nx, ny, nz), |[i, j, k]| {
            values[i + nx * (j + ny * k)]
        })),
    }
}

pub(super) fn validate_sound_speed_domain(sound_speed_m_s: &Array3<f64>) -> KwaversResult<()> {
    for &speed in sound_speed_m_s.iter() {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(KwaversError::InvalidInput(format!(
                "sound speed must be positive and finite, got {speed}"
            )));
        }
    }
    Ok(())
}
