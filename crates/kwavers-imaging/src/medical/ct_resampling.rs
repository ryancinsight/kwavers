//! Cover the source voxel footprint on an orthogonal grid and inverse-sample CT HU.
use super::RitkVolume;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_math::numerics::operators::interpolation::trilinear_index_space;
use leto::Array3;
use ritk_io::format::dicom::DicomReadBudget;
use ritk_spatial::{Direction, Vector};

const AIR_HU: f64 = -1000.0;

impl RitkVolume {
    /// Resample CT into anatomical RPI axes from its voxel-to-LPS millimetre affine.
    /// # Errors
    /// Rejects invalid geometry and grids exceeding the image decoder's allocation budget.
    pub fn into_rpi_ct(self) -> KwaversResult<Self> {
        self.reslice_ct(
            [-Vector::x_axis(), Vector::y_axis(), -Vector::z_axis()],
            None,
            &[],
        )
    }

    pub(super) fn reslice_rpi_ct(self, planes: &[f64]) -> KwaversResult<Self> {
        self.reslice_ct(
            [-Vector::x_axis(), Vector::y_axis(), -Vector::z_axis()],
            None,
            planes,
        )
    }

    pub(super) fn reslice_ct(
        self,
        axes: [Vector<3>; 3],
        native_pitch: Option<[f64; 3]>,
        planes: &[f64],
    ) -> KwaversResult<Self> {
        let invalid =
            || KwaversError::InvalidInput("invalid or unrepresentable CT reslice geometry".into());
        let shape = self.voxels.shape();
        if shape.contains(&0) || !self.affine.iter().flatten().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        let columns: [_; 3] =
            std::array::from_fn(|j| Vector::new(std::array::from_fn(|i| self.affine[i][j])));
        let inverse = Direction::from_columns(columns)
            .try_inverse()
            .ok_or_else(invalid)?;
        let origin = Vector::<3>::new(std::array::from_fn(|i| self.affine[i][3]));
        let mut source_min = [-0.5; 3];
        let mut source_max = shape.map(|size| size as f64 - 0.5);
        if !planes.is_empty() {
            let last = planes.len() - 1;
            // At each end of an irregular stack use half of the adjacent
            // acquired interval, in the same coordinates used by frame_index.
            source_min[2] = planes[0] - 0.5 * (planes[1] - planes[0]);
            source_max[2] = planes[last] + 0.5 * (planes[last] - planes[last - 1]);
        }
        // Project all source voxel edges relative to the first centre. Doing
        // this in relative coordinates avoids cancellation at a large LPS origin.
        let mut first_center = [0.0; 3];
        let mut dims = [0; 3];
        let mut pitch = [0.0; 3];
        for (a, axis) in axes.iter().enumerate() {
            pitch[a] = native_pitch.map_or_else(|| 1.0 / (inverse * *axis).norm(), |p| p[a]);
            let mut low = 0.0;
            let mut high = 0.0;
            for j in 0..3 {
                let scale = columns[j].dot(axis);
                let start = scale * source_min[j];
                let end = scale * source_max[j];
                low += start.min(end);
                high += start.max(end);
            }
            let cells = (high - low) / pitch[a];
            if !cells.is_finite()
                || cells >= usize::MAX as f64
                || !pitch[a].is_finite()
                || pitch[a] <= 0.0
            {
                return Err(invalid());
            }
            // Round a projected width outward, allowing for floating-point
            // roundoff when the physical width is an exact multiple of pitch.
            let roundoff = 8.0 * f64::EPSILON * cells.max(1.0);
            dims[a] = (cells - roundoff).ceil().max(1.0) as usize;
            first_center[a] = low + 0.5 * pitch[a];
        }
        let bytes = dims
            .iter()
            .try_fold(size_of::<f64>(), |n, &s| n.checked_mul(s))
            .ok_or_else(invalid)?;
        if bytes > DicomReadBudget::DEFAULT.max_decoded_bytes() {
            return Err(KwaversError::InvalidInput(
                "rectified CT exceeds decoded image budget".into(),
            ));
        }
        let delta =
            axes[0] * first_center[0] + axes[1] * first_center[1] + axes[2] * first_center[2];
        let first = inverse * delta;
        let step: [_; 3] = std::array::from_fn(|i| inverse * (axes[i] * pitch[i]));
        let mut affine = [[0.0; 4]; 4];
        for row in 0..3 {
            for a in 0..3 {
                affine[row][a] = axes[a][row] * pitch[a];
            }
            affine[row][3] = origin[row] + delta[row];
        }
        affine[3][3] = 1.0;
        if !affine.iter().flatten().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        if planes.is_empty() && affine == self.affine && dims == shape {
            return Ok(self);
        }
        let mut range = (f64::INFINITY, f64::NEG_INFINITY);
        let voxels = Array3::from_shape_fn(dims, |[x, y, z]| {
            let p = first + step[0] * x as f64 + step[1] * y as f64 + step[2] * z as f64;
            // The interpolator extends boundary samples to their voxel edges.
            // The enclosing box can also contain points outside the tilted FOV.
            let value =
                if (0..3).all(|j| p[j] >= source_min[j] - 1e-8 && p[j] <= source_max[j] + 1e-8) {
                    trilinear_index_space(&self.voxels, p[0], p[1], frame_index(planes, p[2]))
                } else {
                    AIR_HU
                };
            range.0 = range.0.min(value);
            range.1 = range.1.max(value);
            value
        });
        Ok(Self {
            voxels,
            affine,
            dimensions: dims.into(),
            voxel_spacing_mm: pitch.into(),
            intensity_range: range,
        })
    }
}

// Uniform stacks have an affine depth index. For variable spacing the third
// affine coordinate is distance in mean slice intervals; bracket actual IPPs.
fn frame_index(planes: &[f64], distance: f64) -> f64 {
    if planes.is_empty() {
        return distance;
    }
    let hi = planes
        .partition_point(|&p| p < distance)
        .clamp(1, planes.len() - 1);
    let lo = hi - 1;
    lo as f64 + ((distance - planes[lo]) / (planes[hi] - planes[lo])).clamp(0.0, 1.0)
}
