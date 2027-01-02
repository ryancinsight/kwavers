//! Geometry for classic single-frame CT. Work from the acquired planes, before
//! the reader can replace an axial IOP with a rotation from the nominal tilt tag.
use super::dicom_ritk::select_unique_series;
use crate::medical::{native_image_to_volume, RitkVolume};
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use coeus_core::SequentialBackend;
use kwavers_core::error::{KwaversError, KwaversResult};
use ritk_io::format::dicom::{
    load_dicom_from_series, scan_dicom_files, DicomSliceMetadata, DicomTag, ScannedDicomSeries,
};
use ritk_spatial::Vector;
use std::{collections::HashMap, path::Path};

/// Independently measured LPS points in mm for pixel centres (0,0), (last column,0),
/// and (0,last row). Keys identify the source SOP Instance UID, independent of file order.
pub type CtPlaneLandmarks = HashMap<String, [[f64; 3]; 3]>;

/// Shear of the stored stack relative to its slice normal. Components are signed
/// toward increasing column and row index. This describes reconstructed voxels,
/// including reconstructions already corrected by the scanner.
#[derive(Debug, Clone, Copy)]
pub struct CtStackTilt {
    /// Angle between the acquired plane and the patient transverse plane, in degrees.
    pub plane_obliquity_deg: f64,
    pub shear_deg_xy: [f64; 2],
    pub magnitude_deg: f64,
    pub nominal_disagrees: Option<bool>,
    pub plane_count: usize,
    pub spacing_range_mm: [f64; 2],
    pub used_landmarks: bool,
    pub max_origin_residual_mm: f64,
}

fn invalid(reason: &str) -> KwaversError {
    KwaversError::InvalidInput(reason.into())
}

struct Plane {
    origin: Vector<3>,
    x: Vector<3>,
    y: Vector<3>,
}

impl Plane {
    fn read(
        slice: &DicomSliceMetadata,
        dims: [usize; 3],
        landmarks: Option<&CtPlaneLandmarks>,
    ) -> KwaversResult<Self> {
        if let Some(measured) = landmarks {
            let points = slice
                .sop_instance_uid
                .as_deref()
                .and_then(|uid| measured.get(uid))
                .ok_or_else(|| invalid("missing independent plane landmarks for CT instance"))?;
            if dims[0] < 2 || dims[1] < 2 {
                return Err(invalid("three distinct plane landmarks are required"));
            }
            let [origin, last_x, last_y] = points.map(Vector::new);
            return Ok(Self {
                origin,
                x: (last_x - origin) / (dims[1] - 1) as f64,
                y: (last_y - origin) / (dims[0] - 1) as f64,
            });
        }
        let origin = Vector::new(slice.image_position_mm().ok_or_else(|| {
            invalid("missing CT ImagePositionPatient; supply independent landmarks")
        })?);
        // RITK retains the original DS separately from its synthesized orientation.
        let raw = slice
            .preservation
            .object
            .get(DicomTag::new(0x0020, 0x0037))
            .and_then(|element| element.value.as_text())
            .ok_or_else(|| {
                invalid("missing acquired CT ImageOrientationPatient; supply independent landmarks")
            })?;
        let mut parts = raw.split('\\');
        let mut iop = [0.0_f64; 6];
        for value in &mut iop {
            *value = parts
                .next()
                .and_then(|s| s.trim().parse().ok())
                .ok_or_else(|| invalid("invalid CT ImageOrientationPatient"))?;
        }
        let x = Vector::new([iop[0], iop[1], iop[2]]);
        let y = Vector::new([iop[3], iop[4], iop[5]]);
        if parts.next().is_some() || (x.norm() - 1.0).abs() > 1e-4 || (y.norm() - 1.0).abs() > 1e-4
        {
            return Err(invalid("invalid CT direction cosines"));
        }
        let [dy, dx] = slice
            .pixel_spacing_mm()
            .ok_or_else(|| invalid("missing CT PixelSpacing; supply independent landmarks"))?;
        if !(dx > 0.0 && dy > 0.0) {
            return Err(invalid("invalid CT PixelSpacing"));
        }
        Ok(Self {
            origin,
            x: x * dx,
            y: y * dy,
        })
    }
}

struct Stack {
    planes: Vec<f64>,
    affine: [[f64; 4]; 4],
    axes: [Vector<3>; 3],
    tilt: CtStackTilt,
}

fn qualify(
    series: &mut ScannedDicomSeries,
    landmarks: Option<&CtPlaneLandmarks>,
) -> KwaversResult<Stack> {
    let meta = &mut series.metadata;
    let count = meta.slices.len();
    if count < 2 {
        return Err(invalid(
            "measuring CT stack shear requires at least two acquired planes",
        ));
    }
    if landmarks.is_some_and(|map| map.len() != count) {
        return Err(invalid("expected one landmark triplet per CT instance"));
    }
    let mut planes = Vec::with_capacity(count);
    let mut seen = std::collections::HashSet::with_capacity(count);
    for slice in &meta.slices {
        if let Some(uid) = slice.sop_instance_uid {
            if !seen.insert(uid) {
                return Err(invalid("duplicate CT SOP Instance UID"));
            }
        }
        if slice.sop_class_uid.as_deref() != Some("1.2.840.10008.5.1.4.1.1.2") {
            return Err(invalid(
                "CT stack rectification requires classic single-frame CT Image Storage",
            ));
        }
        planes.push(Plane::read(slice, meta.dimensions, landmarks)?);
    }
    let x = planes[0].x;
    let y = planes[0].y;
    let ux = x
        .normalized()
        .ok_or_else(|| invalid("invalid CT column axis"))?;
    let uy = y
        .normalized()
        .ok_or_else(|| invalid("invalid CT row axis"))?;
    if ux.dot(&uy).abs() > 1e-5 {
        return Err(invalid("non-orthogonal CT image plane"));
    }
    let n = ux
        .cross(&uy)
        .normalized()
        .ok_or_else(|| invalid("degenerate CT plane"))?;
    let uy = n.cross(&ux);
    let axes = [ux, uy, n];
    let [rows, cols, _] = meta.dimensions;
    // Limit differences at the far corner of the acquired plane to 0.05 mm.
    for p in &planes {
        let corner_error = (p.x - x).norm() * cols as f64 + (p.y - y).norm() * rows as f64;
        if !corner_error.is_finite()
            || corner_error > 0.05
            || !p.origin.as_slice().iter().all(|v| v.is_finite())
        {
            return Err(invalid(
                "inconsistent CT plane orientation, pixel spacing or position",
            ));
        }
    }
    let lengths = |p: Vector<3>| p.to_array().map(Length::from_unit::<Millimeter>);
    let iop = [ux[0], ux[1], ux[2], uy[0], uy[1], uy[2]];
    // Keep pixels and physical planes paired when independent measurements change ordering.
    let mut ordered: Vec<_> = std::mem::take(&mut meta.slices)
        .into_iter()
        .zip(planes)
        .collect();
    ordered.sort_by(|a, b| a.1.origin.dot(&n).total_cmp(&b.1.origin.dot(&n)));
    let origin = ordered[0].1.origin;
    let step = (ordered[count - 1].1.origin - origin) / (count - 1) as f64;
    let dz = step.dot(&n);
    if !dz.is_finite() || dz <= 0.0 {
        return Err(invalid("duplicate or invalid CT plane locations"));
    }
    let tolerance = 0.05_f64.min(dz * 0.01);
    let drift = [step.dot(&ux), step.dot(&uy)];
    let magnitude_deg = drift[0].hypot(drift[1]).atan2(dz).to_degrees();
    let mut max_residual = 0.0_f64;
    let mut nominal_disagrees = None;
    let mut positions = Vec::with_capacity(count);
    let mut irregular = false;
    let mut spacing_range_mm = [f64::INFINITY, 0.0];
    for (i, (mut slice, p)) in ordered.into_iter().enumerate() {
        let distance = (p.origin - origin).dot(&n) / dz;
        if let Some(&previous) = positions.last() {
            let gap: f64 = (distance - previous) * dz;
            if !gap.is_finite() || gap <= dz * 1e-8 {
                return Err(invalid("duplicate CT slice locations"));
            }
            spacing_range_mm[0] = spacing_range_mm[0].min(gap);
            spacing_range_mm[1] = spacing_range_mm[1].max(gap);
        }
        positions.push(distance);
        irregular |= (distance - i as f64).abs() > 1e-6;
        let residual = (p.origin - origin - step * distance).norm();
        if !residual.is_finite() || residual > tolerance {
            return Err(invalid("CT slice positions deviate from a straight acquisition trajectory; verify motion and geometry"));
        }
        max_residual = max_residual.max(residual);
        if let Some(angle) = slice.gantry_tilt_degrees() {
            *nominal_disagrees.get_or_insert(false) |=
                !angle.is_finite() || (angle.abs() - magnitude_deg).abs() > 1.0;
        }
        slice.image_position_patient = Some(lengths(p.origin));
        slice.image_orientation_patient = Some(iop);
        meta.slices.push(slice);
    }
    let spacing = [dz, y.norm(), x.norm()];
    meta.spacing = spacing.map(Length::from_unit::<Millimeter>);
    meta.direction = [n[0], n[1], n[2], uy[0], uy[1], uy[2], ux[0], ux[1], ux[2]];
    meta.origin = lengths(origin);
    let mut affine = [[0.0; 4]; 4];
    for i in 0..3 {
        affine[i] = [x[i], y[i], step[i], origin[i]];
    }
    affine[3][3] = 1.0;
    Ok(Stack {
        planes: if irregular { positions } else { Vec::new() },
        affine,
        axes,
        tilt: CtStackTilt {
            plane_obliquity_deg: n[2].abs().clamp(0., 1.).acos().to_degrees(),
            shear_deg_xy: drift.map(|d| d.atan2(dz).to_degrees()),
            magnitude_deg,
            nominal_disagrees,
            plane_count: count,
            spacing_range_mm,
            used_landmarks: landmarks.is_some(),
            max_origin_residual_mm: max_residual,
        },
    })
}

/// Load classic head CT into anatomical RPI axes. Supply independently measured
/// plane landmarks when the image-plane headers are absent or known to be wrong.
/// # Errors
/// Rejects ambiguous series, incomplete measurements and non-affine stacks.
pub fn load_head_ct_dicom(
    path: &Path,
    landmarks: Option<&CtPlaneLandmarks>,
) -> KwaversResult<(RitkVolume, CtStackTilt)> {
    let info = select_unique_series(path)?;
    if info.modality() != "CT" {
        return Err(invalid("head CT path must select a CT series"));
    }
    let (raw, stack) = read_stack(&info.file_paths, landmarks)?;
    Ok((raw.reslice_rpi_ct(&stack.planes)?, stack.tilt))
}

pub(super) fn load_acquisition_ct(
    paths: &[std::path::PathBuf],
) -> KwaversResult<(RitkVolume, CtStackTilt)> {
    let (raw, stack) = read_stack(paths, None)?;
    let pitch = raw.voxel_spacing_mm.into();
    Ok((
        raw.reslice_ct(stack.axes, Some(pitch), &stack.planes)?,
        stack.tilt,
    ))
}

fn read_stack(
    paths: &[std::path::PathBuf],
    landmarks: Option<&CtPlaneLandmarks>,
) -> KwaversResult<(RitkVolume, Stack)> {
    let mut series = scan_dicom_files(paths).map_err(|e| invalid(&e.to_string()))?;
    let stack = qualify(&mut series, landmarks)?;
    // ritk-io 0.25 regularizes a tilted stack into an expanded axis-aligned
    // volume (the measured shear is baked into the grid) instead of returning
    // the acquired planes. The measured-affine overwrite below would then
    // apply the shear a second time, so tilted stacks take the per-frame
    // decode path, exactly as irregular stacks already do.
    let mut raw = if stack.planes.is_empty() && stack.tilt.magnitude_deg == 0.0 {
        let (image, _) = load_dicom_from_series(series, &SequentialBackend)
            .map_err(|e| invalid(&e.to_string()))?;
        native_image_to_volume(&image)?
    } else {
        decode_acquired_frames(series, stack.affine)?
    };
    raw.affine = stack.affine;
    Ok((raw, stack))
}

// Multi-plane RITK decoding regularizes unequal intervals. Decode each retained
// frame once so the final geometry interpolation can use the measured depths.
fn decode_acquired_frames(
    mut series: ScannedDicomSeries,
    affine: [[f64; 4]; 4],
) -> KwaversResult<RitkVolume> {
    let meta = &mut series.metadata;
    let [rows, cols, depth] = meta.dimensions;
    let bytes = [rows, cols, depth]
        .into_iter()
        .try_fold(size_of::<f64>(), usize::checked_mul)
        .ok_or_else(|| invalid("CT dimensions overflow"))?;
    ritk_io::format::dicom::DicomReadBudget::DEFAULT
        .checked_decoded_bytes(bytes)
        .map_err(|e| invalid(&e.to_string()))?;
    let [dz, dy, dx] = meta.spacing_mm();
    let frames = std::mem::take(&mut meta.slices);
    series.num_slices = 1;
    meta.dimensions[2] = 1;
    let mut voxels = leto::Array3::zeros([cols, rows, depth]);
    let mut range = (f64::INFINITY, f64::NEG_INFINITY);
    for (k, frame) in frames.into_iter().enumerate() {
        series.metadata.slices = vec![frame];
        let (image, metadata) = load_dicom_from_series(series, &SequentialBackend)
            .map_err(|e| invalid(&e.to_string()))?;
        let samples = image.data_slice().map_err(|e| invalid(&e.to_string()))?;
        for (i, &sample) in samples.iter().enumerate() {
            let value = f64::from(sample);
            voxels[[i % cols, i / cols, k]] = value;
            range.0 = range.0.min(value);
            range.1 = range.1.max(value);
        }
        series = ScannedDicomSeries {
            path: Default::default(),
            num_slices: 1,
            metadata,
        };
    }
    Ok(RitkVolume {
        voxels,
        dimensions: (cols, rows, depth),
        voxel_spacing_mm: (dx, dy, dz),
        affine,
        intensity_range: range,
    })
}
