//! Homogeneous-medium photoacoustic back-projection (Xu & Wang, PRE 71, 016706).
//! Explicit surface quadrature is required for quantitative UBP. Position-only
//! weighting is an approximation, not a substitute for detector aperture metadata.

use aequitas::systems::si::quantities::{Area, Frequency, Length, Time, Velocity};
use aequitas::systems::si::units::{Hertz, Meter, MeterPerSecond, Second, SquareMeter};
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_grid::Grid;
use leto::{Array3, ArrayView2};

/// Logical axes of the recorded pressure array.
#[derive(Debug, Clone, Copy)]
pub enum TraceLayout {
    SensorTime,
    TimeSensor,
}

/// Point detector surface quadrature metadata. Normal points into the domain.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceDetector {
    pub position: [Length<f64>; 3],
    pub inward_normal: [f64; 3],
    pub area: Area<f64>,
}

/// Uniformly sampled signed pressure, in pascals, starting at an absolute time.
#[derive(Debug, Clone, Copy)]
pub struct Acquisition {
    pub sound_speed: Velocity<f64>,
    pub sampling_frequency: Frequency<f64>,
    pub start_time: Time<f64>,
}

impl Acquisition {
    #[must_use]
    pub fn from_si(c: f64, fs: f64, t0: f64) -> Self {
        Self {
            sound_speed: Velocity::from_unit::<MeterPerSecond>(c),
            sampling_frequency: Frequency::from_unit::<Hertz>(fs),
            start_time: Time::from_unit::<Second>(t0),
        }
    }
}

/// Missing samples must not be replaced by the first or last recorded sample.
#[derive(Debug, Clone, Copy)]
pub enum MissingArrival {
    Reject,
    ZeroExtend,
}

/// Position-only quadrature approximations.
#[derive(Debug, Clone, Copy)]
pub enum ApproximateWeight {
    Uniform,
    InverseDistance { power: f64 },
}

#[derive(Clone, Copy)]
pub(crate) enum ProjectionTerm {
    Universal,
    Pressure,
}

#[derive(Clone, Copy)]
enum Geometry {
    Surface { position: [f64; 3], normal: [f64; 3], area: f64 },
    Point { position: [f64; 3], weight: ApproximateWeight },
}

fn invalid(message: &str) -> KwaversError {
    KwaversError::InvalidInput(message.to_owned())
}

impl Geometry {
    fn position(self) -> [f64; 3] {
        match self {
            Self::Surface { position, .. } | Self::Point { position, .. } => position,
        }
    }

    fn weight(self, delta: [f64; 3], distance: f64) -> KwaversResult<f64> {
        let w = match self {
            Self::Surface { normal, area, .. } => {
                if distance == 0.0 {
                    return Err(invalid("UBP voxel coincides with a surface detector"));
                }
                let cosine = normal.iter().zip(delta).map(|(n, x)| n * (x / distance)).sum::<f64>();
                (area / distance / distance) * cosine.max(0.0)
            }
            Self::Point { weight: ApproximateWeight::Uniform, .. } => 1.0,
            Self::Point { weight: ApproximateWeight::InverseDistance { power }, .. } => {
                // A singular point weight has no defined quadrature at coincidence.
                // Exclude this detector at that voxel in the approximate mode.
                if distance == 0.0 { 0.0 } else { distance.powf(-power) }
            }
        };
        if !w.is_finite() || w < 0.0 {
            return Err(invalid("nonfinite UBP weight"));
        }
        Ok(w)
    }
}

/// Quantitative surface-weighted UBP for signed pressure in a homogeneous medium.
/// Requires a valid acquisition surface and adequate sampling; finite aperture
/// response and incomplete angular coverage are not corrected by normalization.
///
/// # Errors
/// Invalid input, singular detector geometry, uncovered voxels, or missing
/// arrivals under the reject policy.
pub fn reconstruct_surface(
    grid: &Grid,
    data: ArrayView2<f64>,
    layout: TraceLayout,
    detectors: &[SurfaceDetector],
    acquisition: Acquisition,
    missing: MissingArrival,
) -> KwaversResult<Array3<f64>> {
    let geometry = detectors.iter().map(|d| {
        let position = d.position.map(|v| v.in_unit::<Meter>());
        let area = d.area.in_unit::<SquareMeter>();
        let n2 = d.inward_normal.iter().map(|x| x*x).sum::<f64>();
        if !area.is_finite() || area <= 0.0 || !n2.is_finite() || (n2-1.0).abs() > 1e-10 {
            return Err(invalid("invalid UBP detector area or inward unit normal"));
        }
        Ok(Geometry::Surface { position, normal: d.inward_normal, area })
    }).collect::<KwaversResult<Vec<_>>>()?;
    reconstruct(grid, data, layout, &geometry, acquisition, missing, ProjectionTerm::Universal)
}

/// Approximate position-only UBP. Uses explicit zero extension and excludes
/// singular inverse-distance detectors. No quantitative surface claim.
///
/// # Errors
/// Invalid grid, acquisition, shape, positions, or nonfinite arithmetic.
pub fn reconstruct_points(
    grid: &Grid,
    data: ArrayView2<f64>,
    layout: TraceLayout,
    positions: &[[f64; 3]],
    acquisition: Acquisition,
    weight: ApproximateWeight,
) -> KwaversResult<Array3<f64>> {
    project_points(grid, data, layout, positions, acquisition, weight, ProjectionTerm::Universal)
}

pub(crate) fn project_points(
    grid: &Grid,
    data: ArrayView2<f64>,
    layout: TraceLayout,
    positions: &[[f64; 3]],
    acquisition: Acquisition,
    weight: ApproximateWeight,
    term: ProjectionTerm,
) -> KwaversResult<Array3<f64>> {
    if let ApproximateWeight::InverseDistance { power } = weight {
        if !power.is_finite() { return Err(invalid("invalid UBP distance power")); }
    }
    let geometry = positions.iter().map(|&position| Geometry::Point { position, weight }).collect::<Vec<_>>();
    reconstruct(grid, data, layout, &geometry, acquisition, MissingArrival::ZeroExtend, term)
}

fn reconstruct(
    grid: &Grid,
    data: ArrayView2<f64>,
    layout: TraceLayout,
    geometry: &[Geometry],
    acquisition: Acquisition,
    missing: MissingArrival,
    term: ProjectionTerm,
) -> KwaversResult<Array3<f64>> {
    let c = acquisition.sound_speed.in_unit::<MeterPerSecond>();
    let fs = acquisition.sampling_frequency.in_unit::<Hertz>();
    let t0 = acquisition.start_time.in_unit::<Second>();
    let start_sample = t0 * fs;
    if !c.is_finite() || c <= 0.0 || !fs.is_finite() || fs <= 0.0 || !start_sample.is_finite() {
        return Err(invalid("invalid UBP acquisition timing"));
    }
    let [a,b] = data.shape();
    let (ns,nt) = match layout { TraceLayout::SensorTime => (a,b), TraceLayout::TimeSensor => (b,a) };
    if ns == 0 || ns != geometry.len() || nt < 3 {
        return Err(invalid("UBP requires matching detectors and at least three samples"));
    }
    grid.prepare_cell_lookup().map_err(|_| invalid("invalid UBP grid"))?;
    let count = grid.checked_size().ok_or_else(|| invalid("UBP grid size overflow"))?;
    let len = ns.checked_mul(nt).ok_or_else(|| invalid("UBP trace length overflow"))?;
    let mut projected = Vec::new();
    projected.try_reserve_exact(len).map_err(|_| invalid("UBP trace allocation failed"))?;
    for (s,det) in geometry.iter().enumerate() {
        if det.position().iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite UBP detector position"));
        }
        let p = |i: usize| match layout { TraceLayout::SensorTime => data[[s,i]], TraceLayout::TimeSensor => data[[i,s]] };
        for i in 0..nt {
            let v = p(i);
            let value = match term {
                ProjectionTerm::Pressure => v,
                ProjectionTerm::Universal => {
                    // Second-order finite differences in sample coordinates.
                    // t dp/dt = (t0 fs + i) dp/di.
                    let slope = if i == 0 { (4.0*(p(1)-v)-(p(2)-v))*0.5 }
                        else if i == nt-1 { (4.0*(v-p(i-1))-(v-p(i-2)))*0.5 }
                        else { (p(i+1)-p(i-1))*0.5 };
                    2.0 * (-(start_sample+i as f64)).mul_add(slope,v)
                }
            };
            if !v.is_finite() || !value.is_finite() { return Err(invalid("nonfinite UBP trace")); }
            projected.push(value);
        }
    }
    let (nx,ny,nz) = grid.dimensions();
    let mut output = Vec::new();
    output.try_reserve_exact(count).map_err(|_| invalid("UBP volume allocation failed"))?;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let (x,y,z) = grid.indices_to_coordinates(i,j,k);
                let mut sum = 0.0;
                let mut weights = 0.0;
                for (s,det) in geometry.iter().enumerate() {
                    let pos = det.position();
                    let r = [x-pos[0],y-pos[1],z-pos[2]];
                    let d = r[0].mul_add(r[0],r[1].mul_add(r[1],r[2]*r[2])).sqrt();
                    if !d.is_finite() { return Err(invalid("nonfinite UBP distance")); }
                    let w = det.weight(r,d)?;
                    if w == 0.0 { continue; }
                    weights += w;
                    let u = (d/c-t0)*fs;
                    if !u.is_finite() { return Err(invalid("nonfinite UBP arrival")); }
                    if u < 0.0 || u > (nt-1) as f64 {
                        match missing {
                            MissingArrival::Reject => return Err(invalid("UBP arrival outside recording")),
                            MissingArrival::ZeroExtend => continue,
                        }
                    }
                    let lo = (u.floor() as usize).min(nt-2);
                    let f = u-lo as f64;
                    let trace = &projected[s*nt..(s+1)*nt];
                    let b = trace[lo].mul_add(1.0-f,trace[lo+1]*f);
                    sum = b.mul_add(w,sum);
                }
                let value = sum/weights;
                if !value.is_finite() { return Err(invalid("UBP voxel has no coverage or nonfinite result")); }
                output.push(value);
            }
        }
    }
    Array3::from_shape_vec([nx,ny,nz],output).map_err(|_| invalid("UBP output shape mismatch"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use leto::Array2;

    #[test]
    fn fractional_arrival_derivative_layout_origin_and_area() {
        let mut grid = Grid::new(1,1,1,0.25,0.5,0.75).unwrap();
        grid.origin = [2.0,0.0,0.0];
        // Both detectors are 1.25 m from the voxel. p(t)=a+b t
        // gives exactly 2a, including nonzero recording start.
        let det = [
            SurfaceDetector { position: [0.75,0.0,0.0].map(Length::from_unit::<Meter>),
                inward_normal: [1.0,0.0,0.0], area: Area::from_unit::<SquareMeter>(1.0) },
            SurfaceDetector { position: [3.25,0.0,0.0].map(Length::from_unit::<Meter>),
                inward_normal: [-0.5,0.75_f64.sqrt(),0.0], area: Area::from_unit::<SquareMeter>(4.0) },
        ];
        let a = Acquisition::from_si(1.0,2.0,0.5);
        let mut st = Array2::zeros([2,5]);
        let mut ts = Array2::zeros([5,2]);
        for s in 0..2 {
            for i in 0..5 {
                let t = 0.5+i as f64*0.5;
                let p = if s == 0 { 1.0+3.0*t } else { 4.0-2.0*t };
                st[[s,i]]=p;
                ts[[i,s]]=p;
            }
        }
        for (data,layout) in [(st.view(),TraceLayout::SensorTime),(ts.view(),TraceLayout::TimeSensor)] {
            let volume = reconstruct_surface(&grid,data,layout,&det,a,MissingArrival::Reject).unwrap();
            // Solid-angle ratio 1:2. Expected (2+2*8)/3=6 Pa.
            assert!((volume[[0,0,0]]-6.0).abs()<1e-12);
        }
    }

    #[test]
    fn quadratic_trace_requires_fractional_interpolation() {
        let grid = Grid::new(1,1,1,1.0,1.0,1.0).unwrap();
        let mut data = Array2::zeros([1,4]);
        for i in 0..4 { data[[0,i]] = (i*i) as f64; }
        let output = reconstruct_points(&grid,data.view(),TraceLayout::SensorTime,
            &[[1.25,0.0,0.0]],Acquisition::from_si(1.0,1.0,0.0),ApproximateWeight::Uniform).unwrap();
        // b(1)=-2, b(2)=-8. Fractional interpolation at 1.25 => -3.5.
        assert!((output[[0,0,0]]+3.5).abs()<1e-12);
    }

    #[test]
    fn out_of_record_is_zero_not_endpoint() {
        let grid = Grid::new(1,1,1,1.0,1.0,1.0).unwrap();
        let data = Array2::from_shape_vec([1,3],vec![4.0,4.0,4.0]).unwrap();
        let output = reconstruct_points(&grid,data.view(),TraceLayout::SensorTime,
            &[[4.0,0.0,0.0]],Acquisition::from_si(1.0,1.0,0.0),ApproximateWeight::Uniform).unwrap();
        assert_eq!(output[[0,0,0]],0.0);
    }
}
