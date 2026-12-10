//! Node-centred isotropic grid covering the source crop in physical space.
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use kwavers_core::error::{KwaversError, KwaversResult};

pub(super) const AIR_HU: f64 = -1000.0;

pub(super) fn source_spacing(mm: [f64; 3]) -> KwaversResult<[Length; 3]> {
    let spacing = mm.map(Length::from_unit::<Millimeter>);
    if spacing
        .iter()
        .any(|d| !d.as_base().is_finite() || *d.as_base() <= 0.0)
    {
        return Err(KwaversError::InvalidInput(
            "CT spacing must be finite and positive".into(),
        ));
    }
    Ok(spacing)
}

pub(super) struct SamplingGrid<const N: usize> {
    pub pitch: Length,
    pub origin: [f64; N],
    pub step: [f64; N],
}

impl<const N: usize> SamplingGrid<N> {
    pub fn covering(
        bounds: [[usize; 2]; N],
        spacing: [Length; N],
        nodes: usize,
    ) -> KwaversResult<Self> {
        if nodes
            .checked_pow(N as u32)
            .is_none_or(|count| count > isize::MAX as usize / size_of::<f64>())
        {
            return Err(KwaversError::InvalidInput(
                "CT target grid is too large".into(),
            ));
        }
        let span_m = (0..N)
            .map(|a| (bounds[a][1] - bounds[a][0]) as f64 * spacing[a].as_base())
            .fold(0.0, f64::max);
        let pitch = Length::from_base(span_m / (nodes - 1) as f64);
        let step = spacing.map(|d| *pitch.as_base() / d.as_base());
        let origin = std::array::from_fn(|a| {
            let [low, high] = bounds[a];
            (low as f64 + high as f64 - (nodes - 1) as f64 * step[a]) * 0.5
        });
        if step.iter().any(|v| !v.is_finite() || *v <= 0.0) || !origin.iter().all(|v| v.is_finite())
        {
            return Err(KwaversError::InvalidInput(
                "CT crop has no representable physical grid".into(),
            ));
        }
        Ok(Self {
            pitch,
            origin,
            step,
        })
    }

    pub fn coordinates(&self, shape: [usize; N], nodes: usize) -> [Vec<Option<f64>>; N] {
        std::array::from_fn(|axis| {
            let last = (shape[axis] - 1) as f64;
            let roundoff = 8.0 * f64::EPSILON * (last + self.origin[axis].abs() + 1.0);
            (0..nodes)
                .map(|node| {
                    let x = self.step[axis].mul_add(node as f64, self.origin[axis]);
                    (x >= -roundoff && x <= last + roundoff).then(|| x.clamp(0.0, last))
                })
                .collect()
        })
    }
}
