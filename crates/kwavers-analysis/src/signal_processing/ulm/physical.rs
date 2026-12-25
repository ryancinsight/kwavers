//! Explicit calibration from detector indices to a local metric image plane.
use super::BubbleTrack;
use aequitas::systems::si::quantities::Length;
use kwavers_core::error::{KwaversError, KwaversResult};

/// Calibrated trajectory with the first pixel centre at the local origin.
#[derive(Clone, Debug)]
pub struct PhysicalTrack {
    pub(super) detections: Vec<PhysicalSample>,
}
#[derive(Clone, Debug)]
pub(super) struct PhysicalSample {
    pub(super) x: Length,
    pub(super) z: Length,
    pub(super) frame: usize,
}
impl BubbleTrack {
    /// Apply lateral and axial pitches after association in pixel space.
    /// Reject invalid spacing, nonfinite positions and non-increasing frames.
    ///
    /// # Errors
    ///
    /// Returns `KwaversError::InvalidInput` when a pitch is not finite and
    /// positive, a scaled position is not finite, or frames do not strictly
    /// increase.
    pub fn to_physical(&self, spacing: [Length; 2]) -> KwaversResult<PhysicalTrack> {
        if !spacing
            .iter()
            .all(|s| s.into_base().is_finite() && s.into_base() > 0.)
        {
            return Err(KwaversError::InvalidInput(
                "expected positive finite x,z pitches".into(),
            ));
        }
        let mut detections = Vec::with_capacity(self.detections.len());
        let mut previous = None;
        for d in &self.detections {
            let x = d.x * spacing[0].into_base();
            let z = d.z * spacing[1].into_base();
            if !x.is_finite() || !z.is_finite() || previous.is_some_and(|p| p >= d.frame) {
                return Err(KwaversError::InvalidInput(
                    "invalid position or frame order".into(),
                ));
            }
            previous = Some(d.frame);
            detections.push(PhysicalSample {
                x: Length::from_base(x),
                z: Length::from_base(z),
                frame: d.frame,
            });
        }
        Ok(PhysicalTrack { detections })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal_processing::ulm::*;
    use aequitas::systems::si::quantities::Time;
    use leto::Array2;

    #[test]
    fn detector_to_maps_with_anisotropic_pitch() {
        let detector = GaussianLocalizer::new(GaussianLocalizationConfig {
            min_sigma_px: 0.5,
            max_sigma_px: 3.,
            ..Default::default()
        });
        let mut tracker = HungarianTracker::new(TrackingConfig::default());
        for frame in 0..3 {
            let img = Array2::from_shape_fn([24, 48], |[z, x]| {
                let dx = x as f64 - (37.4 + frame as f64);
                let dz = z as f64 - (12.4 - frame as f64);
                8. * (-0.5 * (dx * dx + dz * dz)).exp() + 0.1
            });
            let points = detector.localize_frame(&img, frame).unwrap();
            assert_eq!(points.len(), 1);
            tracker.update(&points);
        }
        let tracks = tracker.finalize();
        assert_eq!(tracks.len(), 1);
        assert!(tracks[0].to_physical([Length::from_base(0.); 2]).is_err());
        let metric = [tracks[0]
            .to_physical([Length::from_base(40e-6), Length::from_base(80e-6)])
            .unwrap()];
        let mut sr = SuperResReconstructor::new(SuperResConfig {
            x_extent: Length::from_base(0.002),
            z_extent: Length::from_base(0.002),
            pixel_size: Length::from_base(20e-6),
            mode: RenderMode::Histogram,
            smooth_halfwidth: 0,
            ..Default::default()
        })
        .unwrap();
        sr.accumulate(&metric);
        assert_eq!(sr.image().iter().sum::<f64>(), 3.);
        let mut mapper = VelocityMapper::new(VelocityMapConfig {
            x_extent: Length::from_base(0.002),
            z_extent: Length::from_base(0.002),
            pixel_size: Length::from_base(20e-6),
            frame_dt: Time::from_base(0.002),
            min_count: 1,
            ..Default::default()
        })
        .unwrap();
        mapper.accumulate(&metric);
        let map = mapper.compute();
        assert_eq!(map.count.iter().sum::<u32>(), 2);
        for (index, &count) in map.count.indexed_iter() {
            if count > 0 {
                assert!((map.vx[index] - 0.02).abs() < 1e-6);
                assert!((map.vz[index] + 0.04).abs() < 1e-6);
            }
        }
    }
}
