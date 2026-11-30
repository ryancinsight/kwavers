use super::super::config::Beamforming3dApodizationWindow;
use super::super::processor::BeamformingProcessor3D;
#[cfg(feature = "gpu")]
use super::super::provider::BeamformingGpuProvider;
#[cfg(feature = "gpu")]
use kwavers_core::error::KwaversError;
use kwavers_core::error::KwaversResult;
use leto::{Array3, Array4};

#[cfg(feature = "gpu")]
impl<P> BeamformingProcessor3D<P>
where
    P: BeamformingGpuProvider,
{
    /// Process delay-and-sum beamforming (GPU path).
    ///
    /// When `dynamic_focusing` is `false`, the static DAS kernel
    /// (`beamforming_3d.wgsl`) runs a single coherent-summation pass with fixed
    /// time-of-flight delays.  When `dynamic_focusing` is `true`, the
    /// dynamic-focus kernel (`dynamic_focus_3d.wgsl`) is used: CPU-pre-computed
    /// delay tables are uploaded as a GPU storage buffer and the shader applies
    /// depth-stratified focal zones with optional variable aperture.
    ///
    /// Optional sub-volume processing is supported for memory-constrained systems
    /// in the static path; dynamic-focus processes the full volume in a single pass.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn process_delay_and_sum(
        &self,
        rf_data: &Array4<f32>,
        dynamic_focusing: bool,
        apodization: &Beamforming3dApodizationWindow,
        sub_volume_size: Option<(usize, usize, usize)>,
    ) -> KwaversResult<Array3<f32>> {
        let apodization_weights = self.create_apodization_weights(apodization);

        if dynamic_focusing {
            // Dynamic-focus path: uses dedicated pipeline + delay tables.
            return self.dynamic_focus_gpu(rf_data, apodization, &apodization_weights);
        }

        if let Some(sub_size) = sub_volume_size {
            self.delay_and_sum_subvolume_gpu(
                rf_data,
                dynamic_focusing,
                apodization,
                &apodization_weights,
                sub_size,
            )
        } else {
            self.delay_and_sum_gpu(rf_data, dynamic_focusing, apodization, &apodization_weights)
        }
    }
}

#[cfg(not(feature = "gpu"))]
impl BeamformingProcessor3D {
    /// CPU delay-and-sum dispatch.
    ///
    /// Forwards to [`super::super::cpu::delay_and_sum_cpu_reference`].  The `dynamic_focusing`
    /// and `sub_volume_size` flags are accepted for API symmetry with the GPU path;
    /// the CPU kernel processes the whole volume through Moirai data parallelism.
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn process_delay_and_sum(
        &self,
        rf_data: &Array4<f32>,
        _dynamic_focusing: bool,
        apodization: &Beamforming3dApodizationWindow,
        _sub_volume_size: Option<(usize, usize, usize)>,
    ) -> KwaversResult<Array3<f32>> {
        super::super::cpu::delay_and_sum_cpu_reference(rf_data, &self.config, apodization)
    }
}

#[cfg(feature = "gpu")]
impl<P> BeamformingProcessor3D<P>
where
    P: BeamformingGpuProvider,
{
    /// Process MVDR 3D beamforming (GPU path — stub).
    ///
    /// # References
    /// - Van Veen & Buckley (1988) "Beamforming: A versatile approach to spatial filtering"
    /// - Synnevåg et al. (2009) "Adaptive beamforming applied to medical ultrasound imaging"
    /// # Errors
    /// - Returns `KwaversError::System` always (GPU MVDR not yet implemented).
    ///
    #[allow(clippy::unused_self)] // Signature mirrors the CPU-path method; stub does not use state yet.
    pub(super) fn process_mvdr_3d(
        &mut self,
        rf_data: &Array4<f32>,
        diagonal_loading: f32,
        subarray_size: [usize; 3],
    ) -> KwaversResult<Array3<f32>> {
        let _ = (rf_data, diagonal_loading, subarray_size);
        Err(KwaversError::System(
            kwavers_core::error::SystemError::FeatureNotAvailable {
                feature: "mvdr-3d".to_string(),
                reason: "MVDR 3D reconstruction is not implemented".to_string(),
            },
        ))
    }
}

#[cfg(not(feature = "gpu"))]
impl BeamformingProcessor3D {
    /// CPU MVDR-3D adaptive beamforming.
    ///
    /// Forwards to [`super::super::cpu::mvdr_cpu`] which implements spatially-smoothed
    /// covariance estimation (Shan & Kailath 1985), relative diagonal loading,
    /// and the Leto-owned linear-solver surface.
    ///
    /// # References
    /// - Capon (1969): original MVDR
    /// - Synnevåg, Austeng & Holm (2007): medical ultrasound MVDR
    /// # Errors
    /// - Returns [`Err`] if an internal constraint is violated.
    ///
    pub(super) fn process_mvdr_3d(
        &mut self,
        rf_data: &Array4<f32>,
        diagonal_loading: f32,
        subarray_size: [usize; 3],
    ) -> KwaversResult<Array3<f32>> {
        super::super::cpu::mvdr_cpu(rf_data, &self.config, diagonal_loading, subarray_size)
    }
}
