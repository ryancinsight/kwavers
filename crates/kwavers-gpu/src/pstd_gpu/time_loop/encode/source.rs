//! `encode_source_injection`: pressure-source and velocity-source injection.

use super::super::super::{state::WgpuPstdState, PstdParams};
use super::super::buffer::VELOCITY_WINDOW;
use super::StepCtx;
use hephaestus_core::Result;
use hephaestus_wgpu::WgpuGroupedSequence;

struct SourceInjection<'a> {
    bind_group: &'a wgpu::BindGroup,
    count: usize,
    signal_step: u32,
    signal_stride: u32,
    apply_correction: bool,
    inject_pipeline: &'a wgpu::ComputePipeline,
    add_pipeline: &'a wgpu::ComputePipeline,
}

impl WgpuPstdState {
    /// Encode a k-space-filtered additive source into its destination field.
    fn encode_source_injection(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
        ctx: &StepCtx,
        bg: &wgpu::BindGroup,
        step: u32,
        injection: SourceInjection<'_>,
    ) -> Result<()> {
        let ew = ctx.elem_wg;
        self.dispatch(
            sequence,
            &ctx.params(step, 0),
            &self.pipelines.zero_kspace,
            bg,
            ew,
            "zero_ksp",
        );
        let source_params = PstdParams {
            axis: injection.count as u32,
            step: injection.signal_step,
            nt: injection.signal_stride,
            ..ctx.params(step, 0)
        };
        self.dispatch(
            sequence,
            &source_params,
            injection.inject_pipeline,
            injection.bind_group,
            StepCtx::ceil_div(injection.count, 256),
            "inject_source",
        );
        if injection.apply_correction {
            self.encode_forward_fft(sequence)?;
            self.dispatch(
                sequence,
                &ctx.params(step, 0),
                &self.pipelines.apply_source_kappa,
                bg,
                ew,
                "src_kappa",
            );
            self.encode_inverse_fft(sequence)?;
        }
        self.dispatch(
            sequence,
            &ctx.params(step, 0),
            injection.add_pipeline,
            bg,
            ew,
            "add_source",
        );
        Ok(())
    }

    /// Encode the velocity source after the velocity update.
    pub(in crate::pstd_gpu) fn encode_velocity_source_injection(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
        ctx: &StepCtx,
        bg: &wgpu::BindGroup,
        bg_vel: &wgpu::BindGroup,
        step: u32,
        source_active: bool,
    ) -> Result<()> {
        if ctx.n_vel_x > 0 && source_active {
            self.encode_source_injection(
                sequence,
                ctx,
                bg,
                step,
                SourceInjection {
                    bind_group: bg_vel,
                    count: ctx.n_vel_x,
                    signal_step: step % VELOCITY_WINDOW as u32,
                    signal_stride: ctx.nt.min(VELOCITY_WINDOW as u32),
                    apply_correction: ctx.velocity_source_correction,
                    inject_pipeline: &self.pipelines.inject_vel_x,
                    add_pipeline: &self.pipelines.add_kspace_to_field_ux,
                },
            )?;
        }
        Ok(())
    }

    /// Encode the pressure source after the density update.
    pub(in crate::pstd_gpu) fn encode_pressure_source_injection(
        &self,
        sequence: &mut WgpuGroupedSequence<'_>,
        ctx: &StepCtx,
        bg: &wgpu::BindGroup,
        step: u32,
        source_active: bool,
    ) -> Result<()> {
        if ctx.n_src > 0 && source_active {
            self.encode_source_injection(
                sequence,
                ctx,
                bg,
                step,
                SourceInjection {
                    bind_group: bg,
                    count: ctx.n_src,
                    signal_step: step,
                    signal_stride: ctx.nt,
                    apply_correction: ctx.pressure_source_correction,
                    inject_pipeline: &self.pipelines.inject_src,
                    add_pipeline: &self.pipelines.add_kspace_to_density,
                },
            )?;
        }
        Ok(())
    }
}
