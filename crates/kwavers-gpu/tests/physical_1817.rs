//! Branch-only physical adapter qualification for Kwavers #1817.
#![cfg(feature = "gpu")]
use kwavers_gpu::backend::provider::GpuProviderBackend;
use kwavers_gpu::gpu::{GpuThermalAcousticConfig, GpuThermalAcousticSolver};
use aequitas::systems::si::quantities::ThermodynamicTemperature;
use leto::Array3;

#[test]
fn physical_thermal_roundtrip() {
    let solver = GpuThermalAcousticSolver::new(GpuThermalAcousticConfig::default().into()).unwrap();
    let gpu = solver.provider().hephaestus_device();
    let info = gpu.adapter_info().expect("hardware identity");
    println!("Adapter {info:?}");
    assert!(matches!(info.device_type, wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu));
    if cfg!(windows) { assert_eq!(info.vendor, 0x10de); assert_eq!(info.backend, wgpu::Backend::Vulkan); }
    if cfg!(target_os="macos") { assert_eq!(info.backend, wgpu::Backend::Metal); }
    let shape = [64,64,64];
    let z = Array3::zeros(shape);
    let t = Array3::from_shape_vec(shape,vec![ThermodynamicTemperature::from_base(310.15);64*64*64]).unwrap();
    let start = std::time::Instant::now();
    let b = solver.buffers();
    b.upload_fields(gpu.queue(), &z,&z,&z,&z,&t).unwrap();
    let (_,_,back) = pollster::block_on(b.download_fields(gpu.device(),gpu.queue())).unwrap();
    println!("64 cubed first field set round trip {:?}",start.elapsed());
    assert_eq!(t.as_slice(),back.as_slice());
}

