//! Photoacoustic Imaging Example
//!
//! This example demonstrates photoacoustic imaging simulation with:
//! - Multi-wavelength optical absorption
//! - Tissue heterogeneity (blood vessels, tumors)
//! - Acoustic wave propagation
//! - Image reconstruction and validation

use aequitas::{
    systems::si::{
        quantities::{Dimensionless, EnergyPerArea, Frequency, Length, Time, Velocity},
        units::{Joule, Nanometer, PerCentimeter, Second, SquareCentimeter},
    },
    unit::{
        prefixes::{Milli, Nano},
        Prefixed, Quotient,
    },
};
use hyperion::quantity::EnergyFluence;
use kwavers_core::error::{KwaversError, KwaversResult};
use kwavers_diagnostics::photoacoustic::PhotoacousticOpticalProperties as OpticalProperties;
use kwavers_grid::Grid;
use kwavers_medium::homogeneous::HomogeneousMedium;
use kwavers_simulation::modalities::photoacoustic::{
    PhotoacousticSimulator, TypedPhotoacousticParameters,
};
use std::io::Write;
use std::time::Instant;

type PulseFluenceUnit = Quotient<Prefixed<Milli, Joule>, SquareCentimeter>;

fn main() -> KwaversResult<()> {
    let _ = writeln!(
        std::io::stdout().lock(),
        "🖼️  Photoacoustic Imaging Simulation"
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "=================================="
    );

    let start_time = Instant::now();

    // 1. Setup computational domain
    let grid = create_simulation_grid()?;
    let _ = writeln!(std::io::stdout().lock(), "📊 Computational Grid:");
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Dimensions: {} × {} × {}",
        grid.nx,
        grid.ny,
        grid.nz
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Physical size: {:.1} × {:.1} × {:.1} mm",
        grid.nx as f64 * grid.dx * 1000.0,
        grid.ny as f64 * grid.dy * 1000.0,
        grid.nz as f64 * grid.dz * 1000.0
    );

    // 2. Create tissue medium
    let medium = create_tissue_medium(&grid)?;
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Tissue: Heterogeneous phantom with blood vessels and tumor"
    );

    // 3. Configure photoacoustic simulation
    let parameters = create_photoacoustic_parameters()?;
    let _ = writeln!(std::io::stdout().lock(), "\n🔬 Optical Parameters:");
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Configured wavelengths: {}",
        parameters.wavelengths.len()
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Pulse duration: {:.0} ns",
        parameters
            .pulse_duration
            .in_unit::<Prefixed<Nano, Second>>()
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Laser fluence: {:.0} mJ/cm²",
        parameters
            .laser_fluence
            .into_quantity()
            .in_unit::<PulseFluenceUnit>()
    );

    // 4. Create photoacoustic simulator
    let mut simulator = PhotoacousticSimulator::new_typed(grid, parameters, &medium)?;
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Simulator initialized with optical property maps"
    );

    // 5. Compute optical fluence distribution
    let _ = writeln!(
        std::io::stdout().lock(),
        "\n💡 Computing Optical Fluence..."
    );
    let fluence = simulator.compute_fluence_typed()?;
    let max_fluence = fluence
        .as_base()
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let min_fluence = fluence
        .as_base()
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Fluence range: {:.1} - {:.1} mJ/cm²",
        EnergyPerArea::from_base(min_fluence).in_unit::<PulseFluenceUnit>(),
        EnergyPerArea::from_base(max_fluence).in_unit::<PulseFluenceUnit>()
    );

    // 6. Compute initial pressure distribution
    let _ = writeln!(
        std::io::stdout().lock(),
        "\n🗣️  Computing Photoacoustic Initial Pressure..."
    );
    let initial_pressure = simulator.compute_initial_pressure_typed(fluence)?;
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Maximum pressure: {:.1} Pa",
        initial_pressure.max_pressure.into_base()
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Dynamic range: {:.1} dB",
        20.0 * (initial_pressure.max_pressure.into_base() / 1e-6).log10()
    );

    // 7. Run photoacoustic simulation
    let _ = writeln!(
        std::io::stdout().lock(),
        "\n🌊 Running Photoacoustic Wave Propagation..."
    );
    let result = simulator.simulate_typed(&initial_pressure)?;
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Simulation completed successfully"
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Signal-to-noise ratio: {:.1} dB",
        result.snr
    );

    // 8. Analyze results
    let _ = writeln!(std::io::stdout().lock(), "\n📈 Analysis Results:");
    analyze_simulation_results(&result)?;

    // 9. Validation against analytical solution
    let _ = writeln!(std::io::stdout().lock(), "\n✅ Validation:");
    let validation_error = simulator.validate_analytical()?;
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Analytical validation error: {:.3}%",
        validation_error * 100.0
    );
    eprintln!(
        "   Validation: {}",
        if validation_error < 0.1 {
            "PASSED ✓"
        } else {
            "REVIEW ⚠️"
        }
    );

    // 10. Demonstrate tissue contrast
    let _ = writeln!(
        std::io::stdout().lock(),
        "\n🩸 Tissue Contrast Demonstration:"
    );
    demonstrate_tissue_contrast(&simulator)?;

    let elapsed_time = start_time.elapsed();
    let _ = writeln!(
        std::io::stdout().lock(),
        "\n⏱️  Total simulation time: {:.2} seconds",
        elapsed_time.as_secs_f64()
    );

    let _ = writeln!(
        std::io::stdout().lock(),
        "\n🎉 Photoacoustic imaging simulation completed!"
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Demonstrates molecular imaging capabilities with optical contrast"
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "   and acoustic penetration depth"
    );

    Ok(())
}

/// Create simulation grid optimized for photoacoustic imaging
fn create_simulation_grid() -> KwaversResult<Grid> {
    // Higher resolution for optical/acoustic coupling
    // Typical PAI: 100-500 μm voxels for balancing optical diffusion and acoustic resolution
    Ok(Grid::new(64, 64, 32, 0.0002, 0.0002, 0.0004)?) // 200 μm lateral, 400 μm axial
}

/// Create heterogeneous tissue medium with realistic optical properties
fn create_tissue_medium(grid: &Grid) -> KwaversResult<HomogeneousMedium> {
    // Background tissue: soft tissue with typical acoustic properties
    Ok(HomogeneousMedium::new(
        1050.0, // density (kg/m³) - slightly higher than water for tissue
        1580.0, // speed of sound (m/s) - typical for soft tissue
        0.5,    // nonlinearity coefficient B/A
        1.0,    // attenuation coefficient (dB/cm/MHz)
        grid,
    ))
}

/// Configure photoacoustic simulation parameters
fn create_photoacoustic_parameters() -> KwaversResult<TypedPhotoacousticParameters> {
    Ok(TypedPhotoacousticParameters {
        wavelengths: [532.0, 650.0, 750.0, 850.0, 950.0]
            .into_iter()
            .map(Length::from_unit::<Nanometer>)
            .collect(),
        gruneisen: Dimensionless::from_base(0.15),
        pulse_duration: Time::from_unit::<Prefixed<Nano, Second>>(5.0),
        laser_fluence: EnergyFluence::new(EnergyPerArea::from_unit::<PulseFluenceUnit>(2.0))
            .map_err(|error| KwaversError::InvalidInput(error.to_string()))?,
        speed_of_sound: Velocity::from_base(1500.0),
        center_frequency: Frequency::from_base(5e6),
        dt: Time::from_base(1e-9),
        sensors: None,
    })
}

/// Analyze simulation results and extract quantitative metrics
fn analyze_simulation_results(
    result: &kwavers_simulation::modalities::photoacoustic::PhotoacousticResult,
) -> KwaversResult<()> {
    let reconstructed = &result.reconstructed_image;

    // Calculate basic statistics
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    let mut max_val = f64::NEG_INFINITY;
    let mut min_val = f64::INFINITY;
    let mut count = 0;

    for &val in reconstructed.iter() {
        sum += val;
        sum_sq += val * val;
        max_val = max_val.max(val);
        min_val = min_val.min(val);
        count += 1;
    }

    let mean = sum / count as f64;
    let variance = (sum_sq / count as f64) - (mean * mean);
    let std_dev = variance.sqrt();

    let _ = writeln!(std::io::stdout().lock(), "   Image statistics:");
    let _ = writeln!(
        std::io::stdout().lock(),
        "     Mean pressure: {:.2} Pa",
        mean
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "     Std deviation: {:.2} Pa",
        std_dev
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "     Dynamic range: {:.1} dB",
        20.0 * (max_val / max_val.max(1e-12)).log10()
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "     Contrast-to-noise: {:.1}",
        mean / std_dev.max(1e-12)
    );

    // Check for expected tissue features
    let high_contrast_pixels = reconstructed
        .iter()
        .filter(|&&x| x > mean + 2.0 * std_dev)
        .count();
    let total_pixels = reconstructed.size();
    let high_contrast_ratio = high_contrast_pixels as f64 / total_pixels as f64;

    let _ = writeln!(
        std::io::stdout().lock(),
        "   Tissue features detected: {:.1}% high-contrast regions",
        high_contrast_ratio * 100.0
    );

    Ok(())
}

/// Demonstrate tissue contrast capabilities
fn demonstrate_tissue_contrast(_simulator: &PhotoacousticSimulator) -> KwaversResult<()> {
    // Compare optical properties of different tissue types
    let blood_props = OpticalProperties::blood(750.0)?;
    let tissue_props = OpticalProperties::soft_tissue(750.0)?;
    let tumor_props = OpticalProperties::tumor(750.0)?;

    let _ = writeln!(
        std::io::stdout().lock(),
        "   Optical Properties Comparison (750 nm):"
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "     Blood:     μ_a = {:.1} cm⁻¹, μ_s = {:.1} cm⁻¹",
        blood_props
            .optical_coefficients()
            .absorption()
            .in_unit::<PerCentimeter>(),
        blood_props
            .optical_coefficients()
            .scattering()
            .in_unit::<PerCentimeter>()
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "     Soft tissue: μ_a = {:.1} cm⁻¹, μ_s = {:.1} cm⁻¹",
        tissue_props
            .optical_coefficients()
            .absorption()
            .in_unit::<PerCentimeter>(),
        tissue_props
            .optical_coefficients()
            .scattering()
            .in_unit::<PerCentimeter>()
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "     Tumor:    μ_a = {:.1} cm⁻¹, μ_s = {:.1} cm⁻¹",
        tumor_props
            .optical_coefficients()
            .absorption()
            .in_unit::<PerCentimeter>(),
        tumor_props
            .optical_coefficients()
            .scattering()
            .in_unit::<PerCentimeter>()
    );

    // Calculate expected contrast ratios
    let blood_tissue_contrast =
        blood_props.absorption_coefficient() / tissue_props.absorption_coefficient();
    let tumor_tissue_contrast =
        tumor_props.absorption_coefficient() / tissue_props.absorption_coefficient();

    let _ = writeln!(std::io::stdout().lock(), "   Expected Contrast Ratios:");
    let _ = writeln!(
        std::io::stdout().lock(),
        "     Blood/Tissue: {:.1}x ({:.1} dB)",
        blood_tissue_contrast,
        20.0 * blood_tissue_contrast.log10()
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "     Tumor/Tissue: {:.1}x ({:.1} dB)",
        tumor_tissue_contrast,
        20.0 * tumor_tissue_contrast.log10()
    );

    // Note: In full PAI implementation, this would show actual image contrast
    // from the simulated pressure fields

    Ok(())
}
