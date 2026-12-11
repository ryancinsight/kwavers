//! Shear Wave Elastography (SWE) for Liver Fibrosis Assessment
//!
//! This example demonstrates clinical shear wave elastography for non-invasive
//! illustration of liver stiffness and study-specific staging. The simulation includes:
//!
//! 1. Acoustic Radiation Force Impulse (ARFI) push pulse generation
//! 2. Shear wave propagation in viscoelastic tissue
//! 3. Ultrafast displacement tracking
//! 4. Elasticity reconstruction from shear wave speed
//! 5. Preliminary study-specific stiffness classification (not clinical validation)
//!
//! ## Clinical Context
//!
//! Liver fibrosis staging is critical for managing chronic liver diseases.
//! Traditional biopsy is invasive with sampling errors. SWE provides:
//!
//! - Non-invasive tissue characterization
//! - Real-time imaging capabilities
//! - Quantitative stiffness measurements (kPa)
//! - Improved patient comfort and safety
//!
//! ## Technical Implementation
//!
//! The simulation uses the following parameters based on clinical protocols:
//! - ARFI push: 4.5 MHz, 67 μs duration, 1500 W/cm² intensity
//! - Tracking: 8 MHz imaging frequency, 10 kHz frame rate
//! - Tissue: Viscoelastic model (E = 2-12 kPa, η = 1-5 Pa·s)
//! - Reconstruction: Time-of-flight method with phase gradient refinement

use kwavers_analysis::signal_processing::tissue_staging::{
    classify_liver_roi, FibrosisStage, RoiStaging,
};
use kwavers_core::error::KwaversError;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_imaging::ultrasound::elastography::InversionMethod;
use kwavers_medium::homogeneous::HomogeneousMedium;
use kwavers_physics::acoustics::imaging::modalities::elastography::displacement::DisplacementEstimator;
use kwavers_physics::acoustics::imaging::modalities::elastography::radiation_force::PushPulseParameters;
use kwavers_physics::acoustics::imaging::modalities::elastography::AcousticRadiationForce;
use kwavers_solver::forward::elastic::swe::{ElasticWaveConfig, ElasticWaveSolver};
use kwavers_solver::inverse::elastography::{ShearWaveInversion, ShearWaveInversionConfig};
use leto::Array3;
use std::io::Write;
use std::time::Instant;

/// Clinical liver fibrosis assessment using SWE
fn main() -> KwaversResult<()> {
    let _ = writeln!(
        std::io::stdout().lock(),
        "🫀 Shear Wave Elastography: Liver Fibrosis Assessment"
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "=================================================="
    );

    let start_time = Instant::now();

    // Setup clinical simulation parameters
    let grid = create_clinical_grid()?;
    let medium = create_liver_phantom(&grid)?;
    let swe_config = create_swe_parameters()?;

    let _ = writeln!(std::io::stdout().lock(), "📊 Simulation Setup:");
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Grid: {} × {} × {} ({} mm³)",
        grid.nx,
        grid.ny,
        grid.nz,
        (grid.nx as f64 * grid.dx * 1000.0) as usize
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Tissue: Homogeneous synthetic liver model"
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "   ARFI Push: {:.1} MHz, {:.0} μs, {:.0} W/cm²",
        swe_config.frequency / 1e6,
        swe_config.duration * 1e6,
        swe_config.intensity / 1e4
    );

    // Generate shear wave using ARFI
    let _ = writeln!(std::io::stdout().lock(), "\n🔊 Generating Shear Wave...");
    let push_location = [0.025, 0.025, 0.015]; // 25mm lateral, 15mm depth
    let mut arfi = AcousticRadiationForce::new(&grid, &medium)?;
    arfi.set_parameters(PushPulseParameters::new(
        swe_config.frequency,
        swe_config.duration,
        swe_config.intensity,
        push_location[2],
        2.0,
    )?);
    let body_force = arfi.push_pulse_body_force(push_location)?;
    let elastic_solver = ElasticWaveSolver::new(&grid, &medium, ElasticWaveConfig::default())?;
    let displacement_history =
        elastic_solver.propagate_waves_with_body_force_only_override(Some(&body_force))?;
    let displacement_field = displacement_history
        .last()
        .ok_or_else(|| {
            KwaversError::InvalidInput("Elastic displacement history is empty".to_string())
        })?
        .uz
        .clone();

    let _ = writeln!(
        std::io::stdout().lock(),
        "   ✓ ARFI push applied at [{:.1}, {:.1}, {:.1}] mm",
        push_location[0] * 1000.0,
        push_location[1] * 1000.0,
        push_location[2] * 1000.0
    );

    // Track shear wave propagation (ultrafast imaging simulation)
    let _ = writeln!(
        std::io::stdout().lock(),
        "\n📹 Tracking Shear Wave Propagation..."
    );
    let tracked_displacement = track_shear_wave_propagation(
        &displacement_field,
        &grid,
        &medium,
        swe_config.tracking_frames,
        swe_config.frame_rate,
    )?;

    assert_eq!(
        tracked_displacement.len(),
        swe_config.tracking_frames,
        "the tracked history must hold every configured frame"
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "   ✓ Tracked {} frames at {:.0} fps (dt = {:.1} μs)",
        tracked_displacement.len(),
        swe_config.frame_rate,
        tracked_displacement.dt * 1e6
    );
    let (min_disp, max_disp) = tracked_displacement.magnitude_range();
    let _ = writeln!(
        std::io::stdout().lock(),
        "   ✓ Displacement range over history: {:.3} - {:.3} μm",
        min_disp * 1e6,
        max_disp * 1e6
    );

    // Debug: check initial displacement
    let initial_min = displacement_field
        .iter()
        .fold(f64::INFINITY, |a: f64, &b| a.min(b));
    let initial_max = displacement_field
        .iter()
        .fold(f64::NEG_INFINITY, |a: f64, &b| a.max(b));
    let _ = writeln!(
        std::io::stdout().lock(),
        "   ✓ Initial displacement range: {:.3} - {:.3} μm",
        initial_min * 1e6,
        initial_max * 1e6
    );

    // Reconstruct elasticity map
    let _ = writeln!(
        std::io::stdout().lock(),
        "\n🧮 Reconstructing Elasticity Map..."
    );
    let config = ShearWaveInversionConfig::new(InversionMethod::TimeOfFlight);
    let inversion = ShearWaveInversion::new(config);
    // The time-of-flight inversion consumes a single snapshot: use the final
    // tracked frame, when the shear wave has traversed the region of interest.
    let final_frame = tracked_displacement
        .frames
        .last()
        .ok_or_else(|| KwaversError::InvalidInput("tracked history holds no frames".to_string()))?;
    let elasticity_map = inversion.reconstruct(final_frame, &grid)?;

    // The library's Bavu SSI lookup uses the median of valid ROI values.
    // The example uses the reconstructed map as its illustrative ROI.
    let _ = writeln!(std::io::stdout().lock(), "\nStiffness reference lookup:");
    if let Some(staging) = stage_youngs_modulus_map(&elasticity_map.youngs_modulus) {
        let _ = writeln!(
            std::io::stdout().lock(),
            "   Median Young's modulus: {:.2} kPa (IQR: {:.2} kPa)",
            3.0 * staging.median_kpa,
            3.0 * staging.iqr_kpa
        );
        let _ = writeln!(
            std::io::stdout().lock(),
            "   Preliminary Bavu SSI stage group: {:?}; heterogeneous ROI: {}",
            staging.category,
            staging.heterogeneous
        );
    } else {
        let _ = writeln!(
            std::io::stdout().lock(),
            "   Unclassified: no valid positive stiffness measurements"
        );
    }
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Study-specific reference thresholds; not a clinical diagnosis or confidence estimate."
    );

    let elapsed = start_time.elapsed();
    let _ = writeln!(
        std::io::stdout().lock(),
        "\n⏱️  Total simulation time: {:.2} seconds",
        elapsed.as_secs_f64()
    );

    let _ = writeln!(
        std::io::stdout().lock(),
        "\n🎉 SWE liver assessment completed successfully!"
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Synthetic demonstration only; no clinical or phantom validation claimed"
    );

    Ok(())
}

/// Create clinical grid for liver imaging (typical SWE dimensions)
fn create_clinical_grid() -> KwaversResult<Grid> {
    // Clinical SWE typically uses 40-60 mm lateral field of view
    // with 20-40 mm depth for liver imaging
    let nx = 200; // 50 mm lateral (0.25 mm/pixel)
    let ny = 200; // 50 mm elevational
    let nz = 160; // 40 mm depth

    let dx = 0.00025; // 0.25 mm resolution (typical for SWE)
    let dy = 0.00025;
    let dz = 0.00025;

    Ok(Grid::new(nx, ny, nz, dx, dy, dz)?)
}

/// Create liver phantom with average fibrosis properties
/// Uses the new liver tissue medium with proper elastic properties
fn create_liver_phantom(grid: &Grid) -> KwaversResult<HomogeneousMedium> {
    // Select a synthetic stiffness preset, not a clinical stage label.
    let fibrosis_stage = 2; // F2: Moderate fibrosis

    Ok(HomogeneousMedium::liver_tissue(fibrosis_stage, grid))
}

/// Create SWE acquisition parameters based on clinical protocols
fn create_swe_parameters() -> KwaversResult<SWESimulationConfig> {
    Ok(SWESimulationConfig {
        // ARFI push parameters (Supersonic Imagine Aixplorer protocol)
        frequency: 4.5e6,  // 4.5 MHz push frequency
        duration: 67e-6,   // 67 μs push duration
        intensity: 1500e4, // 1500 W/cm² acoustic intensity

        // Tracking parameters
        tracking_frequency: 8e6, // 8 MHz imaging frequency
        frame_rate: 10000.0,     // 10 kHz frame rate
        tracking_frames: 100,    // Track for 10 ms

        // Reconstruction parameters
        min_depth: 0.005,       // 5 mm minimum depth
        max_depth: 0.035,       // 35 mm maximum depth
        roi_size: [0.02, 0.02], // 20×20 mm ROI
    })
}

/// Simulate ultrafast displacement tracking
///
/// Returns the full tracked frame history: one field per frame at the
/// configured frame rate, starting from the push displacement.
fn track_shear_wave_propagation(
    displacement_field: &Array3<f64>,
    grid: &Grid,
    _medium: &HomogeneousMedium,
    n_frames: usize,
    frame_rate: f64,
) -> KwaversResult<kwavers_physics::acoustics::imaging::modalities::elastography::displacement::TrackedDisplacement>
{
    let estimator = DisplacementEstimator::new(grid);
    let tracked = estimator.track_history(displacement_field, n_frames, frame_rate)?;
    Ok(tracked)
}

/// The map contains Young's modulus E in Pa. The shared ROI classifier takes
/// shear modulus μ in kPa, using E ≈ 3μ for nearly incompressible tissue.
fn stage_youngs_modulus_map(youngs_pa: &Array3<f64>) -> Option<RoiStaging<FibrosisStage>> {
    let shear_kpa: Vec<_> = youngs_pa.iter().map(|&value| value / 3000.0).collect();
    classify_liver_roi(&shear_kpa)
}

// Supporting data structures

#[derive(Debug)]
struct SWESimulationConfig {
    frequency: f64,
    duration: f64,
    intensity: f64,
    #[allow(dead_code)]
    tracking_frequency: f64,
    frame_rate: f64,
    tracking_frames: usize,
    #[allow(dead_code)]
    min_depth: f64,
    #[allow(dead_code)]
    max_depth: f64,
    #[allow(dead_code)]
    roi_size: [f64; 2],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_uses_shared_bavu_stage_groups_and_median() {
        for (e_pa, expected) in [
            (6000.0, FibrosisStage::F0F1),
            (9500.0, FibrosisStage::F2),
            (12000.0, FibrosisStage::F3),
            (14000.0, FibrosisStage::F4),
            (20000.0, FibrosisStage::F4),
        ] {
            let map = Array3::from_elem([1, 1, 1], e_pa);
            assert_eq!(stage_youngs_modulus_map(&map).unwrap().category, expected);
        }
        // Median 9.5 kPa is F2, while the mean exceeds the F4 threshold.
        let map = Array3::from_shape_vec([3, 1, 1], vec![9000.0, 9500.0, 60000.0]).unwrap();
        let result = stage_youngs_modulus_map(&map).unwrap();
        assert_eq!(result.category, FibrosisStage::F2);
        assert!((3.0 * result.median_kpa - 9.5).abs() < 1e-12);
        assert!(result.heterogeneous);
    }

    #[test]
    fn example_rejects_missing_stiffness_data() {
        let map = Array3::from_shape_vec([3, 1, 1], vec![f64::NAN, 0.0, -1.0]).unwrap();
        assert!(stage_youngs_modulus_map(&map).is_none());
    }
}
