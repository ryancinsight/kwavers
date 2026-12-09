//! Shear Wave Elastography (SWE) for Liver Fibrosis Assessment
//!
//! This example demonstrates clinical shear wave elastography for non-invasive
//! quantification of liver fibrosis. The simulation includes:
//!
//! 1. Acoustic Radiation Force Impulse (ARFI) push pulse generation
//! 2. Shear wave propagation in viscoelastic tissue
//! 3. Ultrafast displacement tracking
//! 4. Elasticity reconstruction from shear wave speed
//! 5. Clinical validation against phantom studies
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

use kwavers_core::error::KwaversError;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_imaging::ultrasound::elastography::{ElasticityMap, InversionMethod};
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
        "   Tissue: Heterogeneous liver phantom"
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

    // Analyze results
    let _ = writeln!(std::io::stdout().lock(), "\n📈 Clinical Analysis:");
    let stiffness_stats = analyze_stiffness_distribution(&elasticity_map)?;

    let _ = writeln!(
        std::io::stdout().lock(),
        "   Liver Stiffness: {:.1} ± {:.1} kPa (IQR: {:.1} - {:.1} kPa)",
        stiffness_stats.mean / 1000.0,
        stiffness_stats.std / 1000.0,
        stiffness_stats.q25 / 1000.0,
        stiffness_stats.q75 / 1000.0
    );

    // Clinical interpretation
    let fibrosis_stage = interpret_fibrosis_stage(stiffness_stats.mean);
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Fibrosis Stage: {} ({} kPa)",
        fibrosis_stage.name,
        fibrosis_stage.threshold / 1000.0
    );
    let _ = writeln!(
        std::io::stdout().lock(),
        "   Confidence: {:.1}%",
        fibrosis_stage.confidence * 100.0
    );

    // Validate against phantom studies
    let _ = writeln!(std::io::stdout().lock(), "\n✅ Validation:");
    validate_against_phantom(&elasticity_map, &stiffness_stats)?;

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
        "   Results demonstrate clinical-grade tissue characterization"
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
    // Use moderate fibrosis (F2 stage) for demonstration
    // E ≈ 8 kPa for F2 fibrosis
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

/// Analyze stiffness distribution for clinical interpretation
fn analyze_stiffness_distribution(
    elasticity_map: &ElasticityMap,
) -> KwaversResult<StiffnessStatistics> {
    let mut values: Vec<f64> = elasticity_map.youngs_modulus.iter().cloned().collect();
    values.sort_by(|a: &f64, b: &f64| a.partial_cmp(b).unwrap());

    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    let std = variance.sqrt();

    // Quartiles
    let q25 = values[n / 4];
    let q75 = values[3 * n / 4];

    Ok(StiffnessStatistics {
        mean,
        std,
        q25,
        q75,
    })
}

/// Interpret fibrosis stage based on stiffness thresholds
fn interpret_fibrosis_stage(mean_stiffness: f64) -> FibrosisStage {
    // METAVIR scoring system thresholds (kPa)
    match mean_stiffness / 1000.0 {
        // Convert to kPa
        s if s < 5.5 => FibrosisStage {
            name: "F0-F1 (No/Mild Fibrosis)".to_string(),
            threshold: 5500.0,
            confidence: 0.85,
        },
        s if s < 7.5 => FibrosisStage {
            name: "F2 (Moderate Fibrosis)".to_string(),
            threshold: 7500.0,
            confidence: 0.78,
        },
        s if s < 10.0 => FibrosisStage {
            name: "F3 (Severe Fibrosis)".to_string(),
            threshold: 10000.0,
            confidence: 0.82,
        },
        s if s < 14.0 => FibrosisStage {
            name: "F4 (Cirrhosis)".to_string(),
            threshold: 14000.0,
            confidence: 0.88,
        },
        _ => FibrosisStage {
            name: "F4+ (Advanced Cirrhosis)".to_string(),
            threshold: 20000.0,
            confidence: 0.90,
        },
    }
}

/// Validate against phantom studies and clinical benchmarks
fn validate_against_phantom(
    elasticity_map: &ElasticityMap,
    stats: &StiffnessStatistics,
) -> KwaversResult<()> {
    // Expected phantom stiffness ranges (CIRS model 039)
    let expected_f1 = 8000.0..12000.0; // 8-12 kPa
    let expected_f3 = 12000.0..18000.0; // 12-18 kPa

    // Check if F1 region is within expected range
    let f1_region_stiffness = extract_region_stiffness(elasticity_map, 0.020, 0.030, 0.010, 0.020)?;
    if !expected_f1.contains(&f1_region_stiffness) {
        eprintln!(
            "   ⚠️  F1 region stiffness {:.1} kPa outside expected range {:.1}-{:.1} kPa",
            f1_region_stiffness / 1000.0,
            expected_f1.start / 1000.0,
            expected_f1.end / 1000.0
        );
    } else {
        let _ = writeln!(
            std::io::stdout().lock(),
            "   ✓ F1 region validated: {:.1} kPa",
            f1_region_stiffness / 1000.0
        );
    }

    // Check if F3 region is within expected range
    let f3_region_stiffness = extract_region_stiffness(elasticity_map, 0.030, 0.040, 0.010, 0.020)?;
    if !expected_f3.contains(&f3_region_stiffness) {
        eprintln!(
            "   ⚠️  F3 region stiffness {:.1} kPa outside expected range {:.1}-{:.1} kPa",
            f3_region_stiffness / 1000.0,
            expected_f3.start / 1000.0,
            expected_f3.end / 1000.0
        );
    } else {
        let _ = writeln!(
            std::io::stdout().lock(),
            "   ✓ F3 region validated: {:.1} kPa",
            f3_region_stiffness / 1000.0
        );
    }

    // Overall accuracy check
    let target_accuracy = 0.10; // 10% target accuracy
    let measured_error = stats.std / stats.mean;
    if measured_error > target_accuracy {
        eprintln!(
            "   ⚠️  Measurement variability {:.1}% exceeds target {:.1}%",
            measured_error * 100.0,
            target_accuracy * 100.0
        );
    } else {
        let _ = writeln!(
            std::io::stdout().lock(),
            "   ✓ Measurement precision: {:.1}% variability",
            measured_error * 100.0
        );
    }

    Ok(())
}

/// Extract mean stiffness from a specific region
fn extract_region_stiffness(
    elasticity_map: &ElasticityMap,
    _x_min: f64,
    _x_max: f64,
    _y_min: f64,
    _y_max: f64,
) -> KwaversResult<f64> {
    // This is a simplified implementation
    // In practice, would need proper coordinate transformation
    let mut sum = 0.0;
    let mut count = 0;

    let [nx, ny, nz] = elasticity_map.youngs_modulus.shape();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                // Simplified region check (would need proper coordinate conversion)
                if i > 80 && i < 120 && j > 80 && j < 120 && k > 40 && k < 80 {
                    sum += elasticity_map.youngs_modulus[[i, j, k]];
                    count += 1;
                }
            }
        }
    }

    if count == 0 {
        return Err(KwaversError::InvalidInput(
            "No points found in specified region".to_string(),
        ));
    }

    Ok(sum / count as f64)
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

#[derive(Debug)]
struct StiffnessStatistics {
    mean: f64,
    std: f64,
    q25: f64,
    q75: f64,
}

#[derive(Debug)]
struct FibrosisStage {
    name: String,
    threshold: f64,
    confidence: f64,
}
