# Example: SWE Liver Fibrosis

**Crate**: `kwavers`  
**Run**: `cargo run -p kwavers --example swe_liver_fibrosis`  
**Source**: [`crates/kwavers/examples/swe_liver_fibrosis.rs`](../../../crates/kwavers/examples/swe_liver_fibrosis.rs)

## What This Example Demonstrates

This synthetic example illustrates a shear-wave elastography stiffness workflow; it is not clinical or phantom validation. It builds ARFI push parameters, simulates viscoelastic shear-wave propagation, tracks displacement, reconstructs elasticity, and maps the result onto a fibrosis staging interpretation.

| Component | API | Value |
|---|---|---|
| Push pulse | `PushPulseParameters::new` | Uses a 4.5 MHz, 67 μs acoustic radiation-force excitation |
| Wave solver | `ElasticWaveSolver` | Propagates the induced shear wave through the liver model |
| Inversion | `ShearWaveInversionConfig::new(InversionMethod::TimeOfFlight)` | Reconstructs an elasticity map from the tracked displacements |

## Key Code Snippet

```rust,ignore
let swe_config = create_swe_parameters()?;

println!("📊 Simulation Setup:");
println!(
    "   Grid: {} × {} × {} ({} mm³)",
    grid.nx,
    grid.ny,
    grid.nz,
    (grid.nx as f64 * grid.dx * 1000.0) as usize
);
```

## Expected Output (if applicable)

The console prints simulation setup details, median Young's modulus and IQR, and a preliminary Bavu SSI stage group or an unclassified result when no valid measurement remains. It calls the shared `classify_liver_roi` after converting E in Pa to μ in kPa using E ≈ 3μ. No invented confidence percentage or F4+ tier is reported.

The Bavu et al. (2011) study-specific Young's modulus boundaries are 9.12, 10.08 and 13.30 kPa (F2, F3 and F4; F0/F1 combined). DOI: 10.1016/j.ultrasmedbio.2011.05.016. These are not universal diagnostic cut-offs.

## Book Chapter

[← Elastography: Imaging Tissue Mechanical Properties](../elastography.md)
