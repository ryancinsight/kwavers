# Example: Photoacoustic Blood Oxygenation

**Crate**: `kwavers`  
**Run**: `cargo run -p kwavers --example photoacoustic_blood_oxygenation`  
**Source**: [`crates/kwavers/examples/photoacoustic_blood_oxygenation.rs`](../../../crates/kwavers/examples/photoacoustic_blood_oxygenation.rs)

## What This Example Demonstrates

The phantom assigns hemoglobin concentrations and computes absorption maps in m⁻¹. The unmixing solver uses these maps directly. The example reports the diffusion solution separately, so the comparison tests synthetic concentration recovery only.

| Component | API | Value |
|---|---|---|
| Wavelength set | `wavelengths = vec![532.0, 700.0, 800.0, 850.0]` | Samples the visible band and both sides of the near-infrared crossover |
| Optical solver | `DiffusionSolverConfig` + `DiffusionSolver` | Reports a separate fluence calculation |
| Unmixing | `estimate_oxygenation` + `SpectralUnmixingConfig` | Separates HbO₂/Hb and computes blood oxygen saturation |

## Key Code Snippet

```rust,ignore
let wavelengths = vec![
    532.0, // Green (Nd:YAG doubled) - strong Hb absorption
    700.0, // Red, deoxy-dominant
    800.0, // Near the NIR crossover
    850.0, // NIR, oxy-dominant
];
println!("Wavelengths: {:?} nm", wavelengths);

// Computational grid (5mm × 5mm × 5mm at 0.2mm resolution)
let grid = Grid::new(25, 25, 25, 0.2e-3, 0.2e-3, 0.2e-3)?;
```

## Expected Output (if applicable)

The console prints the selected wavelengths, phase-by-phase timing, and oxygenation estimates that can be compared with the synthetic ground truth.

## Book Chapter

[← Photoacoustic Imaging](../photoacoustics.md)
