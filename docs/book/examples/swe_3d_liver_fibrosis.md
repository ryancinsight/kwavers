# Example: 3D Shear Wave Elastography Liver Fibrosis

**Crate**: `kwavers`  
**Run**: `cargo run -p kwavers --example swe_3d_liver_fibrosis`  
**Source**: [`crates/kwavers/examples/swe_3d_liver_fibrosis.rs`](../../../crates/kwavers/examples/swe_3d_liver_fibrosis.rs)

## Overview

Synthetic 3D SWE workflow illustrating stiffness estimation and study-specific reference staging, not clinical validation.

## Clinical Workflow

1. Generate synthetic liver phantom with spatially-varying stiffness (fibrosis grades F0–F4)
2. Simulate multi-directional shear wave propagation (lateral + axial)
3. Extract displacement fields via cross-correlation tracking
4. Estimate the 3D Young's modulus map from nearest-push time of flight (`c_s = distance / arrival`, `E = 3 ρ c_s²`). The shared classifier takes shear modulus `μ = E/3` in kPa; the table keeps E and μ in separate columns
5. Classify the median ROI modulus using preliminary Bavu SSI reference thresholds
6. Output volumetric stiffness map and per-ROI statistics

The example uses
`ElasticWaveSolver::propagate_volumetric_waves_with_body_forces` because its
console report includes the retained history length. Callers that consume only
the wavefront tracker use `track_volumetric_waves_with_body_forces`, which
retains one displacement magnitude per eligible voxel and saved time instead
of all six displacement and velocity fields.

## Fibrosis Grades

| Stage group | Young's modulus E (kPa) | Shear modulus μ (kPa, E ≈ 3μ) |
|---|---:|---:|
| F0/F1 | below 9.12 | below 3.04 |
| F2 | 9.12 to below 10.08 | 3.04 to below 3.36 |
| F3 | 10.08 to below 13.30 | 3.36 to below 13.30/3 |
| F4 | 13.30 or above | 13.30/3 or above |

Bavu et al. (2011), Table 2, DOI 10.1016/j.ultrasmedbio.2011.05.016. These are
preliminary study-specific thresholds; the synthetic phantom presets are not
diagnostic boundaries. The library returns no stage for invalid measurements.

## Part Reference

Part II — Elastography
