# Symphony free-field approximation

Use this fixture to compare **pressure spot dimensions** across steering locations. The effective geometry is fitted. It does not identify the physical array, absolute output or patient exposure.

Reference measurements come from [Sannachi et al., Table 1](https://doi.org/10.1016/j.isci.2026.118505). The 524 kHz model uses 96 modules of 8 × 8 elements with 1.5 mm element spacing. Assumptions include the extension layout in the test, 1.2 mm square faces, uniform normal velocity with geometric phase correction, lossless water at 1480 m/s, and two transverse cuts plus a longitudinal cut parallel to the array-centre-to-target ray. The hydrophone scan basis is uncertain.

Run `python scripts/symphony_reference.py` for the independent NumPy/SciPy calculation. It locates the local pressure maximum near each target and solves the half-height crossings. Run `cargo test --locked -p kwavers-transducer --test symphony -- --nocapture` for the Kwavers Rayleigh calculation at those reference centres. The Rust test checks widths and relative peak level, not independent peak localization. The separate rotated Gaussian tests exercise voxel-grid interpolation and displacement.

## Sensitivity and calibration

For each pitch, average absolute percentage differences across the nine on-axis widths, weighting each width equally. The three on-axis positions select the pitch. Both steered positions are reported separately. All five targets were visible during development.

| Module pitch (mm) | On-axis mean error | Steered mean error | Worst width error |
|---|---:|---:|---:|
| 12 | 6.53% | 12.94% | 36.10% |
| 13 | 6.43% | 9.32% | 21.70% |
| 14 | 11.85% | 13.09% | 33.88% |

The near tie at 12 and 13 mm on axis limits pitch identification. Keep the 14 mm initial model as a regression control. The sweep uses the Python reference. The following 13 mm results use Kwavers with 4 × 4 Gauss nodes per face and 32 samples per half-cut.

| Target (mm) | Kwavers FWHM (mm) | Published FWHM (mm) |
|---|---|---|
| 0, 0, 40 | 1.97 × 1.97 × 6.78 | 2.3 × 2.2 × 7.2 |
| 0, −80, 40 | 2.66 × 3.89 × 9.36 | 2.6 × 3.2 × 11.8 |
| 0, 0, 100 | 3.26 × 3.26 × 17.55 | 3.4 × 3.7 × 18.4 |
| 0, 0, 170 | 5.00 × 5.00 × 41.09 | 5.2 × 5.1 × 40.7 |
| −80, −80, 170 | 5.63 × 6.62 × 58.16 | 6.1 × 6.5 × 57.2 |

The retrospective regression limits are 7% on-axis mean, 10% steered mean and 25% per width. They preserve the observed approximation with rounding and discretization margin. For shallow extreme steering the model overestimates one transverse width by 0.69 mm and underestimates longitudinal width by 2.44 mm. Avoid deriving treatment margins from this case. The −10 dB deep corner level is relative to the 40 mm on-axis peak, so it includes range effects. Original drive weights, face geometry and registered scan axes would enable a stronger comparison.
