# Triplet-pulse reconstruction parity

The required test `manufactured_phase_cycling_and_coherent_das_match` runs in
the `kwavers-analysis` library suite. It synthesizes four radiofrequency
records from integer-bin harmonics with known phase and aperture gains.
The production phase combination and coherent delay-and-sum reconstruction
must agree with the closed-form focal amplitudes at 16-bit image precision.
It also verifies the distinct focal value caused by a duplicated phase.
Alternating receiver polarity makes taking the envelope before summation fail.

```sh
cargo nextest run --locked -p kwavers-analysis --lib -E 'test(manufactured_phase_cycling_and_coherent_das_match)'
```

## Historical coverage

[The retired test](https://github.com/ryancinsight/kwavers/pull/1119) compared
legacy envelope-before-sum reconstruction against 42 contrast values produced
by the original Python Stage 2 analysis. It covered full-band and 1.5f₀
filtering, three bubble radii, a tissue-only reference, and legacy region
statistics. It required 16 original NumPy channel records. The acquisition,
reference source and approved digest are unavailable. The manufactured test
exercises the coherent reconstruction and its phase algebra. It provides
neither byte-level agreement with the original acquisition nor calibration
against measured experimental contrast.
