# ADR 147: Share dimensioned optical packet transport and migrate Physics consumers

- Status: Accepted
- Date: 2026-11-30
- Class: [arch] [major]

## Decision

Hyperion owns optical photon flight, scattering and Fresnel interfaces. Kwavers supplies SI quantities, launches packet ensembles and scores acoustic-coupled fields. The provider's medium and observer contracts keep source selection, scoring and acoustic chemistry in Kwavers. Standalone laser and LED consumers can exercise the same propagation kernel. Radiation deposition remains in Helios, with its own interaction and dose semantics.

Use Physics 6.0.0 for the transition. A comparison of the pre-extraction main branch with published 5.2.0 already found five incompatible API classes in cavitation. Moving the packet implementation also changes type ownership. Consumers that expose Physics or Solver types move together to a new major of their own release line. Mixing these generations can introduce two distinct Rust types for the same apparent physical state. The opt-in release cohort specifies exactly the packages that move.

## Contracts and verification

The packet provider accepts position and spacing as Aequitas lengths, extinction and absorption as reciprocal lengths, and direction, anisotropy and weight as dimensionless quantities. Optical thickness is the dimensionless product of extinction and path length. The source adapter is the metre-based input boundary. A compile-fail test rejects a reciprocal length used as a position. A matched-index optical slab, a vacuum path, total internal reflection, the Kwavers energy tallies and independent CT-volume replay exercise the physical contract. See the Physics migration guide in the root changelog.
