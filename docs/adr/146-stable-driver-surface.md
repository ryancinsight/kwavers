# ADR 146: Qualify the Driver API independently of the simulation facade

- Status: Proposed
- Date: 2026-11-22
- Class: [major]

## Context

The published 5.0.0 facade, 5.1.0 Physics and Solver, 6.x layers and 7.x GPU crate have independent major versions. The published Driver baseline is 0.5.0; the manifest's 0.5.1 value is an internal candidate, not a published contract. Its default feature is `io`; its optional `kwavers` feature selects the Transducer 6.x dependency. The current Electra board and network requirements resolve to 0.9.4 at Git revision `b17666d830a6e36337ff692e75d5f791e130ac29`. [ADR 138](138-release-scope-4-0.md) scopes an earlier simulation release. The [Driver architecture](../../crates/kwavers-driver/docs/ARCHITECTURE.md) and its crate checklist govern its implementation.

## Proposed decision

Select Driver's first stable surface from its current Rust exports, public error contracts, documented file formats and feature combinations. Inventory each surface against a real external caller or documented use. The manifest's 0.5.1 value identifies an internal candidate only; publication remains blocked by the E0119 provider-type witness and three major compatibility findings against the published 0.5.0 contract. Preserve the published 0.5.0 archive as the external baseline, and compare each changed package against its own baseline. If those findings remain after the 0.5.1 qualification matrix, carry the break as a tracked 0.6.0 migration handoff rather than publishing 0.5.1.

## Alternatives and verification

A workspace-wide 1.0 stamp would move released public packages backward. Counting the facade's version alone would leave Driver's compatibility promises unspecified. Verify a fresh caller of the normalized Driver archive with default features off, default I/O, the Transducer feature, and both features together. Check documented outputs and errors, archive contents and the locked provider identity. The qualification oracle is the four-cell `scripts/tests/driver_consumer/replay.py` matrix against published 0.5.0 and the exact candidate, plus the API compatibility gate; all cells must pass and the E0119/major findings must be absent before publication. If the findings persist, migrate the affected caller against the 0.6.0 candidate and repeat that same matrix. Obtain the Driver owner's scope approval before any stable publication.
