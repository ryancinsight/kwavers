# kwavers physics specification layer

A small Lean + Mathlib project holding one **ℝ-valued model per
physics law** in kwavers-physics, each carrying the identity/bounds
theorems the code embodies, an explicit **assumption register**
(what the theorems need), and a **non-theorem register**
(properties that are false as coded, recorded so nobody re-claims
them).

Design authority: the feasibility spike,
`~/workspace/kwavers-work/lean-spike/FEASIBILITY.md` (2026-11-22).
This project follows its recommendation exactly.

## Why no Aeneas / Charon

Aeneas has **no floating-point model**: every `f64` operation and
transcendental in the physics kernels would become a hand-written
trusted axiom, so "proofs" through Aeneas would assume precisely
the numerics they claim to validate. The feasible architecture —
the one the published `f64`-heavy Aeneas users converged on — is:

1. the mathematics over ℝ, proved in hand-written Lean/Mathlib
   models (this project);
2. the `f64` code **measured** against the ℝ theorems on
   conformance grids (theorem-first grid tests in the Rust suite).

## Division of labour

> **The spec layer validates that the code says what the
> mathematics says. The replica benchmark (Builds 14–22) validates
> that the mathematics says what the experiments say.**
> The programme needs both, and they are not substitutes.

A proved identity about the Louisnard–Gomez law says nothing about
whether the law describes bubbles; a benchmark pass says nothing
about whether the code implements the law it claims to. This layer
attacks the first half — the half where the programme's worst bugs
have actually lived (wrong-argument/specification errors of the
KW-PHYS-002/003 kind are forced into theorem hypotheses, where they
cannot be silently violated; identity drift in a replacement law,
KW-PHYS-001 kind, becomes a theorem rather than a comment).

## Layout

```
specs/
  lean-toolchain            leanprover/lean4:v4.36.0 (pinned)
  lakefile.lean             Mathlib @ v4.36.0 (pinned, Aeneas's pins)
  KwaversSpecs.lean         root module
  KwaversSpecs/
    CloudAttenuation/
      Shielding.lean        target #1: shielding-factor bounds
    Guards/
      RegimeGuards.lean     target #2: checked-variant guard soundness
    Growth/
      EllerFlynn.lean       target #3: Eller–Flynn sign/split identities
  STATUS.md                 per-theorem status + spec→source mapping
```

Future targets (spike ranking #4–#6) get their own per-law files
alongside these: Bader round-trip/derivative identities,
the Kreider→Epstein–Plesset flagship, thresholds warm-up lemmas.

## Status

**Nothing in this project has been compiled.** Every file is
authored against Lean/Mathlib v4.36.0 and is *uncompiled —
verification pending a Mac/CI build*. Per-theorem status
(authored / proof-sketched / statement-only) is in STATUS.md.
Do not cite any theorem here as machine-verified until `lake build`
has passed and STATUS.md says so.

## Building (Ryan's Mac or CI — NOT the kwavers VM)

This VM **cannot compile Lean at all**: its file-write guard
silently zeroes file-content writes made by Lean binaries, so no
`.olean` can ever be produced here (spike FEASIBILITY.md §3.2,
blocker 5). Do not attempt to install a toolchain on the VM to
"just try it" — the failure is silent and the outputs are empty.

On a stock macOS/Linux machine (the Mac checkout lives beside
this directory's parent):

```sh
# one-time: install elan (https://elan.lean-lang.org), which reads
# lean-toolchain and provisions Lean v4.36.0 automatically
cd specs
lake exe cache get   # fetch the prebuilt Mathlib cache for v4.36.0
lake build
```

Expected first-build iteration: a few Mathlib lemma names may need
adjusting to their exact v4.36.0 forms (the spike flagged
`inv_lt_one_iff₀` in Shielding.lean). That is normal and should
take minutes; record any name changes in STATUS.md when made.

CI alternative: any stock runner with elan — the project needs
only Lean + the Mathlib cache (no OCaml, no Charon, no nightly
Rust).

## Conformance relationship

Each spec file's header names the Rust source it specifies (file,
functions, constants); STATUS.md carries the full mapping table.
The intended loop, per the spike:

1. theorem first — the spec states the mathematics;
2. a Rust grid test evaluates the `f64` code against the ℝ
   statement at the theorem's own sample points;
3. a failing grid is a bug in one of them — and the programme's
   history says it will sometimes be the code.

Guard specs (target #2) are the closest to the metal: the Rust
guard bodies are boolean/range logic whose ℝ transcription is
line-for-line, so keep guards written *from* the proved spec, not
merely checked against it.
