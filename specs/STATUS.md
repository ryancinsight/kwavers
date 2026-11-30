# Spec layer status

**Overall: AUTHORED, UNCOMPILED — verification pending Mac/CI build.**
No theorem in this project is machine-verified. Statuses used below:

- **authored** — definitional (`rfl`) or complete as written;
- **proof-sketched** — a complete tactic proof is written, but it has
  never been run through the Lean kernel;
- **statement-only** — the theorem statement is fixed; the proof is
  a `sorry` placeholder deferred to the first compiled pass.

Build command (Mac/CI): `cd specs && lake exe cache get && lake build`
— see README.md. The kwavers VM cannot build Lean (write guard).

## Per-target status

### Target #1 — Shielding-factor bounds
File: `KwaversSpecs/CloudAttenuation/Shielding.lean`
(ported from the spike pilot `lean-spike/pilot/leanproof/ShieldingProof.lean`)

| Item | Status |
|---|---|
| `S` (spec def) | authored — **aligned to the branchless code form 2026-11-28** (x ≤ 0 → 1, else (1 − e^(−x))/x; no Taylor middle branch) |
| `S_of_nonpos` | authored (pilot) |
| `main_branch_le_one` | proof-sketched (pilot proof) |
| `main_branch_pos` | proof-sketched (pilot proof; `inv_lt_one_iff₀` form may need adjusting to v4.36.0) |
| `shielding_bounds` (headline: 0 < S ≤ 1 for m, α, L > 0) | proof-sketched (pilot proof; re-derived against the branchless `S` 2026-11-28 — the branch case split is gone) |
| `taylor_branch_bounds` | **deleted 2026-11-28** — it served only the pre-fix Taylor branch |
| `coded_S_not_antitone` (NT1) | **retired-by-fix** (2026-11-27); **statement deleted 2026-11-28** with the spec-def alignment |

Non-theorem register: NT1 — `Antitone S` was **false for the
pre-fix code** (Taylor branch undershot the closed form by
x²/6 ≈ 1.7e-13 at the x = 1e-6 seam; S jumped up crossing the
seam). NT2 — antitonicity of the *idealised* (branchless)
function is not stated or proved here; with the 2026-11-28
alignment, NT2 is now a question about `S` itself.
**NT1 RETIRED-BY-FIX (2026-11-27, physics review §5):** the coded
`shielding_factor_coherent` is now the branchless `-(-x).exp_m1()/x`
(no Taylor branch, no seam; ≤ 1 ulp vs a 50-digit reference, seam
scan max upward step 0.0), so the registered non-monotonicity no
longer exists in the code and the `coded_S_not_antitone` statement
was withdrawn. **Spec alignment followed on 2026-11-28**
(improvement pass): `S` is now the branchless form and the
withdrawn statement and the Taylor-branch theorem are deleted.
Still UNCOMPILED — the alignment changes no verification claim.

### Target #2 — Regime-guard soundness
File: `KwaversSpecs/Guards/RegimeGuards.lean`

| Item | Status |
|---|---|
| `checked_some_iff_of_rel` (generic agreement lemma) | proof-sketched |
| `LG.accepts` / `LG.sound` / `LG.reject_frequency` / `LG.reject_radius` / `LG.checked_some_iff` | proof-sketched |
| `Bader.accepts` / `Bader.sound` / `Bader.reject_cycles` / `Bader.checked_some_iff` | proof-sketched |
| `Growth.accepts` / `Growth.sound` / `Growth.reject_ratio` / `Growth.reject_P0` / `Growth.checked_some_iff` | proof-sketched |
| `Growth.accepts_of_negative_Pac` (NT4, as a spec theorem) | proof-sketched |

Audit observations recorded in the file (from reading the guard
bodies 2026-11-27; f64-layer facts, to be confirmed by conformance
grids — not ℝ theorems):
- **NT1 (LG NaN radius):** `louisnard_gomez_growth_rate_checked`
  does not reject a NaN equilibrium radius — the radius flag is
  `radius >= MAX` and the degenerate check is `R0 <= 0.0`, both
  false for NaN (the frequency/pressure flags use `.contains()`,
  which does reject NaN).
- **NT2 (growth-guard NaN):** `rectified_diffusion_rate_checked`
  accepts NaN P0 (and NaN Pac with P0 > 0) — both of its tests are
  false for NaN.
- **NT3:** the Bader guard is NaN-tight (`.contains()` on |pnp|).
- **NT5 (LG doc/body mismatch):** the checked function's doc
  comment lists non-positive D, C0, T, p0 as rejected; the body as
  read contains no such rejects. The spec models the body.

### Target #3 — Eller–Flynn sign/split identities
File: `KwaversSpecs/Growth/EllerFlynn.lean`

| Item | Status |
|---|---|
| `CycleAverages`, `Terms`, `baseFlux`, `termsOf`, `rectifiedDiffusionTerms`, `c1` (model defs) | authored |
| `termsOf_net`, `termsOf_growth`, `termsOf_dissolution` | authored (`rfl`) |
| `terms_degenerate`, `terms_nondegenerate` | proof-sketched |
| `base_nonneg`, `laplace_pos` | proof-sketched |
| `dissolution_nonpos`, `dissolution_neg` | proof-sketched |
| `growth/dissolution/net_linear_C`, `…_linear_D` (6 theorems) | proof-sketched |
| `growth_factor` (exact ε-factorisation, via TE2) | proof-sketched (`field_simp` + `ring`) |
| `growth_zero_of_epsilon_zero` | proof-sketched |
| `growth_zero_of_Pac_zero` (via RF1) | proof-sketched |
| `net_eq_dissolution_of_epsilon_zero` (f = 0 corollary, via RF2) | proof-sketched |

Non-theorem register (code-reading refinements of the spike's
target wording):
- **NT1:** "growth = 0 ⇔ P_ac = 0" is false as a biconditional —
  `growth_factor` shows growth also vanishes when (3 + 4k) = c1 at
  ε ≠ 0, or when the base flux is 0. Forward direction only.
- **NT2:** "growth ∝ P_ac²" is not exact — exactly quadratic only
  to leading order in ε²; the exact statement is `growth_factor`
  with RF1 (ε the sole P_ac-dependent quantity, exactly linear).
- **NT3/NT4:** growth ≥ 0 and any definite sign for net are not
  claimed (sign of growth is the sign of (3 + 4k) − c1; net's sign
  is the threshold physics itself).

## Spec → source mapping

| Spec file | Rust source specified | Functions / constants |
|---|---|---|
| `KwaversSpecs/CloudAttenuation/Shielding.lean` | `crates/kwavers-physics/src/acoustics/bubble_dynamics/cloud_attenuation.rs` (KW-PHYS-006) | `shielding_factor_coherent` (x = m·α·L; spec mirrors the code: x ≤ 0 → 1, else (1 − e^(−x))/x — the code is branchless `-expm1(-x)/x` since the 2026-11-27 fix; spec def aligned 2026-11-28) |
| `KwaversSpecs/Guards/RegimeGuards.lean` (§LG) | `crates/kwavers-physics/src/acoustics/mechanics/cavitation/core/louisnard_gomez.rs` (KW-PHYS-014) | `louisnard_gomez_regime`, `louisnard_gomez_growth_rate_checked`; `LOUISNARD_GOMEZ_MIN_FREQUENCY_HZ` = 20_000, `MAX_FREQUENCY_HZ` = 100_000, `MIN_PRESSURE_PA` = 100_000, `MAX_PRESSURE_PA` = 500_000, `MAX_RADIUS_M` = 15e-6 |
| `KwaversSpecs/Guards/RegimeGuards.lean` (§Bader) | `…/core/bader_influx.rs` (KW-PHYS-015) | `bader_expansion_influx_checked` (test on \|pnp\|); `BADER_INFLUX_MIN_PRESSURE_PA` = 14.5e6, `MAX_PRESSURE_PA` = 40.0e6, `MAX_CYCLES` = 5 |
| `KwaversSpecs/Guards/RegimeGuards.lean` (§Growth) | `…/core/growth.rs` (KW-PHYS-001) | `rectified_diffusion_rate_checked`; `RECTIFIED_DIFFUSION_MAX_PRESSURE_RATIO` = 3.0 |
| `KwaversSpecs/Growth/EllerFlynn.lean` | `…/core/growth.rs` (KW-PHYS-001) | `rectified_diffusion_terms`, `rectified_diffusion_rate`, `cycle_transport` (TE1–TE3), `oscillation_response` (RF1, RF2), `thermal_phi` (opaque), struct `RectifiedDiffusionTerms`, `SURFACE_TENSION` (= `SURFACE_TENSION_WATER`, kwavers_core::constants::cavitation) |

## Next steps

1. First build on the Mac: `lake exe cache get && lake build`;
   fix lemma-name drift (expected: minutes); update this file.
2. ~~Replace the `sorry` in `coded_S_not_antitone`~~ — superseded
   by NT1's retirement (2026-11-27); the follow-on (replace the
   spec def `S` with the branchless form and delete the withdrawn
   statement) was **done 2026-11-28** in the improvement pass,
   still uncompiled.
3. Theorem-first conformance grids in the Rust suite at each
   theorem's sample points — including the NaN audit cases NT1/NT2.
4. Spike targets #4 (Bader round-trip + derivative), #6 (thresholds
   warm-ups), then #5 (Kreider → Epstein–Plesset flagship).
