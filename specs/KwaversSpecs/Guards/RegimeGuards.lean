/-
  Spec target #2 (spike ranking): regime-guard soundness for the
  checked variants.

  The checked entry points are the programme's safety story —
  extrapolation REFUSED, not silent (the KW-PHYS-002/003 bugs were
  silent-wrong-argument bugs). The guard code is boolean/range logic
  whose ℝ statement below transcribes the Rust line-for-line; the
  theorems are: (soundness) acceptance implies the inputs lie in the
  validated box, and (agreement) the checked result is `some (law)`
  exactly on acceptance. The transcription itself is audited by eye
  against the Rust plus f64 conformance grids — that audit, not the
  (easy) ℝ proof, is where the assurance lives.

  Sources specified:
    · Louisnard–Gomez (KW-PHYS-014):
      crates/kwavers-physics/src/acoustics/mechanics/cavitation/core/
        louisnard_gomez.rs
      `louisnard_gomez_regime`, `louisnard_gomez_growth_rate_checked`;
      constants LOUISNARD_GOMEZ_MIN_FREQUENCY_HZ = 20_000,
      MAX_FREQUENCY_HZ = 100_000, MIN_PRESSURE_PA = 100_000 (1 bar),
      MAX_PRESSURE_PA = 500_000 (5 bar), MAX_RADIUS_M = 15e-6.
    · Bader influx (KW-PHYS-015):
        bader_influx.rs
      `bader_expansion_influx_checked`;
      constants BADER_INFLUX_MIN_PRESSURE_PA = 14.5e6,
      MAX_PRESSURE_PA = 40.0e6, MAX_CYCLES = 5.
    · Eller–Flynn growth guard (KW-PHYS-001):
        growth.rs
      `rectified_diffusion_rate_checked`;
      constant RECTIFIED_DIFFUSION_MAX_PRESSURE_RATIO = 3.0.

  STATUS: authored, UNCOMPILED — verification pending Mac/CI build.
  Proofs are complete tactic scripts as written, but nothing here is
  machine-verified yet; see STATUS.md.

  ASSUMPTION REGISTER
    A1. ℝ has no NaN and no signed zeros; the predicates below are
        the real-valued reading of the Rust conditions. f64-only
        behaviour (NaN, ±0) is conformance-grid territory — see the
        audit observations in the non-theorem register.
    A2. History-shape conditions for Louisnard–Gomez (≥ 2 samples,
        equal lengths) are modelled by two length parameters n, m;
        the sample VALUES are the unchecked law's business, not the
        guard's.

  NON-THEOREM REGISTER / AUDIT OBSERVATIONS (from reading the guard
  bodies on 2026-11-27; to be confirmed by f64 grid tests — these are
  properties of the f64 code, not of the ℝ spec, and are recorded so
  the first conformance pass checks them):
    NT1. Louisnard–Gomez NaN radius: the frequency/pressure flags use
        `RangeInclusive::contains` (false for NaN ⇒ rejected), but
        the radius flag is `radius >= MAX` (false for NaN) and the
        degenerate check is `R0 <= 0.0` (false for NaN). A NaN R0
        with otherwise-valid inputs is therefore NOT rejected by
        `louisnard_gomez_growth_rate_checked` as coded and reaches
        the unchecked law. The spike's "NaN is a free win" remark
        covers the `.contains()` flags only.
    NT2. Growth guard NaN: `rectified_diffusion_rate_checked` with
        P0 = NaN passes both tests (`P0 <= 0.0` false; `NaN > 3.0`
        false) and returns the unchecked rate. Same for Pac = NaN
        with P0 > 0.
    NT3. Bader is NaN-tight: the pressure test is `.contains()` on
        |pnp|, and |NaN| = NaN is outside ⇒ rejected.
    NT4. The growth guard accepts negative acoustic pressures (the
        test is an upper ratio bound only) — proved about the spec
        as `Growth.accepts_of_negative_Pac`. Physical meaningfulness
        of Pac < 0 is out of scope for the guard as coded.
    NT5. Louisnard–Gomez doc/body mismatch: the checked function's
        doc comment lists non-positive D, C0, T, p0 among the
        rejected degeneracies, but the checked body as read contains
        no such rejects — `params` flows straight to the unchecked
        law. The spec below models the BODY, not the doc comment.
-/

import Mathlib

namespace KwaversSpecs.Guards

/-- Generic agreement shape for a checked variant, stated
    relationally: the result is `some law` on acceptance and `none`
    off it. Each guard's `CheckedResult` is this disjunction with its
    own acceptance predicate; this lemma discharges all three. -/
theorem checked_some_iff_of_rel {acc : Prop} {law : ℝ} {res : Option ℝ}
    (h : (acc ∧ res = some law) ∨ (¬ acc ∧ res = none)) :
    res = some law ↔ acc := by
  rcases h with ⟨hacc, rfl⟩ | ⟨hnacc, rfl⟩
  · exact ⟨fun _ => hacc, fun _ => rfl⟩
  · exact ⟨fun hcon => Option.noConfusion hcon,
           fun hacc => absurd hacc hnacc⟩

/-! ## Louisnard–Gomez guard (KW-PHYS-014)

Transcription of `louisnard_gomez_regime` (the four `*_outside_validated`
flags are the Rust struct's fields, verbatim) plus the two degenerate
rejects that precede the regime rejects in
`louisnard_gomez_growth_rate_checked` (R0 ≤ 0; history shape).
Note the radius flag is a `>=` test (R0 = 15 µm is OUTSIDE), while
frequency/pressure use inclusive ranges, and saturation is the
half-open 0 < C* ≤ 1. The unchecked law does not take frequency or
acoustic_pressure at all — they are regime metadata, which is why
`law` appears here as an opaque value. -/

namespace LG

/-- Rust: `!(20_000.0 ..= 100_000.0).contains(&frequency)`. -/
def freqOutside (f : ℝ) : Prop := ¬ (20000 ≤ f ∧ f ≤ 100000)

/-- Rust: `!(100_000.0 ..= 500_000.0).contains(&acoustic_pressure)`. -/
def pressureOutside (p : ℝ) : Prop := ¬ (100000 ≤ p ∧ p ≤ 500000)

/-- Rust: `radius >= LOUISNARD_GOMEZ_MAX_RADIUS_M` (15 µm). -/
def radiusOutside (R0 : ℝ) : Prop := 15e-6 ≤ R0

/-- Rust: `!(saturation_ratio > 0.0 && saturation_ratio <= 1.0)`. -/
def saturationOutside (s : ℝ) : Prop := ¬ (0 < s ∧ s ≤ 1)

/-- Acceptance of `louisnard_gomez_growth_rate_checked`, as a
    predicate: R0 > 0, a history of n = m ≥ 2 samples, and no regime
    flag raised. -/
def accepts (R0 f p s : ℝ) (n m : ℕ) : Prop :=
  0 < R0 ∧ n = m ∧ 2 ≤ n ∧
  ¬ freqOutside f ∧ ¬ pressureOutside p ∧
  ¬ radiusOutside R0 ∧ ¬ saturationOutside s

/-- Soundness: acceptance implies every input lies in the validated
    box (20–100 kHz, 1–5 bar, R0 < 15 µm, 0 < C* ≤ 1, R0 > 0). -/
theorem sound {R0 f p s : ℝ} {n m : ℕ} (h : accepts R0 f p s n m) :
    0 < R0 ∧ 2 ≤ n ∧
    (20000 ≤ f ∧ f ≤ 100000) ∧ (100000 ≤ p ∧ p ≤ 500000) ∧
    R0 < 15e-6 ∧ (0 < s ∧ s ≤ 1) := by
  obtain ⟨hR, _hnm, hn, hf, hp, hr, hs⟩ := h
  refine ⟨hR, hn, of_not_not hf, of_not_not hp, ?_, of_not_not hs⟩
  exact not_le.mp hr

/-- Rejection, frequency: an out-of-band frequency is never accepted. -/
theorem reject_frequency {R0 f p s : ℝ} {n m : ℕ}
    (h : f < 20000 ∨ 100000 < f) : ¬ accepts R0 f p s n m := by
  intro hacc
  have hf := hacc.2.2.2.1
  apply hf
  intro hbox
  rcases h with h | h <;> linarith [hbox.1, hbox.2]

/-- Rejection, radius: R0 ≥ 15 µm is never accepted (the flag is a
    direct `>=`, no double negation to unfold). -/
theorem reject_radius {R0 f p s : ℝ} {n m : ℕ}
    (h : 15e-6 ≤ R0) : ¬ accepts R0 f p s n m := by
  intro hacc
  exact hacc.2.2.2.2.2.1 h

/-- The checked result, relationally (see `checked_some_iff_of_rel`). -/
def CheckedResult (law R0 f p s : ℝ) (n m : ℕ) (res : Option ℝ) : Prop :=
  (accepts R0 f p s n m ∧ res = some law) ∨
  (¬ accepts R0 f p s n m ∧ res = none)

/-- Agreement: the checked function returns the unchecked law's value
    exactly on acceptance. -/
theorem checked_some_iff {law R0 f p s : ℝ} {n m : ℕ} {res : Option ℝ}
    (h : CheckedResult law R0 f p s n m res) :
    res = some law ↔ accepts R0 f p s n m :=
  checked_some_iff_of_rel h

end LG

/-! ## Bader influx guard (KW-PHYS-015)

Transcription of `bader_expansion_influx_checked`: the pressure test
is on `p = peak_negative_pressure.abs()` against the inclusive range
14.5–40 MPa, and `cycles > 5` is rejected. The guard quantities (pnp,
cycles) are not inputs to the unchecked law — regime metadata again. -/

namespace Bader

/-- Acceptance of `bader_expansion_influx_checked`. -/
def accepts (pnp : ℝ) (cycles : ℕ) : Prop :=
  (14.5e6 ≤ |pnp| ∧ |pnp| ≤ 40.0e6) ∧ cycles ≤ 5

/-- Soundness: acceptance implies |pnp| in 14.5–40 MPa and ≤ 5 cycles. -/
theorem sound {pnp : ℝ} {cycles : ℕ} (h : accepts pnp cycles) :
    14.5e6 ≤ |pnp| ∧ |pnp| ≤ 40.0e6 ∧ cycles ≤ 5 :=
  ⟨h.1.1, h.1.2, h.2⟩

/-- Rejection: more than 5 cycles is never accepted (Eq. (7) is a
    single-pulse law; per-cycle application to a long burst is the
    misuse this guard exists to refuse). -/
theorem reject_cycles {pnp : ℝ} {cycles : ℕ} (h : 5 < cycles) :
    ¬ accepts pnp cycles :=
  fun hacc => absurd hacc.2 (not_le.mpr h)

/-- The checked result, relationally. -/
def CheckedResult (law pnp : ℝ) (cycles : ℕ) (res : Option ℝ) : Prop :=
  (accepts pnp cycles ∧ res = some law) ∨
  (¬ accepts pnp cycles ∧ res = none)

/-- Agreement: the checked function returns the unchecked law's value
    exactly on acceptance. -/
theorem checked_some_iff {law pnp : ℝ} {cycles : ℕ} {res : Option ℝ}
    (h : CheckedResult law pnp cycles res) :
    res = some law ↔ accepts pnp cycles :=
  checked_some_iff_of_rel h

end Bader

/-! ## Eller–Flynn growth guard (KW-PHYS-001)

Transcription of `rectified_diffusion_rate_checked`: reject when
`ambient_pressure <= 0.0` (ratio undefined), reject when
`acoustic_pressure / ambient_pressure > 3.0`. Note the bound is
inclusive — ratio exactly 3 is accepted — and there is no lower test
on the ratio (see NT4). -/

namespace Growth

/-- Acceptance of `rectified_diffusion_rate_checked`. -/
def accepts (P0 Pac : ℝ) : Prop :=
  0 < P0 ∧ Pac / P0 ≤ 3

/-- Soundness: acceptance implies P0 > 0 and the pressure ratio is
    within the small-amplitude bound. -/
theorem sound {P0 Pac : ℝ} (h : accepts P0 Pac) :
    0 < P0 ∧ Pac / P0 ≤ 3 := h

/-- Rejection: a ratio above 3 is never accepted. -/
theorem reject_ratio {P0 Pac : ℝ} (h : 3 < Pac / P0) :
    ¬ accepts P0 Pac :=
  fun hacc => not_lt.mpr hacc.2 h

/-- Rejection: non-positive ambient pressure is never accepted. -/
theorem reject_P0 {P0 Pac : ℝ} (h : P0 ≤ 0) : ¬ accepts P0 Pac :=
  fun hacc => not_lt.mpr h hacc.1

/-- NT4, as a theorem about the spec: with P0 > 0, a NEGATIVE acoustic
    pressure is accepted (its ratio is negative, hence ≤ 3). This is
    the guard as coded — recorded so nobody "fixes" the spec to
    differ from the code, or vice versa, without noticing. -/
theorem accepts_of_negative_Pac {P0 Pac : ℝ}
    (hP0 : 0 < P0) (hPac : Pac < 0) : accepts P0 Pac := by
  have hneg : Pac / P0 < 0 := div_neg_of_neg_of_pos hPac hP0
  exact ⟨hP0, le_trans (le_of_lt hneg) (by norm_num)⟩

/-- The checked result, relationally. -/
def CheckedResult (law P0 Pac : ℝ) (res : Option ℝ) : Prop :=
  (accepts P0 Pac ∧ res = some law) ∨
  (¬ accepts P0 Pac ∧ res = none)

/-- Agreement: the checked function returns the unchecked law's value
    exactly on acceptance. -/
theorem checked_some_iff {law P0 Pac : ℝ} {res : Option ℝ}
    (h : CheckedResult law P0 Pac res) :
    res = some law ↔ accepts P0 Pac :=
  checked_some_iff_of_rel h

end Growth

end KwaversSpecs.Guards
