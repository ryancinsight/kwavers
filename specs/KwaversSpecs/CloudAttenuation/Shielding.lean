/-
  Spec target #1 (spike ranking): shielding-factor bounds.

  Real-valued specification of `shielding_factor_coherent` from
  kwavers-physics `cloud_attenuation.rs` (KW-PHYS-006), ported from
  the feasibility spike's pilot proof
  (~/workspace/kwavers-work/lean-spike/pilot/leanproof/ShieldingProof.lean).

  Source specified:
    crates/kwavers-physics/src/acoustics/bubble_dynamics/cloud_attenuation.rs
    `pub fn shielding_factor_coherent(alpha: f64, length: f64,
                                      influx_exponent: f64) -> f64`
        let x = influx_exponent * alpha * length;   // x = m·α·L
        if x <= 0.0 { return 1.0; }
        -(-x).exp_m1() / x
    (The spec def `S` below was aligned to this branchless form on
    2026-11-28; before the 2026-11-27 fix the code carried a Taylor
    branch `1.0 - x / 2.0` for x < 1e-6 — see NT1.)

  STATUS: authored, UNCOMPILED — verification pending Mac/CI build.
  The proofs below are the spike pilot's, complete modulo two
  Mathlib lemma-name forms (`inv_lt_one_iff₀` shape) that may need
  adjusting to the exact v4.36.0 names on first compile; that is
  normal first-build iteration. Nothing here is machine-verified yet.

  ASSUMPTION REGISTER
    A1. The headline bound needs m > 0, α > 0, L > 0 (so x = m·α·L > 0).
        In the code, x ≤ 0 silently returns 1; the spec makes that the
        explicit degenerate branch (`S_of_nonpos`).
    A2. The spec is over ℝ. The f64↔ℝ refinement gap (rounding, libm
        transcendentals) is NOT closed by these theorems; it is the
        conformance-grid layer's job (see README.md).

  NON-THEOREM REGISTER
    NT1. `Antitone S` was FALSE for the pre-fix coded function. At
        the x = 1e-6 seam the Taylor branch `1 − x/2` undershot the
        closed form by x²/6 + O(x³) ≈ 1.7e-13, so the coded S jumped
        UP by ~1.7e-13 as x crossed 1e-6 upward. The bounds below
        held on both branches; a monotonicity claim would not.
        **RETIRED-BY-FIX (2026-11-27, physics review §5):** the
        coded function no longer has the seam — the Taylor branch
        and the closed form were replaced by the single branchless
        form `-(-x).exp_m1() / x` (the x ≤ 0 case still returns 1),
        which is the idealised function of NT2 evaluated without
        cancellation (error ≤ 1 ulp vs a 50-digit reference; dense
        seam scan: max upward step 0.0). The non-monotonicity this
        entry registered therefore no longer exists in the code.
        **SPEC ALIGNED (2026-11-28, improvement pass):** the spec
        def `S` below now mirrors the branchless code (no middle
        branch), and the withdrawn statement `coded_S_not_antitone`
        and the Taylor-branch theorem that served the old branch
        structure are deleted. Antitonicity of the branchless `S`
        is exactly the NT2 question, not a non-theorem.
    NT2. The IDEALISED function (1 − exp(−x))/x is strictly
        decreasing on (0, ∞) — plausible and expected, but NOT stated
        or proved here; do not cite it as a theorem of this layer.
-/

import Mathlib

namespace KwaversSpecs.CloudAttenuation.Shielding

open Real

/-- Real-valued specification of the coded shielding factor, as a function
    of the single combined variable x = m·α·L. The x ≤ 0 branch returns 1
    exactly as the Rust code does (it is the no-cloud / no-attenuation
    limit); for x > 0 the code evaluates the branchless `-expm1(-x)/x`,
    whose real-valued reading is (1 − exp(−x))/x. (Aligned to the code
    2026-11-28; the pre-fix Taylor middle branch is gone — see NT1.) -/
noncomputable def S (x : ℝ) : ℝ :=
  if x ≤ 0 then 1
  else (1 - Real.exp (-x)) / x

/-- No-cloud branch: S = 1 for x ≤ 0 (definitional, matches the code). -/
theorem S_of_nonpos {x : ℝ} (hx : x ≤ 0) : S x = 1 := by
  simp [S, hx]

/-- Main branch bound, upper: for x > 0, (1 - exp (-x)) / x ≤ 1.
    The only exp fact needed is 1 + y ≤ exp y at y = -x. -/
theorem main_branch_le_one {x : ℝ} (hx : 0 < x) :
    (1 - Real.exp (-x)) / x ≤ 1 := by
  rw [div_le_one hx]
  have h := Real.add_one_le_exp (-x)   -- (-x) + 1 ≤ exp (-x)
  linarith

/-- Main branch bound, lower: for x > 0, 0 < (1 - exp (-x)) / x.
    Uses exp (-x) < 1, from exp x > 1 for x > 0. -/
theorem main_branch_pos {x : ℝ} (hx : 0 < x) :
    0 < (1 - Real.exp (-x)) / x := by
  apply div_pos _ hx
  have h1 : Real.exp (-x) < 1 := by
    rw [Real.exp_neg]
    have h2 : (1 : ℝ) < Real.exp x := Real.one_lt_exp_iff.mpr hx
    have h3 : (0 : ℝ) < Real.exp x := Real.exp_pos x
    rw [inv_lt_one_iff₀] -- needs 0 < exp x; form may vary by Mathlib rev
    · exact h2
    · exact Or.inl h3
  linarith [Real.exp_pos (-x)]

/-- Headline spec theorem: the coded shielding factor, read over ℝ,
    satisfies 0 < S x ≤ 1 whenever m, α, L > 0 (so x = m·α·L > 0),
    and S x = 1 in the degenerate x ≤ 0 case. -/
theorem shielding_bounds {m α L : ℝ} (hm : 0 < m) (hα : 0 < α) (hL : 0 < L) :
    0 < S (m * α * L) ∧ S (m * α * L) ≤ 1 := by
  have hx : 0 < m * α * L := mul_pos (mul_pos hm hα) hL
  unfold S
  rw [if_neg (not_le.mpr hx)]
  exact ⟨main_branch_pos hx, main_branch_le_one hx⟩

/- NT1's withdrawn statement `coded_S_not_antitone` stood here until
   2026-11-28. It was deleted together with the pre-fix branch
   structure of `S` it described (see the NT1 register above): the
   branchless `S` it would now quantify over is the idealised
   function of NT2, whose antitonicity is open, so the negation is
   not a statement this layer makes in either direction. -/

end KwaversSpecs.CloudAttenuation.Shielding
