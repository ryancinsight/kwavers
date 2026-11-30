/-
  Spec target #3 (spike ranking): Eller–Flynn sign/split identities.

  The generalised Eller–Flynn rectified-diffusion law (KW-PHYS-001 —
  the replacement law whose predecessor was ~1000× off without any
  test noticing the SHAPE was wrong). This spec locks the law's
  decomposition structure: net = growth + dissolution, the signs of
  the parts, where P_ac enters, and the exact ε-dependence.

  Source specified:
    crates/kwavers-physics/src/acoustics/mechanics/cavitation/core/
      growth.rs
    `rectified_diffusion_terms`, `rectified_diffusion_rate`,
    `cycle_transport`, `oscillation_response`, `thermal_phi`,
    struct `RectifiedDiffusionTerms`;
    SURFACE_TENSION = SURFACE_TENSION_WATER
    (kwavers_core::constants::cavitation).

  Method (per the spike): the decomposition layer — the part of the
  code that is pure algebra over the cycle-transport outputs — is
  modelled exactly. `thermal_phi` and the internals of
  `oscillation_response` are OPAQUE; everything proved here depends
  on them only through the registered transport equations and
  response facts below. P_ac and f reach this layer only through
  the transport outputs.

  STATUS: authored, UNCOMPILED — verification pending Mac/CI build.
  Definitional identities are `rfl`; the rest are complete tactic
  scripts as written, but nothing here is machine-verified yet.

  TRANSPORT EQUATIONS (transcribed from `cycle_transport`; these are
  the conformance surface — the grid tests check the f64 code
  against them, and the theorems are conditional on them):
    TE1. laplaceRatio = 2σ / (R · P0).
    TE2. pressureRatio = (1 + c1·ε²)(1 + laplaceRatio)
                         / (1 + (3 + 4k)·ε²),
         with c1 = 3(κ−1)(3κ−4)/4 + (4−3κ)k  (`c1` below, verbatim).
    TE3. meanRadius = 1 + k·ε².

  RESPONSE FACTS (transcribed from `oscillation_response`):
    RF1. ε = |α| · (P_ac / P0), where the response amplitude α
         (Crum & Mao eq. (3.13)) does NOT contain P_ac — ε is the
         ONLY P_ac-dependent quantity in the decomposition, and it
         is exactly linear in P_ac.
    RF2. ω ≤ 0 ∨ R ≤ 0 ∨ P0 ≤ 0 ⇒ (ε, κ, δ, β², k) = (0, 1, 0, 0, 1)
         (the code's early return). In particular f = 0 ⇒ ε = 0.

  ASSUMPTION REGISTER
    A1. σ > 0 (surface tension of water), so TE1 gives
        laplaceRatio > 0 whenever R, P0 > 0.
    A2. In-regime positivity of the transport denominators:
        meanRadius > 0 and 1 + (3 + 4k)ε² ≠ 0. NOT proved from the
        opaque response; conformance-checked. (Both are ≈ 1 when
        ε ≪ 1, which is the law's regime — see A3.)
    A3. ε ≪ 1 is the law's own validity assumption (small-amplitude
        oscillation). It is a hypothesis of the physics, not a
        theorem; the checked guard (RegimeGuards) bounds only
        P_ac/P0 ≤ 3.

  NON-THEOREM REGISTER (refinements of the spike's target wording,
  from reading the code — recorded so the stronger claims are not
  re-made):
    NT1. "growth = 0 ⇔ P_ac = 0" is FALSE as a biconditional. The
        factorisation (`growth_factor`) shows growth also vanishes
        when (3 + 4k) = c1 at ε ≠ 0, or when the base flux is 0.
        Only the forward direction is a theorem
        (`growth_zero_of_Pac_zero`).
    NT2. "growth ∝ P_ac²" is NOT an exact identity. By RF1 the only
        P_ac-dependence is through ε, and `growth_factor` gives
        growth = base(ε)·(1 + lap)·ε²·((3 + 4k) − c1)
                 / (1 + (3 + 4k)ε²)  with base(ε) ∝ (1 + kε²):
        exactly quadratic in P_ac only to leading order in ε².
        The exact statement is `growth_factor` together with RF1.
    NT3. growth ≥ 0 is not claimed: given A2 and base > 0, the sign
        of growth is the sign of (3 + 4k) − c1, which is not
        sign-definite over all (κ, k).
    NT4. The sign of net is not definite — that IS the physics
        (growth above the rectified-diffusion threshold, Laplace
        dissolution below it). Not claimed either way.
-/

import Mathlib

namespace KwaversSpecs.Growth

/-- The cycle-transport outputs (`cycle_transport` in the Rust), as
    opaque reals. `pressureRatio` is ⟨R⁴⟩-weighted ⟨pg⟩ ratio
    (avg_r4p / avg_r4 in the code), `laplaceRatio` is 2σ/(R·P0),
    `meanRadius` is ⟨R⟩/R0 = 1 + k·ε², `epsilon` is ε = |α|(P_ac/P0),
    `kappa` is κ = Re Φ/3, `kFactor` is the resonance factor K. -/
structure CycleAverages where
  pressureRatio : ℝ
  laplaceRatio : ℝ
  meanRadius : ℝ
  epsilon : ℝ
  kappa : ℝ
  kFactor : ℝ
  damping : ℝ

/-- The Rust `RectifiedDiffusionTerms` struct, field for field. -/
structure Terms where
  net : ℝ
  growth : ℝ
  dissolution : ℝ
  epsilon : ℝ
  kappa : ℝ
  damping : ℝ

/-- The shared flux prefactor: `4π · R · D · C · meanRadius`
    (the code's `base`). D and C enter the law ONLY here — the
    transport outputs do not depend on them. -/
def baseFlux (R D C : ℝ) (ca : CycleAverages) : ℝ :=
  4 * Real.pi * R * D * C * ca.meanRadius

/-- The decomposition layer of `rectified_diffusion_terms`, verbatim:
    growth = base·(1 − pressureRatio + laplaceRatio),
    dissolution = base·(−laplaceRatio), net = growth + dissolution. -/
def termsOf (R D C : ℝ) (ca : CycleAverages) : Terms :=
  let base := baseFlux R D C ca
  let growth := base * (1 - ca.pressureRatio + ca.laplaceRatio)
  let dissolution := base * (-ca.laplaceRatio)
  { net := growth + dissolution,
    growth := growth,
    dissolution := dissolution,
    epsilon := ca.epsilon,
    kappa := ca.kappa,
    damping := ca.damping }

/-- `rectified_diffusion_terms` including its degenerate branch:
    non-positive R, P0, D, or C returns the zero struct (with
    κ = 1) rather than NaN. P_ac and f are absorbed into `ca`. -/
def rectifiedDiffusionTerms (R P0 D C : ℝ) (ca : CycleAverages) : Terms :=
  if R ≤ 0 ∨ P0 ≤ 0 ∨ D ≤ 0 ∨ C ≤ 0 then ⟨0, 0, 0, 0, 1, 0⟩
  else termsOf R D C ca

/-- The c1 coefficient of `cycle_transport` (Zhang 2012, Eqs.
    3.17–3.19), verbatim: c1 = 3(κ−1)(3κ−4)/4 + (4−3κ)k. -/
def c1 (κ k : ℝ) : ℝ :=
  3 * (κ - 1) * (3 * κ - 4) / 4 + (4 - 3 * κ) * k

/-! ## Definitional identities (the split itself) -/

/-- The split is definitional: net = growth + dissolution, exactly as
    the code assigns `net_flux: growth_flux + dissolution_flux`. -/
theorem termsOf_net (R D C : ℝ) (ca : CycleAverages) :
    (termsOf R D C ca).net =
      (termsOf R D C ca).growth + (termsOf R D C ca).dissolution := rfl

theorem termsOf_growth (R D C : ℝ) (ca : CycleAverages) :
    (termsOf R D C ca).growth =
      baseFlux R D C ca * (1 - ca.pressureRatio + ca.laplaceRatio) := rfl

theorem termsOf_dissolution (R D C : ℝ) (ca : CycleAverages) :
    (termsOf R D C ca).dissolution =
      baseFlux R D C ca * (-ca.laplaceRatio) := rfl

/-- Degenerate inputs return the zero struct (the code's early
    return), for any transport outputs. -/
theorem terms_degenerate {R P0 D C : ℝ} (ca : CycleAverages)
    (h : R ≤ 0 ∨ P0 ≤ 0 ∨ D ≤ 0 ∨ C ≤ 0) :
    rectifiedDiffusionTerms R P0 D C ca = ⟨0, 0, 0, 0, 1, 0⟩ := by
  unfold rectifiedDiffusionTerms
  rw [if_pos h]

/-- Non-degenerate inputs reach the decomposition layer. -/
theorem terms_nondegenerate {R P0 D C : ℝ} (ca : CycleAverages)
    (h : ¬ (R ≤ 0 ∨ P0 ≤ 0 ∨ D ≤ 0 ∨ C ≤ 0)) :
    rectifiedDiffusionTerms R P0 D C ca = termsOf R D C ca := by
  unfold rectifiedDiffusionTerms
  rw [if_neg h]

/-! ## Signs of the parts -/

theorem base_nonneg {R D C : ℝ} {ca : CycleAverages}
    (hR : 0 ≤ R) (hD : 0 ≤ D) (hC : 0 ≤ C) (hmr : 0 ≤ ca.meanRadius) :
    0 ≤ baseFlux R D C ca := by
  unfold baseFlux
  apply mul_nonneg _ hmr
  apply mul_nonneg _ hC
  apply mul_nonneg _ hD
  apply mul_nonneg _ hR
  exact mul_nonneg (by norm_num) Real.pi_pos.le

/-- TE1's content: the Laplace ratio is positive for σ, R, P0 > 0
    (assumption A1). -/
theorem laplace_pos {σ R P0 : ℝ} (hσ : 0 < σ) (hR : 0 < R) (hP0 : 0 < P0) :
    0 < 2 * σ / (R * P0) := by
  positivity

/-- The dissolution part is ≤ 0 whenever the base flux and the
    Laplace ratio are ≥ 0 — it is a pure loss term, as coded. -/
theorem dissolution_nonpos (R D C : ℝ) (ca : CycleAverages)
    (hbase : 0 ≤ baseFlux R D C ca) (hlap : 0 ≤ ca.laplaceRatio) :
    (termsOf R D C ca).dissolution ≤ 0 := by
  rw [termsOf_dissolution]
  exact mul_nonpos_of_nonneg_of_nonpos hbase (by linarith : -ca.laplaceRatio ≤ 0)

/-- … and strictly negative when both are strictly positive (the
    non-degenerate physical case, given A2 for the base). -/
theorem dissolution_neg (R D C : ℝ) (ca : CycleAverages)
    (hbase : 0 < baseFlux R D C ca) (hlap : 0 < ca.laplaceRatio) :
    (termsOf R D C ca).dissolution < 0 := by
  rw [termsOf_dissolution]
  exact mul_neg_of_pos_of_neg hbase (by linarith : -ca.laplaceRatio < 0)

/-! ## Linearity in C and D

The transport outputs are computed from (R, P0, P_ac, f) only, so
every flux is exactly linear in the concentration C and in the
diffusivity D — the prefactor `baseFlux` is the sole carrier. -/

theorem growth_linear_C (R D C λ : ℝ) (ca : CycleAverages) :
    (termsOf R D (λ * C) ca).growth = λ * (termsOf R D C ca).growth := by
  simp only [termsOf_growth, baseFlux]
  ring

theorem dissolution_linear_C (R D C λ : ℝ) (ca : CycleAverages) :
    (termsOf R D (λ * C) ca).dissolution =
      λ * (termsOf R D C ca).dissolution := by
  simp only [termsOf_dissolution, baseFlux]
  ring

theorem net_linear_C (R D C λ : ℝ) (ca : CycleAverages) :
    (termsOf R D (λ * C) ca).net = λ * (termsOf R D C ca).net := by
  rw [termsOf_net, termsOf_net, growth_linear_C, dissolution_linear_C,
    mul_add]

theorem growth_linear_D (R D C λ : ℝ) (ca : CycleAverages) :
    (termsOf R (λ * D) C ca).growth = λ * (termsOf R D C ca).growth := by
  simp only [termsOf_growth, baseFlux]
  ring

theorem dissolution_linear_D (R D C λ : ℝ) (ca : CycleAverages) :
    (termsOf R (λ * D) C ca).dissolution =
      λ * (termsOf R D C ca).dissolution := by
  simp only [termsOf_dissolution, baseFlux]
  ring

theorem net_linear_D (R D C λ : ℝ) (ca : CycleAverages) :
    (termsOf R (λ * D) C ca).net = λ * (termsOf R D C ca).net := by
  rw [termsOf_net, termsOf_net, growth_linear_D, dissolution_linear_D,
    mul_add]

/-! ## The transport-conditional identities

Everything below is conditional on TE2 (the pressure-ratio transport
equation), taken as a hypothesis — the conformance surface described
in the header. -/

section Transport

variable {ca : CycleAverages}

/-- TE2, as a hypothesis shape used by the theorems below. -/
def TE2 (ca : CycleAverages) : Prop :=
  ca.pressureRatio =
    (1 + c1 ca.kappa ca.kFactor * ca.epsilon ^ 2) * (1 + ca.laplaceRatio) /
      (1 + (3 + 4 * ca.kFactor) * ca.epsilon ^ 2)

/-- The exact factorisation of the growth part: the bracket
    1 − pressureRatio + laplaceRatio collapses, via TE2, to
    (1 + lap)·ε²·((3 + 4k) − c1) / (1 + (3 + 4k)ε²). This — not a
    bare "∝ P_ac²" — is the law's exact ε-structure (see NT2). -/
theorem growth_factor (R D C : ℝ) (hPR : TE2 ca)
    (hA : (1 : ℝ) + (3 + 4 * ca.kFactor) * ca.epsilon ^ 2 ≠ 0) :
    (termsOf R D C ca).growth =
      baseFlux R D C ca * (1 + ca.laplaceRatio) * ca.epsilon ^ 2 *
          ((3 + 4 * ca.kFactor) - c1 ca.kappa ca.kFactor) /
        (1 + (3 + 4 * ca.kFactor) * ca.epsilon ^ 2) := by
  rw [termsOf_growth, hPR]
  field_simp
  ring

/-- ε = 0 ⇒ growth = 0: at ε = 0, TE2 gives pressureRatio =
    1 + laplaceRatio, and the growth bracket vanishes identically. -/
theorem growth_zero_of_epsilon_zero (R D C : ℝ) (hPR : TE2 ca)
    (hε : ca.epsilon = 0) :
    (termsOf R D C ca).growth = 0 := by
  have hPR0 : ca.pressureRatio = 1 + ca.laplaceRatio := by
    rw [hPR, hε]
    norm_num
  rw [termsOf_growth, hPR0]
  have hbracket : (1 : ℝ) - (1 + ca.laplaceRatio) + ca.laplaceRatio = 0 := by
    ring
  rw [hbracket, mul_zero]

/-- Forward direction of the spike's "growth = 0 ⇔ P_ac = 0": with
    RF1 (ε = |α|·(P_ac/P0)), zero acoustic pressure gives zero
    growth. (The converse is NT1 — false in general.) -/
theorem growth_zero_of_Pac_zero (R D C P0 Pac α : ℝ) (hPR : TE2 ca)
    (hResp : ca.epsilon = |α| * (Pac / P0)) (hPac : Pac = 0) :
    (termsOf R D C ca).growth = 0 := by
  apply growth_zero_of_epsilon_zero R D C hPR
  rw [hResp, hPac]
  simp

/-- Zero-frequency corollary (via RF2: f = 0 ⇒ ε = 0): with no
    oscillation there is no rectified term, and net flux is the
    Laplace dissolution alone — the behaviour the Rust doc comment
    states for `rectified_diffusion_terms`. -/
theorem net_eq_dissolution_of_epsilon_zero (R D C : ℝ) (hPR : TE2 ca)
    (hε : ca.epsilon = 0) :
    (termsOf R D C ca).net = (termsOf R D C ca).dissolution := by
  rw [termsOf_net, growth_zero_of_epsilon_zero R D C hPR hε, zero_add]

end Transport

end KwaversSpecs.Growth
