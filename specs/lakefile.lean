import Lake
open Lake DSL

/-!
kwavers physics specification layer (Lean + Mathlib only — no Aeneas,
no Charon; see README.md for the rationale and FEASIBILITY.md in
~/workspace/kwavers-work/lean-spike/ for the spike that designed this).

Pins follow the spike: Lean v4.36.0, Mathlib tag v4.36.0 — the same
pins Aeneas uses, so a future Aeneas adoption does not force a
version migration. Pin by tag/commit, never "latest".
-/

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.36.0"

package «kwavers-specs» where

@[default_target]
lean_lib «KwaversSpecs» where
