/-
  kwavers physics specification layer — root module.

  One ℝ-valued model per physics law, mirroring the Rust module
  structure of kwavers-physics. Each spec file carries an explicit
  assumption register (what its theorems need) and a non-theorem
  register (properties that are FALSE as coded, recorded so nobody
  re-claims them). See README.md and STATUS.md.

  STATUS: nothing in this project has been compiled. Every file is
  authored against Lean / Mathlib v4.36.0 and awaits a first build
  on Ryan's Mac or a stock CI runner (the kwavers VM cannot build
  Lean — its write guard zeroes file-content writes by Lean
  binaries). Per-file proof status is recorded in STATUS.md.
-/

import KwaversSpecs.CloudAttenuation.Shielding
import KwaversSpecs.Guards.RegimeGuards
import KwaversSpecs.Growth.EllerFlynn
