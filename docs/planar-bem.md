# Two-dimensional Helmholtz BEM

The opt-in module `kwavers_solver::forward::bem::planar` uses an outgoing
wave with exp(−iωt) time dependence. Existing three-dimensional solvers retain
their triangle kernels. `Medium::new(k, None)` means free space, `Some(0.)`
means rigid ground and `Some(eta)` accepts real positive η. The coordinates,
inverse wavenumber and inverse η must use the same length unit.

## Formulation

For a source y and a target x define X = x₁ − y₁ and h = x₂ + y₂.
Write q = √(k² − λ²) on the outgoing branch with q ≥ 0 on the real
propagating interval and Im(q) ≥ 0 on the tails. With √(λ² − k²) = −iq,
σ = (q − η)/(q + η). Use ω = (q + iλ)/k. In this convention

- G = i H₀⁽¹⁾(k|x − y|)/4 + I₀(X,h).
- ∂X I₀ = k(I₁ − I₋₁)/2 and ∂h I₀ = ik(I₁ + I₋₁)/2.
- Reflection reverses the vertical source displacement. The vertical
  derivatives of the reaction potential agree at source and target.
- At the plane the outward normal is downward. The trace obeys
  −∂₂G − iηG = 0 because q(1 − σ) = η(1 + σ).

`Segment::new` assumes counterclockwise edges above the interface. For
the exterior trace, `Segment::entry` and `Wideband::panels` evaluate
½ + D − ikS at midpoints. Straight self panels have zero free-space
principal-value double layer. The single layer uses a sixth-power change
of variable on the two halves. The image contribution remains regular.
Use a sufficiently fine, nonintersecting mesh, especially near touching
surfaces. The product tolerance does not control discretization error.

## Image fit and reference calculations

The normalized variable u = q/η makes the density 1 − 2/(1 + u).
The offline generator in `scripts/fit_sommerfeld.py` takes SVD-truncated
Hankel pencils on the real leg, the 1-to-i detour and dyadic windows of
the imaginary leg. It projects decay rates onto the −π/4 ray and augments
them with log-spaced rates. A column-pivoted QR selects independent modes
before a joint complex least-squares fit. Extra rays widen the fitting
region for near-interface high orders. This constrained universal fit
differs from fitting three independent residuals at runtime. Reproduce in
a temporary directory with OPENBLAS_NUM_THREADS=1, NumPy and SciPy.
Changes to LAPACK can change the dictionary, so check the error and
amplitude norm before replacing the committed coefficients.

An image term a exp(−αq) shifts the height to h + iα. Use the principal
complex distance and algebraic angular factors. Complex conjugation of
the angle would change the analytic continuation. The implementation
advances the correction in order when η/k < 0.99 using
(q + η)σ = q − η and 2q/k = ω + ω⁻¹. Elsewhere it evaluates the signed
orders explicitly. Large ratios outside the fitted window return an error.
`Medium::quadrature` is the caller-selected fallback. It separates the
propagating angle and the hyperbolic tails, grading nodes near both branch
points. Increase the panel count to verify convergence. Extremely grazing
pairs can lose precision to oscillatory cancellation. A separate check
in `scripts/check_sommerfeld.py` rotates the line image through π/4 and
integrates the Hankel potential with adaptive SciPy quadrature.

## Matrix products and solvers

The uniform quadtree bins points in [0, extent]². Free self interactions
are omitted in the point API. Reflected self interactions are retained.
Regular harmonics Bₘ = Jₘ(kr) exp(imθ) are evaluated about source and
target centers. Reflection maps an outgoing coefficient Mₘ to
(−1)ᵐ M₋ₘ. The mirrored tree uses the same upward and downward shifts.
Each source-target pair first separates at one level or stays in the
direct leaf neighborhood. A translation depends on signed cell offsets,
level and medium. Reversing the source-index order turns the Hankel row
Iₜ₊ₛ into a convolution. Zero padding to at least 4p + 1 entries avoids
aliasing in the requested central band. Apollo handles well-scaled FFTs.
Where large-order Hankel terms amplify roundoff, the plan uses a scaled
dense translation between two expansion vectors. This costs O(p²) per
interaction. No N × N coefficient array is stored.

Use `gmres::solve_operator` with the plan, an Athena complex workspace,
a right preconditioner such as `ComplexIdentity`, native Athena complex
slices and a convergence policy. Reuse the plan and workspace across
right-hand sides. Construct a new plan after any geometry, frequency or
impedance change. The plan uses interior mutable scratch for one solve at
a time. Athena checks the true residual of the supplied operator. Validate
against direct products separately to bound the approximation error.

The automatic order is empirical. Supported design tolerances range from
1e-4 to 1e-10. Orders above 380 and nonrepresentable Hankel scales fail
explicitly. The uniform grid stops at 512 cells per axis. For approximately
uniform distributions within this range and fixed k and accuracy, leaf
work is proportional to the sum of squared occupancies and translation
work is proportional to the number of cells. Concentrated point clouds or
very large meshes can still have quadratic near work. No adaptive-tree
or geometry-independent complexity guarantee is implied.

## Reproduction

Run the following from the Kwavers root, in release mode.

```sh
cargo test --locked --release -p kwavers-solver --test planar_spectral -- --include-ignored --nocapture --test-threads=1
cargo test --locked --release -p kwavers-solver --test planar_wideband -- --nocapture --test-threads=1
cargo test --locked --release -p kwavers-solver --test planar_wideband direct_comparison -- --ignored --nocapture
cargo test --locked --release -p kwavers-solver --test allocation_contracts planar_matvec -- --nocapture
cargo test --locked --release -p kwavers-solver --test bem_operator burton_miller_240 -- --nocapture
python3 scripts/check_sommerfeld.py
python3 scripts/qualify_planar.py --k 10 100 200 500
python3 scripts/qualify_planar.py --impedance-throughput
```

The Linux benchmark accepts `--eta 2` for finite impedance. Its eight full
reference rows can be expensive. The separate impedance throughput test checks only the output norm, with direct comparisons in the small square and panel tests. The Rust clock isolates setup and one
application. The process RSS includes references and inputs. Use repeated
runs on an otherwise idle machine to establish release performance.

## Mathematical references

- [Xia, Wang, Liu and Wang, arXiv 2612.46469v1](https://arxiv.org/html/2612.46469v1),
  §§2–3 and §4.1. Equations 2–5 specify the Green function and trace.
  Equations 22–31 fix the signed powers, contour and image normalization.
  Theorems 2–3 and 8–9 motivate fixed-geometry order sweeps. The estimates
  have separation and order hypotheses and do not certify this order rule.
- [NIST DLMF §10.23(ii)](https://dlmf.nist.gov/10.23#ii), in particular
  Graf's addition theorem, and [§10.6](https://dlmf.nist.gov/10.6) for
  cylindrical-function derivatives.

## Optional reuse near the plane

For repeated right-hand sides, call `plan.with_image_cache(max_bytes)`
before the first solve. The method consumes the geometry-bound plan. It
caches only the direct image contribution between neighboring cells in
the bottom row. Point pairs use reciprocity during setup. Oriented panel
pairs are evaluated in both directions. If the coefficient budget or
the limit of eight coefficients per unknown would be exceeded, the
streaming implementation remains active. `image_bytes()` reports the
retained coefficient capacity. Allow one additional vector descriptor
per bottom cell. This cache does not retain any right-hand side or
alter the free-space near field. Measure preparation separately from
reuse with the ignored `cache_cost` test.

## Hosted performance checks

The planar workflow builds the test binary once and runs each frequency
on a fresh Linux runner with a fixed CPU affinity. Each size uses three
processes in different size orders. Peak RSS must stay below 512 MiB.
Use the median product time at each size and retain every observation.
The endpoint ratio may exceed the N log₂ N reference ratio by at most
15%, and the fitted log-log slope across all five sizes by at most 0.05.
These are finite-range noise allowances for the tested uniform clouds.
They do not establish an asymptotic bound. At 100k, 400k and 1.6M the
average number of points per leaf is identical. The two other sizes
have half that occupancy. Use the archived raw data to check for noise
and changes in near-field work before interpreting the fits.
