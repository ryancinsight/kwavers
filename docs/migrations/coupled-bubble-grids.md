# Coupled-bubble grid migration

The coupled-bubble solver stores its histories in `leto::Array2<f64>`. This
replaces the former nested-vector representation and keeps shape and indexing
contracts explicit at the API boundary.

## Shapes and axes

- A history grid has shape `[bubble, sample]`. Row `i` contains the complete
  time history for bubble `i`, and column `k` is the logical sample at the
  integration time `k * dt`.
- `pair_geometry` returns two square grids with shape `[receiver, source]`.
  The first grid contains the coupling weight from source `j` to receiver `i`.
  The second contains the corresponding propagation delay.
- `coupling_field` accepts a history grid, weight grid, delay grid, and sample
  interval and returns a grid with shape `[bubble, sample]`.
- `CoupledSolution` exposes `radius`, `velocity`, and `volume_accel` with the
  same `[bubble, sample]` axes.
- `solve_coupled_cloud` rejects an empty bubble list. The lower-level
  `pair_geometry(&[])` returns `0 × 0` grids, while `coupling_field` preserves
  a supplied `0 × N` history shape.

The public functions use `Array2`'s logical indexing, so callers must address
values with `grid[[row, column]]`. Storage layout remains an implementation
detail. The solver's tests exercise row and column-major inputs, interpolation
at represented timestamps and boundaries, overflow-safe interpolation, and
empty-cloud shapes in
`crates/kwavers-physics/src/acoustics/bubble_dynamics/coupled_driving/tests.rs`.

The migration applies to callers that previously passed `Vec<Vec<f64>>`.
Construct an `Array2` at the ownership boundary, preserve the two axes above,
and keep the sample interval in the caller's time-unit contract.
