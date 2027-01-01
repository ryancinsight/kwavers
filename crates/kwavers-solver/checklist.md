# kwavers-solver 8.0.3

- [x] [patch] Keep Core test helpers available in the standalone archive (#2373).
- [ ] [patch] Verify archive execution and release gates in the [workspace checklist](../../docs/atlas-v1-handoffs.md).

# kwavers-solver 8.0.2

- [x] [patch] Reproduce the three public geometry failures on the 8.0.1 candidate and verify the Gaia implementation (#2365).
- [x] [patch] Check the relative altitude boundary and one allocation for the vertex result.
- [ ] [patch] Verify CI, release qualification and registry consumer resolution.

## kwavers-solver 8.0.1

- [x] [patch] Reproduce the extra BEM allocation and transfer ownership of the computed vector (#2356).
- [x] [patch] Retain all existing allocation functions in domain modules under a single counting allocator (#2359).
- [ ] [patch] Verify hosted release qualification and published consumer resolution before downstream adoption.

## BEM field storage and allocation harness — Solver 8.0.1

At 588074a53 the single-point solve allocates 5,792 bytes in three calls during field evaluation. Moving the ordered buffer into Leto reduces this to 5,776 bytes in two calls on the same 3×3×3 grid. The 5,760-byte temporary triangle table is released in either case. The returned field retains exactly one complex number. This removes 16 bytes of allocation per observation and one buffer copy without changing quadrature (#2356).

The allocation suite keeps its integration target and counting allocator. All 26 existing functions, including 14 tests, move unchanged into domain modules (#2359). Test paths now include module names. Use substring filters or the qualified names. Thread-local allocation assertions cover sequential evaluation. Above Moirai’s parallel threshold the contract checks result order and both components against singleton solves.
