# kwavers-simulation 8.0.1

- [x] [patch] Compare BEM boundary batching against a full-volume solver reference and measure setup allocations (#2351).
- [x] [patch] Validate frequency-domain input shapes and zero-sensor records through SimulationRunner (#2353).
- [x] [patch] Compare translated BEM samples against mesh coordinates (#2358) and repeated-plane records against individual runs.
- [ ] [patch] Verify hosted checks, independent review and registry availability before downstream adoption.

## Frequency dispatch — kwavers-simulation 8.0.1

On 588074a53, a 3×4×3 mask passes on a 4×3×3 grid and an empty selection returns one row. The candidate checks each axis and records one magnitude per selected sensor (#2353). DG retains its separate time-series path (#2354).

For #2351, a dense n³ grid has B = n³ − (n−2)³ exterior vertices. Disjoint rows replace overlapping faces and quadratic membership scans. An optimized test-profile probe used Mnemosyne counting around only boundary assignment after constructing a fresh solver, with unit pressure everywhere. Counts exclude mesh creation and solving.

| n | B | Allocations before → after | Reallocations before → after | Allocated bytes before → after |
|---|---|---|---|---|
| 4 | 56 | 58 → 2 | 8 → 4 | 3904 → 1664 |
| 8 | 296 | 298 → 2 | 14 → 7 | 27584 → 12416 |
| 12 | 728 | 730 → 2 | 16 → 8 | 58432 → 24704 |
| 16 | 1352 | 1354 → 2 | 18 → 9 | 114368 → 49280 |

The full-volume reference checks signed corner loads, ignored interior pressure, dense and zero pressure, absent initialization, sensor order and all four statistics. Structured vertex numbering remains coupled to the mesh provider pending #1664.
