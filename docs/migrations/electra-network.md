# Electra network and board migration

Published `kwavers-driver` 0.5.0 owns its board geometry. The development
driver 0.5.1 uses `electra-board` and `electra-network` from Electra 0.9.4
at revision `b17666d830a6e36337ff692e75d5f791e130ac29`.

The driver re-exports Electra's `Point` and `Nm` through
`kwavers_driver::geom`, and `Net`, `Pad`, `Track`, and `Via` through
`kwavers_driver::board`. The driver's `Board` specializes
`electra_board::board::Board` with the driver's `GridSpec`.
The driver adds conductance stamps locally and delegates the ordered
relaxation sweep to Electra's network crate.

## Upgrade from published 0.5.0

Rebuild each caller against the selected dependency graph. A local
trait with separate implementations for `kwavers_driver::geom::Point`
and `electra_board::geom::Point` now needs one implementation for the
shared type. Both import paths can refer to the same values.

On Rust 1.97.0, the two-implementation caller compiled with the
published 0.5.0 package. It failed with E0119 at driver Git revision
`08c3c0170ad81e1f02ac5b2dbd7176464015c3b1` with Electra 0.9.4.
A caller with one implementation then compiled and verified the point
`(7, 11)` nm through both import paths. The
[release SemVer check](https://github.com/ryancinsight/kwavers/actions/runs/46678196744)
also rejects the 0.5.1 compatibility boundary against published 0.5.0.

## Align direct Electra dependencies

Git callers that depend on Electra directly should resolve those
dependencies from the same Git revision used by the driver. Registry
callers should resolve the same registry release as the driver.
Cargo distinguishes Git and registry packages even at the same version.
Rebuild downstream crates after aligning the sources.
