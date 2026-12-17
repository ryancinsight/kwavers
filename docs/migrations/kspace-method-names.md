# First-order and second-order k-space methods

The Fourier spatial representation is shared. The two methods solve different
forms of the acoustic equations and have different capability contracts.

| Previous Rust selector | New Rust selector |
| --- | --- |
| KSpaceMethod::StandardPSTD | KSpaceMethod::KSpaceFirstOrder |
| KSpaceMethod::FullKSpace | KSpaceMethod::KSpaceSecondOrder |
| SolverType::KSpace | SolverType::KSpaceSecondOrder |
| KSpaceMethod::Hybrid | Removed (never implemented a band split) |

Existing serialized StandardPSTD, FullKSpace and KSpace names are accepted only
as migration aliases for the renamed selectors; serialization emits the new
names. Hybrid is rejected rather than silently substituted. The separate
HybridSolver (FDTD/PSTD coupling) is not the deleted band-split placeholder.

## First order

SolverType::PSTD and Python SolverType.PSTD select the coupled pressure,
density and particle-velocity Fourier solver. K-space temporal correction is
enabled by default; disabling it gives conventional PSTD time discretization.
Use this path for heterogeneous, nonlinear or absorbing media, subject to the
specific provider's qualification.

## Second order

The scalar recurrence advances pressure via
p_hat[n+1] = 2 cos(c |k| dt) p_hat[n] - p_hat[n-1].
Its zero-initial-velocity first step uses cos(c |k| dt). This is exact modal
evolution for the homogeneous, linear, lossless, periodic, source-free
pressure IVP, not a claim of general k-Wave kspaceSecondOrder parity.

Construction rejects heterogeneous media, absorption, nonlinearity,
non-Cartesian geometry, absorbing boundaries, anti-aliasing, initial particle
velocity and time-varying source configurations. Live source registration and
residual-gas installation reject the same unsupported physics. The pressure
recurrence does not evolve velocity or density; velocity recording is rejected
and the legacy infallible velocity getter panics if used for this method.
The plugin advertises pressure only. The Rust factory selects a periodic domain
for the explicit second-order selector. Python continues to expose only the
first-order PSTD method, rather than an unqualified second-order interface.

The old pressure-source injection and pressure-only boundary damping paths were
removed from this recurrence. Reintroduce capabilities only after independent
qualification (issues #1241, #1242, #1244, #1258 and #1579). Draft source/time-step
PRs #1231–#1233 need reconciliation with this new contract, not blind merging.

## Remaining work

Separate the pressure-only state from the coupled solver's publicly exposed
velocity/density storage and statistics; audit checkpoint and thermal paths,
and introduce a capability-aware fallible output interface. Independently
qualify driven second-order propagation and absorbing boundaries before
expanding the supported domain. External k-Wave second-order parity remains
open.
