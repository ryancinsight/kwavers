# Backlog / Strategy

[Atlas v1 dependency backlog and release checklist](docs/atlas-v1-handoffs.md)

- [patch] [#2373](https://github.com/ryancinsight/kwavers/issues/2373) shares the Core development version across eight packages. Verify each standalone test suite and keep test helpers out of production dependencies.

- [patch] Qualify the shared Gaia face measurements in Solver 8.0.2 ([#2365](https://github.com/ryancinsight/kwavers/issues/2365)). Track the independent interface quadrature and indexing contract in [#2366](https://github.com/ryancinsight/kwavers/issues/2366).

<a id="atlas-kwavers-hephaestus-vis-104"></a>- [ATLAS-KWAVERS-HEPHAESTUS-VIS-104](backlog/atlas-kwavers-hephaestus-vis-104.md) — Multi-field hand-off and fallback render entries have no value test [patch] — todo
<a id="kw-arch-036"></a>- [KW-ARCH-036](backlog/kw-arch-036.md) — Clinical-imaging dependency boundary [major] — todo
<a id="kw-arch-065"></a>- [KW-ARCH-065](backlog/kw-arch-065.md) — Consolidate optical transport in Hyperion [major] [arch] — todo
<a id="kw-bio-043"></a>- [KW-BIO-043](backlog/kw-bio-043.md) — Asclepius response ownership [arch] [major] — todo
<a id="kw-book-116"></a>- [KW-BOOK-116](backlog/kw-book-116.md) — Make the book gate execute a Rust oracle [patch] — todo
<a id="kw-book-ch29-residuals"></a>- [KW-BOOK-CH29-RESIDUALS](backlog/kw-book-ch29-residuals.md) — Chapter 29 figures 5 and 6 cannot be regenerated [patch] — todo
<a id="kw-ci-049"></a>- [KW-CI-049](backlog/kw-ci-049.md) — Align Apollo provider lock [patch] — todo
<a id="kw-ci-051"></a>- [KW-CI-051](backlog/kw-ci-051.md) — Remove obsolete deployment workflow [patch] — todo
<a id="kw-ci-unlocked-cargo-commands"></a>- [KW-CI-UNLOCKED-CARGO-COMMANDS](backlog/kw-ci-unlocked-cargo-commands.md) — Three kinds of cargo command in the workflows run without `--locked` [patch] — todo
<a id="kw-ci-053"></a>- [KW-CI-053](backlog/kw-ci-053.md) — Update GPU PSTD parity contract [patch] — todo
<a id="kw-ci-094"></a>- [KW-CI-094](backlog/kw-ci-094.md) — The recurseml check errors on itself and is permanently red [patch] — todo
<a id="kw-ci-apt-single-mirror"></a>- [KW-CI-APT-SINGLE-MIRROR](backlog/kw-ci-apt-single-mirror.md) — An unreachable apt source ends in a timeout, not an apt error [patch] [ci] — todo
<a id="kw-ci-classifier-residuals"></a>- [KW-CI-CLASSIFIER-RESIDUALS](backlog/kw-ci-classifier-residuals.md) — The changed-path classifier trusts a file list it does not check [patch] [ci] — todo
<a id="kw-ci-therapy-exclusive"></a>- [KW-CI-THERAPY-EXCLUSIVE](backlog/kw-ci-therapy-exclusive.md) — Four kwavers-therapy tests still run alone [patch] — todo
<a id="kw-ci-per-pr-matrix-starvation-2026-09-08"></a>- [KW-CI-PER-PR-MATRIX-STARVATION-2026-09-08](backlog/kw-ci-per-pr-matrix-starvation-2026-09-08.md) — Per-PR CI runs the scheduled matrix [patch] [ci] [perf] — todo
<a id="kw-ci-sccache-startup"></a>- [KW-CI-SCCACHE-STARTUP](backlog/kw-ci-sccache-startup.md) — A hosted job fails before compiling when the sccache server does not start [patch] — todo
<a id="kw-conf-long-parameter-lists"></a>- [KW-CONF-LONG-PARAMETER-LISTS](backlog/kw-conf-long-parameter-lists.md) — `implicit_stage_solve` takes nine parameters behind a workspace-wide `too_many_arguments` allow [patch] — todo
<a id="kw-conf-public-parameter-lists"></a>- [KW-CONF-PUBLIC-PARAMETER-LISTS](backlog/kw-conf-public-parameter-lists.md) — `kuji_images` and `compression_phase_outflux` take ten parameters in published crates [major] — blocked
<a id="kw-dep-039"></a>- [KW-DEP-039](backlog/kw-dep-039.md) — Make Gaia an Atlas-local dependency [patch] — todo
<a id="kw-dep-040"></a>- [KW-DEP-040](backlog/kw-dep-040.md) — Migrate first-party floors past Apollo 0.28 / Consus 0.2 [minor] — todo
<a id="kw-diag-037"></a>- [KW-DIAG-037](backlog/kw-diag-037.md) — Promote multimodal fusion to Diagnostics [major] — todo
<a id="kw-dop-045"></a>- [KW-DOP-045](backlog/kw-dop-045.md) — Signed pulsed-wave spectral Doppler [minor] — todo
<a id="kw-edition-2021-behind-current-2026-09-09"></a>- [KW-EDITION-2021-BEHIND-CURRENT-2026-09-09](backlog/kw-edition-2021-behind-current-2026-09-09.md) — 25 crates on edition 2021, resolver 2 [patch] — todo
<a id="kw-errors-docs-are-template-output-2026-09-09"></a>- [KW-ERRORS-DOCS-ARE-TEMPLATE-OUTPUT-2026-09-09](backlog/kw-errors-docs-are-template-output-2026-09-09.md) — 300 functions document an error they cannot return [patch] — todo
<a id="kw-gpu-060"></a>- [KW-GPU-060](backlog/kw-gpu-060.md) — Hephaestus backend-kernel ownership [major] — todo
<a id="kw-gpu-061"></a>- [KW-GPU-061](backlog/kw-gpu-061.md) — Extend GPU PSTD FFT lattice [minor] — todo
<a id="kw-gpu-062"></a>- [KW-GPU-062](backlog/kw-gpu-062.md) — GPU PSTD peak-pressure output [major] — todo
<a id="kw-gpu-teardown"></a>- [KW-GPU-TEARDOWN](backlog/kw-gpu-teardown.md) — Dissolve the remaining internal `kwavers/src` into the layered crates [arch] — todo
<a id="kw-img-045"></a>- [KW-IMG-045](backlog/kw-img-045.md) — Frame-resolved physical I/Q ensemble [minor] — todo
<a id="kw-img-046"></a>- [KW-IMG-046](backlog/kw-img-046.md) — Triplet-pulse cavitation-bubble imaging [minor] — todo
<a id="kw-img-050"></a>- [KW-IMG-050](backlog/kw-img-050.md) — Absolute-magnitude gap in the corrected Kuji metric (simulated reductions ≈ 2.4–2.7 vs the paper's large experimental reductions) [minor] — blocked
<a id="kw-img-051"></a>- [KW-IMG-051](backlog/kw-img-051.md) — Coherent DAS fails on smooth volume-scattering tissue models (medium caveat for the corrected metrics) [minor] — blocked
<a id="kw-img-052"></a>- [KW-IMG-052](backlog/kw-img-052.md) — Representation benchmark for the triplet-pulse replicas (Kuji K1–K6, Iwasaki I1–I4) [minor] — blocked
<a id="kw-img-053"></a>- [KW-IMG-053](backlog/kw-img-053.md) — Iwasaki replica data requirements (four-phase acquisition; interface-free numerator) [minor] — blocked
<a id="kw-img-054"></a>- [KW-IMG-054](backlog/kw-img-054.md) — Transmit-time models (TxModel) for the corrected metrics' DAS [minor] — blocked
<a id="kw-med-abs-001"></a>- [KW-MED-ABS-001](backlog/kw-med-abs-001.md) — Medium absorption storage-units divergence (Rust source vs pykwavers wheel) [minor] — blocked
<a id="kw-img-055"></a>- [KW-IMG-055](backlog/kw-img-055.md) — PNP indexing estimator: replace max|p| (E0) with windowed true PNP (E1) [minor] — blocked
<a id="kw-img-056"></a>- [KW-IMG-056](backlog/kw-img-056.md) — Tissue-model backscatter level is uncalibrated: K1 is bracketed, not adjudicated [major] — blocked
<a id="kw-img-058"></a>- [KW-IMG-058](backlog/kw-img-058.md) — Recover the Stage 1 RF archive behind the Stage 2 prototype parity test [patch] — blocked
<a id="kw-phys-012"></a>- [KW-PHYS-012](backlog/kw-phys-012.md) — Yoshida count-changing state-change law under interleaved HIFU pulses (open) [patch] — todo
<a id="kw-integration-test-binaries"></a>- [KW-INTEGRATION-TEST-BINARIES](backlog/kw-integration-test-binaries.md) — kwavers integration tests link one binary per file: 89 targets, 81 on the push gate [patch] [perf] — todo
<a id="kw-lint-1"></a>- [KW-LINT-1](backlog/kw-lint-1.md) — Burn down the clippy debt baseline [patch] — todo
<a id="kw-manifest-implementation-2026-09-09"></a>- [KW-MANIFEST-IMPLEMENTATION-2026-09-09](backlog/kw-manifest-implementation-2026-09-09.md) — Reduce the implementation-bearing manifests [patch] [arch] — todo
<a id="kw-mat-043"></a>- [KW-MAT-043](backlog/kw-mat-043.md) — Direct FWI L-BFGS provider ownership [patch] [arch] — todo
<a id="kw-py-uvlock-stale-2026-09-21"></a>- [KW-PY-UVLOCK-STALE-2026-09-21](backlog/kw-py-uvlock-stale-2026-09-21.md) — The Python dev lockfile is stale against its own pyproject [patch] — todo
<a id="kw-ray-040"></a>- [KW-RAY-040](backlog/kw-ray-040.md) — Layered focus-path contract [minor] — todo
<a id="kw-sim-test-compile-graph"></a>- [KW-SIM-TEST-COMPILE-GRAPH](backlog/kw-sim-test-compile-graph.md) — Reduce simulation test build latency [patch] [perf] — todo
<a id="kw-sol-001"></a>- [KW-SOL-001](backlog/kw-sol-001.md) — PSTD exponential instability at NY=768 observed via the Python bindings (reproduction in the Rust solver required) [patch] — todo
<a id="kw-sol-002"></a>- [KW-SOL-002](backlog/kw-sol-002.md) — Support arbitrary PSTD transform lengths [major] — blocked
<a id="kw-vis-105"></a>- [KW-VIS-105](backlog/kw-vis-105.md) — Visualization renderer ignores the field type, and engine tests leave four behaviours unpinned [patch] — todo
<a id="kwavers-aeq-met-66"></a>- [KWAVERS-AEQ-MET-66](backlog/kwavers-aeq-met-66.md) — Type thermal-diffusion quantities [major] [arch] — blocked
<a id="kwavers-aeq-met-69"></a>- [KWAVERS-AEQ-MET-69](backlog/kwavers-aeq-met-69.md) — Type B-mode scan-conversion geometry [major] [arch] — todo
<a id="kwavers-aeq-met-flex"></a>- [KWAVERS-AEQ-MET-FLEX](backlog/kwavers-aeq-met-flex.md) — Type the flexible-array dynamic metrics [arch] [major] — todo
<a id="kw-examples-oversized-923"></a>- [KW-EXAMPLES-OVERSIZED-923](backlog/kw-examples-oversized-923.md) — Examples and tests grown or touched by #923 stay over the 500-line target [patch] — todo
<a id="kw-gpu-host-tests-unrun"></a>- [KW-GPU-HOST-TESTS-UNRUN](backlog/kw-gpu-host-tests-unrun.md) — kwavers-gpu device tests pass silently on an adapter-less runner [patch] — todo
<a id="kw-gpu-device-error-substitute"></a>- [KW-GPU-DEVICE-ERROR-SUBSTITUTE](backlog/kw-gpu-device-error-substitute.md) — Every regression in which the GPU PSTD provider returns an error after device acquisition needs an adapter [patch] — todo
<a id="kw-swe-clamp-test-residuals"></a>- [KW-SWE-CLAMP-TEST-RESIDUALS](backlog/kw-swe-clamp-test-residuals.md) — No workflow test command here selects the SWE integration test, and two clamp-test thresholds are underived [patch] — todo
<a id="kw-board-offset-statuses"></a>- [KW-BOARD-OFFSET-STATUSES](backlog/kw-board-offset-statuses.md) — 14 entries moved to `todo` from off-set statuses must name their open acceptance clause with a witness, or be closed [patch] — todo
<a id="kw-gpu-adapter-field-states"></a>- [KW-GPU-ADAPTER-FIELD-STATES](backlog/kw-gpu-adapter-field-states.md) — GPU PSTD adapter accessor docs name no value before a batch, and the Rustdoc of `pressure_field` is contradicted after a peak run [patch] — todo
<a id="kw-gpu-unpinned-refusal-fallback"></a>- [KW-GPU-UNPINNED-REFUSAL-FALLBACK](backlog/kw-gpu-unpinned-refusal-fallback.md) — A Leto fall-back on GPU PSTD provider errors other than the pinned refusals fails no test [patch] — todo
<a id="kw-ci-semver-not-run"></a>- [KW-CI-SEMVER-NOT-RUN](backlog/kw-ci-semver-not-run.md) — No hosted run compares a public surface when a change lands [patch] — todo
<a id="kw-dep-eunomia-requirement-lag"></a>- [KW-DEP-EUNOMIA-REQUIREMENT-LAG](backlog/kw-dep-eunomia-requirement-lag.md) — The Eunomia requirement admits no version its repository now holds [patch] — todo
<a id="kw-gpu-pstd-buffer-request"></a>- [KW-GPU-PSTD-BUFFER-REQUEST](backlog/kw-gpu-pstd-buffer-request.md) — GPU PSTD requests a 128 MiB buffer limit whatever the adapter supports [minor] — todo
<a id="kwavers-aeq-met-70"></a>- [KWAVERS-AEQ-MET-70](backlog/kwavers-aeq-met-70.md) — Inventory raw public metrics in the remaining transducer families [arch] — todo
<a id="kw-ci-ubuntu-latest-unpinned"></a>- [KW-CI-UBUNTU-LATEST-UNPINNED](backlog/kw-ci-ubuntu-latest-unpinned.md) — 23 workflow jobs and one wheel-smoke matrix cell run on the moving `ubuntu-latest` image [patch] [ci] — todo
<a id="kw-fdtd-avx512-doc"></a>- [KW-FDTD-AVX512-DOC](backlog/kw-fdtd-avx512-doc.md) — The FDTD solver doc and a standing fact advertise AVX-512 kernels that were deleted [patch] — todo
<a id="kw-fdtd-sigma-test-slow"></a>- [KW-FDTD-SIGMA-TEST-SLOW](backlog/kw-fdtd-sigma-test-slow.md) — The FDTD sigma-factor test runs at two thirds of its 60 s bound in a parallel run [patch] [perf] — todo
<a id="kw-nextest-exclusive-remainder"></a>- [KW-NEXTEST-EXCLUSIVE-REMAINDER](backlog/kw-nextest-exclusive-remainder.md) — Root-package binaries and `ci` overrides still hold nextest slots exclusively, and the 25 m bound is underived [patch] [ci] — todo
<a id="kw-unc-morris-saltelli"></a>- [KW-UNC-MORRIS-SALTELLI](backlog/kw-unc-morris-saltelli.md) — Sensitivity analysis offers correlation screening only, while the provider now has the Morris and Saltelli estimators [minor] — todo
<a id="kw-ci-doctests-one-package"></a>- [KW-CI-DOCTESTS-ONE-PACKAGE](backlog/kw-ci-doctests-one-package.md) — No hosted job or push gate runs the doctests of any package but `kwavers` [patch] [ci] — todo
<a id="kw-hook-nextest-config-ungated"></a>- [KW-HOOK-NEXTEST-CONFIG-UNGATED](backlog/kw-hook-nextest-config-ungated.md) — A push changing only `.config/nextest.toml` passes the pre-push hook with no package gated [patch] [ci] — todo
<a id="kw-py-hybrid-refused"></a>- [KW-PY-HYBRID-REFUSED](backlog/kw-py-hybrid-refused.md) — Python callers offer a Hybrid solver that `Simulation.run` refuses [patch] — todo
<a id="kw-sim-sensor-mask-doc"></a>- [KW-SIM-SENSOR-MASK-DOC](backlog/kw-sim-sensor-mask-doc.md) — The Rustdoc of `SimulationRunRequest::sensor_mask` says no sensors are requested by `None`, which is false beside `transducer_ordered_indices` [patch] — todo
<a id="kwavers-stable-qualification"></a>- [KWAVERS-STABLE-QUALIFICATION](backlog/kwavers-stable-qualification.md) — kwavers stable-release qualification [patch] — todo
<a id="kw-athena-damped-lsqr"></a>- [KW-ATHENA-DAMPED-LSQR](backlog/kw-athena-damped-lsqr.md) — Damped LSQR results and tests are unchecked against the athena damping-rotation fix [patch] — blocked
<a id="kw-board-gap-audit-budget"></a>- [KW-BOARD-GAP-AUDIT-BUDGET](backlog/kw-board-gap-audit-budget.md) — gap_audit.md holds 4,365 lines against a 1,000-line board budget [patch] — todo
<a id="kw-board-schema-residuals"></a>- [KW-BOARD-SCHEMA-RESIDUALS](backlog/kw-board-schema-residuals.md) — Two items fail the board schema and one needs an id no board holds [patch] — todo
<a id="kw-verif-louisnard-checked-refusals"></a>- [KW-VERIF-LOUISNARD-CHECKED-REFUSALS](backlog/kw-verif-louisnard-checked-refusals.md) — Six refusals of the checked Louisnard-Gomez law are asserted only as `Err` [patch] — todo
