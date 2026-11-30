<a id="kw-sol-002"></a>

## KW-SOL-002 — Support arbitrary PSTD transform lengths [major] — blocked

priority: correctness; needs: none; scope: Kwavers PSTD / Apollo FFT backend; milestone: M-solvers-core

- Outcome: PSTD runs at 304, 380, and 408 samples match direct-DFT propagation in a linear homogeneous case.
- Blocker: Apollo owns the arbitrary-length kernels. Reopen when the Kwavers lock selects an Apollo revision with verified arbitrary-length coverage.
- Keep the provider responsible for choosing the transform route and reporting slower routes. Exercise the pinned implementation before changing any Kwavers call site.
- Earlier probes at the then-pinned Apollo 0.29.5 exercised the three lengths without a panic. The original report predates that probe. The current lock and efficiency coverage still need confirmation.
- Acceptance: compare the three PSTD runs to an independent direct-DFT reference and inspect the Apollo route evidence across lengths 2–1024.
