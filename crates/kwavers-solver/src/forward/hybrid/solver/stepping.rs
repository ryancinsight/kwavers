use super::HybridSolver;
use kwavers_core::error::KwaversResult;

impl HybridSolver {
    /// Perform a single time step of the `Solver`-trait path.
    ///
    /// Runs the same step as [`HybridSolver::update`] on the solver's own wave
    /// fields, with the sources registered through `Solver::add_source`, at
    /// `t = n·Δt` with the PSTD sub-solver's `Δt`. Sources are injected once
    /// into the assembled fields and never into the sub-solvers' own source
    /// handlers, so both paths source every region type identically (#1423).
    /// # Errors
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    pub fn step_forward(&mut self) -> KwaversResult<()> {
        let t = self.time_step as f64 * self.pstd_solver.config.dt;
        let mut fields = std::mem::replace(
            &mut self.fields,
            kwavers_field::wave::WaveFields::new((0, 0, 0)),
        );
        let sources = std::mem::take(&mut self.sources);
        let stepped = self.advance(&mut fields, &sources, t);
        self.fields = fields;
        self.sources = sources;
        stepped?;
        self.time_step += 1;
        Ok(())
    }
}
