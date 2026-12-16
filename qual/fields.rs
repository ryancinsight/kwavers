use cfd_2d::solvers::{
    bifurcation_flow::{BifurcationGeometry, BifurcationSolver2D},
    ns_fvm::{BloodModel, NavierStokesSolver2D, SIMPLEConfig, StaggeredGrid2D},
    venturi_flow::VenturiGeometry,
};
use std::io::Write;
fn main() {
    for fork in [false, true] {
        let (nx, ny) = if fork { (50, 30) } else { (64, 24) };
        let blood = BloodModel::Newtonian(0.0035_f64);
        let config = SIMPLEConfig {
            max_iterations: 5000,
            tolerance: 1e-6,
            alpha_u: 0.5,
            alpha_p: 0.2,
            ..Default::default()
        };
        let mut solver = if fork {
            let g = BifurcationGeometry::new_symmetric(0.001, 0.002, 0.0007, 0.002, 0.5);
            BifurcationSolver2D::new(g, blood, 1060., nx, ny, config).ns_solver
        } else {
            let g = VenturiGeometry::new(0.001, 0.0005, 0.001, 0.001, 0.001, 0.002, 0.001);
            let grid = StaggeredGrid2D::new(nx, ny, g.total_length(), g.w_inlet);
            let mut s = NavierStokesSolver2D::new(grid, blood, 1060., config);
            for i in 0..nx {
                for j in 0..ny {
                    s.field.mask[(i, j)] =
                        g.contains(s.grid.x_center(i), s.grid.y_center(j) - 0.0005);
                }
            }
            s
        };
        let name = if fork { "fork" } else { "venturi" };
        let r = solver.solve(if fork { 0.1 } else { 0.15 }).unwrap();
        let f = &solver.field;
        let flux = |i: usize| {
            (0..ny)
                .filter(|&j| f.mask[(i.min(nx - 1), j)] && f.mask[(i.saturating_sub(1), j)])
                .map(|j| f.u[(i, j)] * solver.grid.dy)
                .sum::<f64>()
        };
        let inlet = flux(0);
        let mismatch = (0..=nx)
            .map(|i| (flux(i) / inlet - 1.).abs())
            .fold(0., f64::max);
        let upper = (ny / 2..ny)
            .filter(|&j| f.mask[(nx - 1, j)])
            .map(|j| f.u[(nx, j)] * solver.grid.dy)
            .sum::<f64>();
        println!(
            "{name} converged={} iterations={} residual={:.6e} inlet={inlet:.8e} outlet={:.8e} max_relative_flux_error={mismatch:.6e} upper_fraction={:.6}",
            r.converged,
            r.iterations,
            r.residual,
            flux(nx),
            upper / flux(nx)
        );
        let mut file = std::fs::File::create(format!("{name}.csv")).unwrap();
        writeln!(file, "i,j,fluid,u,v").unwrap();
        for j in 0..ny {
            for i in 0..nx {
                let u = 0.5 * (f.u[(i, j)] + f.u[(i + 1, j)]);
                let v = 0.5 * (f.v[(i, j)] + f.v[(i, j + 1)]);
                writeln!(file, "{i},{j},{},{u},{v}", f.mask[(i, j)] as u8).unwrap();
            }
        }
    }
}
