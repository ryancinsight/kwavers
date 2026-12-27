//! Diagonal-routing geometry guards for unit-test coverage (production logic lives in `electra_board`).

#[cfg(test)]
use crate::geom::dist_point_seg;
#[cfg(test)]
use crate::route::grid::{Grid, NodeId};

#[cfg(test)]
pub(super) const DIAGONAL_VIA_CLEARANCE_BUDGET_NM: i64 = 435_000;

#[cfg(test)]
const NO_OWNER: i32 = -1;

#[cfg(test)]
pub(super) fn via_clips_foreign_diagonal_track(
    grid: &Grid,
    v: (usize, usize, usize),
    net_id: i32,
    budget_nm: i64,
) -> bool {
    let (cx, cy, cl) = v;
    let spec = grid.spec();
    if cl >= spec.nlayers {
        return false;
    }
    let nx = spec.nx as i64;
    let ny = spec.ny as i64;
    let cx_i = cx as i64;
    let cy_i = cy as i64;
    let pairs = [
        (cx_i - 1, cy_i, cx_i, cy_i + 1),
        (cx_i, cy_i + 1, cx_i + 1, cy_i),
        (cx_i + 1, cy_i, cx_i, cy_i - 1),
        (cx_i, cy_i - 1, cx_i - 1, cy_i),
    ];
    for (ax, ay, bx, by) in pairs {
        if ax < 0 || bx < 0 || ay < 0 || by < 0 || ax >= nx || bx >= nx || ay >= ny || by >= ny {
            continue;
        }
        let n_a = NodeId(spec.node_index(ax as usize, ay as usize, cl));
        let n_b = NodeId(spec.node_index(bx as usize, by as usize, cl));
        let owner_a = grid.owner(n_a);
        let owner_b = grid.owner(n_b);
        if owner_a == NO_OWNER || owner_b == NO_OWNER || owner_a != owner_b || owner_a == net_id {
            continue;
        }
        let p_a = spec.point_of(ax as usize, ay as usize);
        let p_b = spec.point_of(bx as usize, by as usize);
        let p_col = spec.point_of(cx, cy);
        let d_nm = dist_point_seg(p_col, p_a, p_b) as i64;
        if d_nm < budget_nm {
            return true;
        }
    }
    false
}
