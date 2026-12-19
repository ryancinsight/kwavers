//! Test meshes for the boundary-element tests.

/// Unit icosphere subdivided `level` times (vertices on the unit sphere,
/// faces wound counter-clockwise seen from outside).
pub(crate) fn icosphere(level: usize) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let t = (1.0 + 5.0f64.sqrt()) / 2.0;
    let raw = [
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ];
    let unit = |p: [f64; 3]| {
        let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        [p[0] / l, p[1] / l, p[2] / l]
    };
    let mut nodes: Vec<[f64; 3]> = raw.iter().map(|&p| unit(p)).collect();
    let mut faces: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..level {
        let mut midpoints = std::collections::HashMap::new();
        let mut mid = |a: usize, b: usize, nodes: &mut Vec<[f64; 3]>| {
            *midpoints.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let (pa, pb) = (nodes[a], nodes[b]);
                nodes.push(unit([pa[0] + pb[0], pa[1] + pb[1], pa[2] + pb[2]]));
                nodes.len() - 1
            })
        };
        let mut refined = Vec::with_capacity(faces.len() * 4);
        for [a, b, c] in faces {
            let ab = mid(a, b, &mut nodes);
            let bc = mid(b, c, &mut nodes);
            let ca = mid(c, a, &mut nodes);
            refined.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        faces = refined;
    }
    (nodes, faces)
}

/// Surface of the cube [−½, ½]³ with `n` × `n` squares per face, each split
/// into two triangles wound counter-clockwise seen from outside: a closed
/// mesh with sharp edges and corners (interior solid angle π/2 at the
/// corners, Ω/4π = ⅛).
pub(crate) fn cube(n: usize) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let mut index = std::collections::HashMap::new();
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut node = |g: [usize; 3]| {
        *index.entry(g).or_insert_with(|| {
            nodes.push(g.map(|c| c as f64 / n as f64 - 0.5));
            nodes.len() - 1
        })
    };
    let mut faces = Vec::with_capacity(12 * n * n);
    for axis in 0..3 {
        let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
        for side in [0, n] {
            for i in 0..n {
                for j in 0..n {
                    let mut corner = |a: usize, b: usize| {
                        let mut g = [0; 3];
                        g[axis] = side;
                        g[u] = a;
                        g[w] = b;
                        node(g)
                    };
                    let (c00, c10) = (corner(i, j), corner(i + 1, j));
                    let (c11, c01) = (corner(i + 1, j + 1), corner(i, j + 1));
                    // e_u × e_w = e_axis: counter-clockwise in (u, w) faces
                    // +axis, so the side at 0 is wound the other way.
                    if side == n {
                        faces.extend([[c00, c10, c11], [c00, c11, c01]]);
                    } else {
                        faces.extend([[c00, c11, c10], [c00, c01, c11]]);
                    }
                }
            }
        }
    }
    (nodes, faces)
}
