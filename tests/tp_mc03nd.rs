//! TP-MC03ND: reference test from slicot/examples (TMC03ND.f, MC03ND.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mc03::mc03nd;

/// Sign that best maps column `j` of `x` onto column `j` of `e`. A nullspace
/// basis is unique only up to the sign of each vector: the published .res
/// and the Fortran built against the installed LAPACK differ by exactly
/// such signs, so the check is made modulo one sign per basis vector.
fn sign(x: &Mat<f64>, e: &Mat<f64>, j: usize) -> f64 {
    let d: f64 = (0..e.nrows()).map(|i| x[(i, j)] * e[(i, j)]).sum();
    if d < 0.0 { -1.0 } else { 1.0 }
}

#[test]
fn tp_mc03nd() {
    let p0 = mat![[2.0, 2.0, 0.0, 3.0], [0.0, 4.0, 0.0, 6.0], [8.0, 8.0, 0.0, 12.0], [0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 0.0, 3.0]];
    let p1 = mat![[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 2.0, 0.0], [4.0, 0.0, 4.0, 0.0], [2.0, 2.0, 0.0, 3.0], [3.0, 2.0, 1.0, 3.0]];
    let p2 = mat![[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]];
    let r = mc03nd(5, 4, &[p0.as_ref(), p1.as_ref(), p2.as_ref()], 0.0).unwrap();
    assert_eq!(r.dk, 1);
    let nullsp = mat![[0.0, 0.0, 0.0], [0.8321, 0.0, -0.1538], [0.0, 1.0, 0.0], [-0.5547, 0.0, -0.2308]];
    assert_eq!((r.nullsp.nrows(), r.nullsp.ncols()), (4, 3));
    for j in 0..3 {
        let s = sign(&r.nullsp, &nullsp, j);
        for i in 0..4 {
            assert!((s * r.nullsp[(i, j)] - nullsp[(i, j)]).abs() < 5e-5, "NULLSP({i},{j}) = {}", r.nullsp[(i, j)]);
        }
    }
    // KER(i, j, k): element (i,j) of K(k-1); one sign per basis column j.
    let k0 = mat![[0.0, 0.0], [0.83, 0.0], [0.0, 1.0], [-0.55, 0.0]];
    let k1 = mat![[0.0, 0.0], [0.0, -0.15], [0.0, 0.0], [0.0, -0.23]];
    assert_eq!(r.ker.len(), 2);
    for j in 0..2 {
        let s = sign(&r.ker[0], &k0, j) * if k0.col(j).norm_l2() == 0.0 { 0.0 } else { 1.0 }
            + sign(&r.ker[1], &k1, j) * if k0.col(j).norm_l2() == 0.0 { 1.0 } else { 0.0 };
        for (k, e) in [&k0, &k1].iter().enumerate() {
            for i in 0..4 {
                assert!((s * r.ker[k][(i, j)] - e[(i, j)]).abs() < 5e-3, "KER({i},{j},{k}) = {}", r.ker[k][(i, j)]);
            }
        }
    }
}
