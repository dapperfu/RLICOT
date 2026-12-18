//! TP-SB09MD: reference test from slicot/examples (TSB09MD.f, SB09MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb09::sb09md;

fn check(a: &Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((a[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j}) {} vs {}", a[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_sb09md() {
    // Columns read in Fortran order: (H(I,J), I = 1,NC), J = 1,N*NB.
    let h1 = mat![[1.3373, 0.6618, -0.4062, 0.9299], [0.1205, -0.3372, 1.6120, 0.7429]];
    let h2 = mat![[1.1480, 0.8843, -0.4616, 0.6028], [-0.1837, -0.4947, 1.4674, 0.9524]];
    let (ss, se, pre) = sb09md(2, 2, h1.as_ref(), h2.as_ref(), 0.0).unwrap();
    check(&ss, &mat![[1.9534, 1.3027], [2.6131, 0.6656]]);
    check(&se, &mat![[0.0389, 0.1565], [0.1134, 0.0687]]);
    check(&pre, &mat![[14.1125, 34.6607], [20.8363, 32.1262]]);
}
