//! TP-AB07MD: reference test from slicot/examples (TAB07MD.f, AB07MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab07::ab07md;

fn check(x: &Mat<f64>, e: &Mat<f64>) {
    assert_eq!(x.shape(), e.shape());
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}

#[test]
fn tp_ab07md() {
    let mut a = mat![[1.0, 2.0, 0.0], [4.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    let b = mat![[1.0], [0.0], [1.0]];
    let c = mat![[0.0, 1.0, -1.0], [0.0, 0.0, 1.0]];
    let d = mat![[0.0], [1.0]];
    let r = ab07md(a.as_mut(), b.as_ref(), c.as_ref(), Some(d.as_ref())).unwrap();
    check(&a, &mat![[1.0, 4.0, 0.0], [2.0, -1.0, 0.0], [0.0, 0.0, 1.0]]);
    check(&r.b, &mat![[0.0, 0.0], [1.0, 0.0], [-1.0, 1.0]]);
    check(&r.c, &mat![[1.0, 0.0, 1.0]]);
    check(&r.d.unwrap(), &mat![[0.0, 1.0]]);
}
