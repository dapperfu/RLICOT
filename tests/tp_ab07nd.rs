//! TP-AB07ND: reference test from slicot/examples (TAB07ND.f, AB07ND.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab07::ab07nd;

fn check(x: &Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}

#[test]
fn tp_ab07nd() {
    let mut a = mat![[1.0, 2.0, 0.0], [4.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut b = mat![[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]];
    let mut c = mat![[0.0, 1.0, -1.0], [0.0, 0.0, 1.0]];
    let mut d = mat![[4.0, 0.0], [0.0, 1.0]];
    let (_, warn) = ab07nd(a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()).unwrap();
    assert!(!warn);
    check(&a, &mat![[1.0, 1.75, 0.25], [4.0, -1.0, -1.0], [0.0, -0.25, 1.25]]);
    check(&b, &mat![[-0.25, 0.0], [0.0, -1.0], [-0.25, 0.0]]);
    check(&c, &mat![[0.0, 0.25, -0.25], [0.0, 0.0, 1.0]]);
    check(&d, &mat![[0.25, 0.0], [0.0, 1.0]]);
}
