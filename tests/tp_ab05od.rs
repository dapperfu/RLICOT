//! TP-AB05OD: reference test from slicot/examples (TAB05OD.f, AB05OD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab05::ab05od;

fn check(got: &Mat<f64>, exp: &Mat<f64>, what: &str) {
    assert_eq!((got.nrows(), got.ncols()), (exp.nrows(), exp.ncols()), "{what} shape");
    for i in 0..exp.nrows() {
        for j in 0..exp.ncols() {
            assert!((got[(i, j)] - exp[(i, j)]).abs() < 5e-5, "{what}({i},{j})");
        }
    }
}

#[test]
fn tp_ab05od() {
    let a1 = mat![[1.0, 0.0, -1.0], [0.0, -1.0, 1.0], [1.0, 1.0, 2.0]];
    let b1 = mat![[1.0, 2.0], [1.0, 0.0], [0.0, 1.0]];
    let c1 = mat![[3.0, -2.0, 1.0], [0.0, 1.0, 0.0]];
    let d1 = mat![[1.0, 0.0], [0.0, 1.0]];
    let a2 = mat![[-3.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, -1.0, 2.0]];
    let b2 = mat![[0.0, 1.0], [-1.0, 0.0], [0.0, 2.0]];
    let c2 = mat![[1.0, 1.0, 0.0], [1.0, 1.0, -1.0]];
    let d2 = mat![[1.0, 1.0], [0.0, 1.0]];
    let (a, b, c, d) = ab05od(
        1.0, a1.as_ref(), b1.as_ref(), c1.as_ref(), d1.as_ref(),
        a2.as_ref(), b2.as_ref(), c2.as_ref(), d2.as_ref(),
    )
    .unwrap();
    check(&a, &mat![[1.0, 0.0, -1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -3.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, -1.0, 2.0]], "A");
    check(&b, &mat![[1.0, 2.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 2.0]], "B");
    check(&c, &mat![[3.0, -2.0, 1.0, 1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0, 1.0, -1.0]], "C");
    check(&d, &mat![[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]], "D");
}
