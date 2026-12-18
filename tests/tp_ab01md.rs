//! TP-AB01MD: reference test from slicot/examples (TAB01MD.f, AB01MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{col, mat, Mat};
use rlicot::a::ab01::{ab01md, Ab01mdJobz};

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}

#[test]
fn tp_ab01md() {
    let mut a = mat![[1.0, 2.0, 0.0], [4.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut b = col![1.0, 0.0, 1.0];
    let r = ab01md(Ab01mdJobz::Identity, a.as_mut(), b.as_mut(), 0.0).unwrap();
    assert_eq!(r.ncont, 3);
    close(&a, &mat![[1.0, 1.4142, 0.0], [2.8284, -1.0, 2.8284], [0.0, 1.4142, 1.0]]);
    close(&b.as_mat().to_owned(), &mat![[-1.4142], [0.0], [0.0]]);
    close(&r.z, &mat![[-0.7071, 0.0, -0.7071], [0.0, -1.0, 0.0], [-0.7071, 0.0, 0.7071]]);
}
