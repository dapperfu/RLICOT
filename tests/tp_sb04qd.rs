//! TP-SB04QD: reference test from slicot/examples (TSB04QD.f, SB04QD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb04::sb04qd;

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j}) {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_sb04qd() {
    let mut a = mat![[1.0, 2.0, 3.0], [6.0, 7.0, 8.0], [9.0, 2.0, 3.0]];
    let mut b = mat![[7.0, 2.0, 3.0], [2.0, 1.0, 2.0], [3.0, 4.0, 1.0]];
    let mut c = mat![[271.0, 135.0, 147.0], [923.0, 494.0, 482.0], [578.0, 383.0, 287.0]];
    let z = sb04qd(a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
    close(&c, &mat![[2.0, 3.0, 6.0], [4.0, 7.0, 1.0], [5.0, 3.0, 2.0]]);
    close(&z, &mat![[0.8337, 0.5204, -0.1845], [0.3881, -0.7900, -0.4746], [0.3928, -0.3241, 0.8606]]);
}
