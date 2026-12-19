//! TP-SB04MD: reference test from slicot/examples (TSB04MD.f, SB04MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb04::sb04md;

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j}) {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_sb04md() {
    let mut a = mat![[2.0, 1.0, 3.0], [0.0, 2.0, 1.0], [6.0, 1.0, 2.0]];
    let mut b = mat![[2.0, 1.0], [1.0, 6.0]];
    let mut c = mat![[2.0, 1.0], [1.0, 4.0], [0.0, 5.0]];
    let z = sb04md(a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
    close(&c, &mat![[-2.7685, 0.5498], [-1.0531, 0.6865], [4.5257, -0.4389]]);
    close(&z, &mat![[-0.9732, -0.2298], [0.2298, -0.9732]]);
}
