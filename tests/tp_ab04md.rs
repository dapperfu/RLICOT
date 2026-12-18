//! TP-AB04MD: reference test from slicot/examples (TAB04MD.f, AB04MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab04::ab04md;
use rlicot::types::Dico;

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}

#[test]
fn tp_ab04md() {
    let mut a = mat![[1.0, 0.5], [0.5, 1.0]];
    let mut b = mat![[0.0, 1.0], [-1.0, 0.0]];
    let mut c = mat![[-1.0, 0.0], [0.0, 1.0]];
    let mut d = mat![[1.0, 0.0], [0.0, -1.0]];
    ab04md(Dico::Continuous, 1.0, 1.0, a.as_mut(), b.as_mut(), c.as_mut(), d.as_mut()).unwrap();
    close(&a, &mat![[-1.0, -4.0], [-4.0, -1.0]]);
    close(&b, &mat![[2.8284, 0.0], [0.0, -2.8284]]);
    close(&c, &mat![[0.0, 2.8284], [-2.8284, 0.0]]);
    close(&d, &mat![[-1.0, 0.0], [0.0, -3.0]]);
}
