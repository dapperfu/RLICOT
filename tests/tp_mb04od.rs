//! TP-MB04OD: reference test from slicot/examples (TMB04OD.f, MB04OD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb04::mb04od;
use rlicot::types::Uplo;

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j}): {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_mb04od() {
    // UPLO = 'F' (A full), which the port spells Uplo::Lower.
    let mut r = mat![[3.0, 2.0, 1.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]];
    let mut a = mat![[2.0, 3.0, 1.0], [4.0, 6.0, 5.0]];
    let mut b = mat![[3.0, 2.0], [1.0, 3.0], [3.0, 2.0]];
    let mut c = mat![[1.0, 3.0], [3.0, 2.0]];
    mb04od(Uplo::Lower, r.as_mut(), a.as_mut(), b.as_mut(), c.as_mut()).unwrap();
    // TMB04OD zeroes the strict lower triangle of R before printing it.
    let r = Mat::from_fn(3, 3, |i, j| if i > j { 0.0 } else { r[(i, j)] });
    close(&r, &mat![[-5.3852, -6.6850, -4.6424], [0.0, -2.8828, -2.0694], [0.0, 0.0, -1.7793]]);
    close(&b, &mat![[-4.2710, -3.7139], [-0.1555, -2.1411], [-1.6021, 0.9398]]);
    close(&c, &mat![[0.5850, 1.0141], [-2.7974, -3.1162]]);
}
