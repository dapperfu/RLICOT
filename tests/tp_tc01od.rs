//! TP-TC01OD: reference test from slicot/examples (TTC01OD.f, TC01OD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::Mat;
use rlicot::t::tc01::{Leri, tc01od};

/// Build INDLIM coefficient matrices from data read as (((X(I,J,K),K),J),I).
fn coeffs(r: usize, c: usize, kl: usize, v: &[f64]) -> Vec<Mat<f64>> {
    (0..kl).map(|k| Mat::from_fn(r, c, |i, j| v[(i * c + j) * kl + k])).collect()
}

#[test]
fn tp_tc01od() {
    let pd = [2.0, 3.0, 1.0, 4.0, -1.0, -1.0, 5.0, 7.0, -6.0, 3.0, 2.0, 2.0];
    let qd = [6.0, -1.0, 5.0, 1.0, 7.0, 5.0, 1.0, 1.0, 1.0, 4.0, 1.0, -1.0];
    let mut p = coeffs(2, 2, 3, &pd);
    let mut q = coeffs(2, 2, 3, &qd);
    tc01od(Leri::Left, &mut p, &mut q).unwrap();
    // .res: element (i,j) of the dual system, coefficients k = 1..3.
    let pres = [[[2.0, 3.0, 1.0], [5.0, 7.0, -6.0]], [[4.0, -1.0, -1.0], [3.0, 2.0, 2.0]]];
    let qres = [[[6.0, -1.0, 5.0], [1.0, 1.0, 1.0]], [[1.0, 7.0, 5.0], [4.0, 1.0, -1.0]]];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..3 {
                assert!((p[k][(i, j)] - pres[i][j][k]).abs() < 5e-3);
                assert!((q[k][(i, j)] - qres[i][j][k]).abs() < 5e-3);
            }
        }
    }
}
