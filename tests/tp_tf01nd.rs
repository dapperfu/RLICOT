//! TP-TF01ND: reference test from slicot/examples (TTF01ND.f, TF01ND.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{Col, Mat};
use rlicot::t::tf01::tf01nd;
use rlicot::types::Uplo;

fn colmajor(r: usize, c: usize, v: &[f64]) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| v[i + j * r])
}

#[test]
fn tp_tf01nd() {
    let a = colmajor(3, 3, &[0.0, -0.07, 0.0, 1.0, 0.8, -0.15, 0.0, 0.0, 0.5]);
    let b = colmajor(3, 2, &[0.0, 2.0, 1.0, -1.0, -0.1, 1.0]);
    let c = colmajor(2, 3, &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
    let d = colmajor(2, 2, &[1.0, 0.5, 0.0, 0.5]);
    let mut x = Col::from_fn(3, |_| 1.0);
    let u = colmajor(2, 10, &[
        -0.6922, -1.4934, 0.3081, -2.7726, 2.0039, 0.2614, -0.9160, -0.6030, 1.2556, 0.2951,
        -1.5734, 1.5639, -0.9942, 1.8957, 0.8988, 0.4118, -1.4893, -0.9344, 1.2506, -0.0701,
    ]);
    let expected = [
        [0.3078, -0.0928], [-1.5275, 1.2611], [-1.3026, 3.4002], [-0.3512, -0.7060], [-0.5922, 5.4532],
        [-1.1693, 1.1846], [-1.3029, 2.2286], [1.7529, -1.9534], [0.6793, -4.4965], [-0.0349, 1.1654],
    ];
    let mut y = Mat::<f64>::zeros(2, 10);
    tf01nd(Uplo::Upper, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), x.as_mut(), y.as_mut()).unwrap();
    for k in 0..10 {
        for i in 0..2 {
            assert!((y[(i, k)] - expected[k][i]).abs() < 5.0001e-5, "y({i},{k}) = {}", y[(i, k)]);
        }
    }
}
