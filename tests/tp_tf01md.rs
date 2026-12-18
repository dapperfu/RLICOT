//! TP-TF01MD: reference test from slicot/examples (TTF01MD.f, TF01MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{Col, Mat};
use rlicot::t::tf01::tf01md;

/// Column-major matrix, as the example program reads it.
fn cm(r: usize, c: usize, v: &[f64]) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| v[i + j * r])
}

#[test]
fn tp_tf01md() {
    let a = cm(3, 3, &[0.0, -0.07, 0.015, 1.0, 0.8, -0.15, 0.0, 0.0, 0.5]);
    let b = cm(3, 2, &[0.0, 2.0, 1.0, -1.0, -0.1, 1.0]);
    let c = cm(2, 3, &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
    let d = cm(2, 2, &[1.0, 0.5, 0.0, 0.5]);
    let mut x = Col::from_fn(3, |_| 1.0);
    let u = cm(
        2,
        10,
        &[
            -0.6922, -1.4934, 0.3081, -2.7726, 2.0039, 0.2614, -0.9160, -0.6030, 1.2556, 0.2951, -1.5734, 1.5639,
            -0.9942, 1.8957, 0.8988, 0.4118, -1.4893, -0.9344, 1.2506, -0.0701,
        ],
    );
    let y = tf01md(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), u.as_ref(), x.as_mut()).unwrap();
    let res = [
        [0.3078, -0.0928],
        [-1.5125, 1.2611],
        [-1.2577, 3.4002],
        [-0.2947, -0.7060],
        [-0.5632, 5.4532],
        [-1.0846, 1.1846],
        [-1.2427, 2.2286],
        [1.8097, -1.9534],
        [0.6685, -4.4965],
        [-0.0896, 1.1654],
    ];
    for k in 0..10 {
        for j in 0..2 {
            assert!((y[(j, k)] - res[k][j]).abs() < 5.1e-5, "y({j},{k}) = {}", y[(j, k)]);
        }
    }
}
