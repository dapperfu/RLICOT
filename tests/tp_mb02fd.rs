//! TP-MB02FD: reference test from slicot/examples (TMB02FD.f, MB02FD.dat/.res).
//! Checks the ICC factor; the power-iteration norm estimates of the example
//! program are not computed by MB02FD.
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb02::{mb02fd, TypeT};

#[test]
fn tp_mb02fd() {
    let (n, k) = (4, 2);
    let mut t = mat![
        [3.0, 1.0, 0.1, 0.1, 0.2, 0.05, 0.2, 0.3],
        [1.0, 4.0, 0.4, 0.1, 0.04, 0.2, 0.1, 0.2]
    ];
    let mut r = Mat::<f64>::zeros(8, 8);
    // S = 0, 1, 1 as in the example: P = 0, 0, 1.
    mb02fd(TypeT::Row, k, n, 0, 0, t.as_mut(), r.as_mut().subrows_mut(0, 0)).unwrap();
    mb02fd(TypeT::Row, k, n, 0, 1, t.as_mut(), r.as_mut().subrows_mut(0, 2)).unwrap();
    mb02fd(TypeT::Row, k, n, 1, 1, t.as_mut(), r.as_mut().subrows_mut(0, 4)).unwrap();
    let expected = mat![
        [1.7321, 0.5774, 0.0577, 0.0577, 0.1155, 0.0289, 0.1155, 0.1732],
        [0.0000, 1.9149, 0.1915, 0.0348, -0.0139, 0.0957, 0.0174, 0.0522],
        [0.0000, 0.0000, 1.7205, 0.5754, 0.0558, 0.0465, 0.1104, 0.0174],
        [0.0000, 0.0000, 0.0000, 1.9142, 0.1890, 0.0357, -0.0161, 0.0931]
    ];
    for i in 0..4 {
        for j in i..8 {
            assert!((r[(i, j)] - expected[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}
