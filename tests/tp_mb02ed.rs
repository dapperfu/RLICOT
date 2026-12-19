//! TP-MB02ED: reference test from slicot/examples (TMB02ED.f, MB02ED.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb02::{mb02ed, TypeT};

#[test]
fn tp_mb02ed() {
    let mut t = mat![
        [3.0, 1.0, 0.2],
        [1.0, 4.0, 0.4],
        [0.2, 0.4, 5.0],
        [0.1, 0.1, 0.2],
        [0.2, 0.04, 0.03],
        [0.05, 0.2, 0.1],
        [0.1, 0.03, 0.1],
        [0.04, 0.02, 0.2],
        [0.01, 0.03, 0.02],
    ];
    let mut b = Mat::from_fn(9, 2, |_, j| (j + 1) as f64);
    let x = [0.2408, 0.1558, 0.1534, 0.2302, 0.1467, 0.1537, 0.2349, 0.1498, 0.1653];
    let x2 = [0.4816, 0.3116, 0.3068, 0.4603, 0.2934, 0.3075, 0.4698, 0.2995, 0.3307];
    mb02ed(TypeT::Col, 3, 3, t.as_mut(), b.as_mut()).unwrap();
    for i in 0..9 {
        assert!((b[(i, 0)] - x[i]).abs() < 5e-5, "({i},0)");
        assert!((b[(i, 1)] - x2[i]).abs() < 5e-5, "({i},1)");
    }
}
