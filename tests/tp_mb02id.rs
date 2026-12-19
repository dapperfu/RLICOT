//! TP-MB02ID: reference test from slicot/examples (TMB02ID.f, MB02ID.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::m::mb02::{mb02id, IdJob};

#[test]
fn tp_mb02id() {
    let (k, l, m, n) = (3, 2, 4, 3);
    let tc = mat![
        [5.0, 2.0],
        [1.0, 2.0],
        [4.0, 3.0],
        [4.0, 0.0],
        [2.0, 2.0],
        [3.0, 3.0],
        [5.0, 1.0],
        [3.0, 3.0],
        [1.0, 1.0],
        [2.0, 3.0],
        [1.0, 3.0],
        [2.0, 2.0],
    ];
    let tr = mat![[1.0, 4.0, 2.0, 3.0], [2.0, 2.0, 2.0, 4.0], [3.0, 1.0, 0.0, 1.0]];
    let mut b = Mat::<f64>::from_fn(12, 1, |_, _| 1.0);
    let mut c = Mat::<f64>::from_fn(12, 1, |i, _| if i < 6 { 1.0 } else { 0.0 });
    mb02id(IdJob::A, k, l, m, n, tc.as_ref(), tr.as_ref(), b.as_mut(), c.as_mut()).unwrap();
    let xb = [0.0379, 0.1677, 0.0485, -0.0038, 0.0429, 0.1365];
    for (i, v) in xb.iter().enumerate() {
        assert!((b[(i, 0)] - v).abs() < 5e-5, "B({i})");
    }
    let xc = [0.0509, 0.0547, 0.0218, 0.0008, 0.0436, 0.0404, 0.0031, 0.0451, 0.0421, 0.0243, 0.0556, 0.0472];
    for (i, v) in xc.iter().enumerate() {
        assert!((c[(i, 0)] - v).abs() < 5e-5, "C({i})");
    }
}
