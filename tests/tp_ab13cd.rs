//! TP-AB13CD: reference test from slicot/examples (TAB13CD.f, AB13CD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab13::ab13cd;

#[test]
fn tp_ab13cd() {
    let a = mat![
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [-0.5, -0.0002, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, -0.00002, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, -2.0, -0.000002],
    ];
    let b = Mat::<f64>::from_fn(6, 1, |i, _| if i % 2 == 0 { 1.0 } else { 0.0 });
    let c = Mat::<f64>::from_fn(1, 6, |_, j| if j % 2 == 0 { 1.0 } else { 0.0 });
    let d = mat![[0.0]];
    let (h, f) = ab13cd(a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 1e-9).unwrap();
    assert!((h / 0.5000000006e6 - 1.0).abs() < 1e-9, "{h}");
    assert!((f - 0.1414213562e1).abs() < 1e-9, "{f}");
}
