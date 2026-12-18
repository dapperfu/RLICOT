//! TP-AB13ED: reference test from slicot/examples (TAB13ED.f, AB13ED.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::Mat;
use rlicot::a::ab13::ab13ed;

#[test]
fn tp_ab13ed() {
    let a = Mat::from_fn(5, 5, |i, j| if i == j { 0.1 } else if j == i + 1 { 1.0 } else { 0.0 });
    let (low, high) = ab13ed(a.as_ref(), 9.0).unwrap();
    assert!((low - 0.20929379255e-05).abs() < 5e-12 * 1e-5 * 10.0, "{low}");
    assert!((high - 0.20793050504e-04).abs() < 5e-12 * 1e-4 * 10.0, "{high}");
}
