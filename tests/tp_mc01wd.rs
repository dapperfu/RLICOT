//! TP-MC01WD: reference test from slicot/examples (TMC01WD.f, MC01WD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::m::mc01::mc01wd;

#[test]
fn tp_mc01wd() {
    let (u1, u2) = (0.60, 0.80);
    let q = mc01wd(&[0.62, 1.10, 1.64, 1.88, 2.12, 1.70, 1.00], u1, u2).unwrap();
    for (x, e) in q[2..].iter().zip([0.6, 0.7, 0.8, 0.9, 1.0]) {
        assert!((x - e).abs() < 5e-5);
    }
    // The example prints R(x) = (q(1) + q(2)*u2) + q(2)*x.
    assert!((q[0] + q[1] * u2 - 0.26).abs() < 5e-5);
    assert!((q[1] - 0.20).abs() < 5e-5);
}
