//! TP-MC01RD: reference test from slicot/examples (TMC01RD.f, MC01RD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::m::mc01::mc01rd;

#[test]
fn tp_mc01rd() {
    let p = mc01rd(-2.20, &[1.00, 2.50], &[1.00, 0.10, -0.40], &[1.15, 1.50]);
    assert_eq!(p.len() - 1, 3);
    for (x, e) in p.iter().zip([-1.5300, -0.7000, -0.1500, -1.0000]) {
        assert!((x - e).abs() < 5e-5);
    }
}
