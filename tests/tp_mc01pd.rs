//! TP-MC01PD: reference test from slicot/examples (TMC01PD.f, MC01PD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::m::mc01::mc01pd;

#[test]
fn tp_mc01pd() {
    let p = mc01pd(&[0.0, 0.0, 2.0, 1.0, 1.0], &[1.0, -1.0, 0.0, 3.0, -3.0]).unwrap();
    let e = [-20.0, 14.0, -24.0, 15.0, -4.0, 1.0];
    for i in 0..6 {
        assert!((p[i] - e[i]).abs() < 5e-5, "{i}");
    }
}
