//! TP-MC01MD: reference test from slicot/examples (TMC01MD.f, MC01MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::m::mc01::mc01md;

#[test]
fn tp_mc01md() {
    let p = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
    let q = mc01md(2.0, 6, &p).unwrap();
    let expected = [120.0, 201.0, 150.0, 59.0, 12.0, 1.0];
    for i in 0..6 {
        assert!((q[i] - expected[i]).abs() < 5e-5, "{i}");
    }
}
