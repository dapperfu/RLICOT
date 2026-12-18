//! TP-MC01ND: reference test from slicot/examples (TMC01ND.f, MC01ND.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::m::mc01::mc01nd;

#[test]
fn tp_mc01nd() {
    let (vr, vi) = mc01nd(-1.56, 0.29, &[5.0, 3.0, -1.0, 2.0, 1.0]).unwrap();
    assert!((vr - -4.1337).abs() < 5e-5, "{vr}");
    assert!((vi - 1.7088).abs() < 5e-5, "{vi}");
}
