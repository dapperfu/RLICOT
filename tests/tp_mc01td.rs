//! TP-MC01TD: reference test from slicot/examples (TMC01TD.f, MC01TD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::m::mc01::mc01td;
use rlicot::types::Dico;

#[test]
fn tp_mc01td() {
    let r = mc01td(Dico::Continuous, &[2.0, 0.0, 1.0, -1.0, 1.0]).unwrap();
    assert!(!r.stable);
    assert_eq!(r.nz, 2);
}
