//! TP-MC01OD: reference test from slicot/examples (TMC01OD.f, MC01OD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::m::mc01::mc01od;

#[test]
fn tp_mc01od() {
    let rez = [1.1, 0.6, -2.0, -0.8, -0.3];
    let imz = [0.9, -0.7, 0.3, 2.5, -0.4];
    let (re, im) = mc01od(&rez, &imz).unwrap();
    let ere = [2.7494, -1.7590, 0.0290, -1.6500, 1.4000, 1.0000];
    let eim = [-2.1300, -5.4205, 2.8290, -1.7300, -2.6000, 0.0000];
    for i in 0..6 {
        assert!((re[i] - ere[i]).abs() < 5e-5, "re {i}");
        assert!((im[i] - eim[i]).abs() < 5e-5, "im {i}");
    }
}
