//! TP-MC01VD: reference test from slicot/examples (TMC01VD.f, MC01VD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::m::mc01::mc01vd;

#[test]
fn tp_mc01vd() {
    let z = mc01vd(0.5, -1.0, 2.0).unwrap();
    assert_eq!(z.iwarn, 0);
    let got = [z.z1re, z.z1im, z.z2re, z.z2im];
    let expected = [1.0, 1.7321, 1.0, -1.7321];
    for (g, e) in got.iter().zip(expected) {
        assert!((g - e).abs() <= 5e-5, "{g} vs {e}");
    }
}
