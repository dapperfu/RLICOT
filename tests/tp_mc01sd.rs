//! TP-MC01SD: reference test from slicot/examples (TMC01SD.f, MC01SD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::m::mc01::mc01sd;

/// Purpose: Check MC01SD against the SLICOT example results.
/// Reference: Req: TP-MC01SD, plans/20261218_173616_complete-slicot-port.md
#[test]
fn tp_mc01sd() {
    let mut p = [10.0, -40.5, 159.5, 0.0, 2560.0, -10236.5];
    let r = mc01sd(&mut p).unwrap();
    assert_eq!((r.s, r.t), (-3, -2));
    let res = [1.2500, -1.2656, 1.2461, 0.0000, 1.2500, -1.2496];
    for (q, x) in p.iter().zip(res) {
        assert!((q - x).abs() <= 5e-5, "{q} vs {x}");
    }
}
