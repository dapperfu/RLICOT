//! TP-SB08ND: reference test from slicot/examples (TSB08ND.f, SB08ND.dat/.res).
//! Reference: Req: TP-SB08ND, plans/20261218_173616_complete-slicot-port.md

use rlicot::s::sb08::{sb08nd, Acona};

#[test]
fn tp_sb08nd() {
    let mut a = vec![2.0, 4.5, 1.0];
    let r = sb08nd(Acona::A, &mut a).unwrap();
    let b = [25.25, 13.5, 2.0];
    let e = [0.5, 3.0, 4.0];
    for i in 0..3 {
        assert!((a[i] - b[i]).abs() < 5e-5, "b[{i}]");
        assert!((r.e[i] - e[i]).abs() < 5e-5, "e[{i}]");
    }
    assert!(r.res < 1e-13);
}
