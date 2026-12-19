//! TP-SB08MD: reference test from slicot/examples (TSB08MD.f, SB08MD.dat/.res).
//! Reference: Req: TP-SB08MD, plans/20261218_173616_complete-slicot-port.md

use rlicot::s::sb08::{sb08md, Acona};

#[test]
fn tp_sb08md() {
    let mut a = vec![8.0, -6.0, -3.0, 1.0];
    let r = sb08md(Acona::A, &mut a).unwrap();
    let b = [64.0, -84.0, 21.0, -1.0];
    let e = [8.0, 14.0, 7.0, 1.0];
    for i in 0..4 {
        assert!((a[i] - b[i]).abs() < 5e-5, "b[{i}]");
        assert!((r.e[i] - e[i]).abs() < 5e-5, "e[{i}]");
    }
    assert!(r.res < 1e-13);
}
