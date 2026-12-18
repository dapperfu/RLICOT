//! TP-DK01MD: reference test from slicot/examples (TDK01MD.f, DK01MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::d::dk01::{dk01md, Window};

#[test]
fn tp_dk01md() {
    let mut a = [0.3262, 0.8723, -0.7972, 0.6673, -0.1722, 0.3237, 0.5263, -0.3275];
    let e = [0.3262, 0.8326, -0.6591, 0.4286, -0.0754, 0.0820, 0.0661, -0.0262];
    dk01md(Window::Hamming, &mut a).unwrap();
    for i in 0..8 {
        assert!((a[i] - e[i]).abs() < 5e-5, "A({i})");
    }
}
