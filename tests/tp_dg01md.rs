//! TP-DG01MD: reference test from slicot/examples (TDG01MD.f, DG01MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::d::dg01::{dg01md, FourierDir};

#[test]
fn tp_dg01md() {
    let mut xr = [-0.1862, 0.3948, 0.6788, 0.1861, 0.7254, 0.5815, 0.4904, -0.9599];
    let mut xi = [0.1288, 0.0671, -0.2417, 0.8875, 0.9380, -0.2682, 0.9312, -0.3116];
    let er = [1.9109, -1.9419, -1.4070, 2.2886, 1.5059, -2.2271, 0.1470, -1.7660];
    let ei = [2.1311, -2.2867, -1.3728, -0.6883, 1.3815, 0.2915, 2.1274, -0.5533];
    dg01md(FourierDir::Direct, &mut xr, &mut xi).unwrap();
    for i in 0..8 {
        assert!((xr[i] - er[i]).abs() < 5e-5, "XR({i})");
        assert!((xi[i] - ei[i]).abs() < 5e-5, "XI({i})");
    }
}
