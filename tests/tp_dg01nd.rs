//! TP-DG01ND: reference test from slicot/examples (TDG01ND.f, DG01ND.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::d::dg01::{dg01nd, FourierDir};

#[test]
fn tp_dg01nd() {
    let a = [
        -0.1862, 0.1288, 0.3948, 0.0671, 0.6788, -0.2417, 0.1861, 0.8875, 0.7254, 0.9380, 0.5815, -0.2682, 0.4904,
        0.9312, -0.9599, -0.3116,
    ];
    let n = 8;
    let mut xr: Vec<f64> = (0..=n).map(|i| if i < n { a[2 * i] } else { 0.0 }).collect();
    let mut xi: Vec<f64> = (0..=n).map(|i| if i < n { a[2 * i + 1] } else { 0.0 }).collect();
    dg01nd(FourierDir::Direct, &mut xr, &mut xi).unwrap();
    let er = [4.0420, -3.1322, 0.1862, -2.1312, 1.5059, 2.1927, -1.4462, -0.5757, -0.2202];
    let ei = [0.0, -0.2421, -1.4675, -1.1707, -1.3815, -0.1908, 2.0327, 1.4914, 0.0];
    for i in 0..=n {
        assert!((xr[i] - er[i]).abs() < 5e-5, "xr {i}");
        assert!((xi[i] - ei[i]).abs() < 5e-5, "xi {i}");
    }
}
