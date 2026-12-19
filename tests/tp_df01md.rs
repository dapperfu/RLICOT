//! TP-DF01MD: reference test from slicot/examples (TDF01MD.f, DF01MD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use rlicot::d::df01::{df01md, SinCos};

#[test]
fn tp_df01md() {
    let mut a = [
        -0.1862, 0.1288, 0.3948, 0.0671, 0.6788, -0.2417, 0.1861, 0.8875, 0.7254, 0.9380, 0.5815, -0.2682,
        0.4904, 0.9312, -0.9599, -0.3116, 0.8743,
    ];
    let expected = [
        28.0536, 3.3726, -20.8158, 6.0566, 5.7317, -3.9347, -12.8074, -6.8780, 16.2892, -17.0788, 21.7836,
        -20.8203, -7.3277, -2.5325, -0.3636, 7.8792, 11.0048,
    ];
    df01md(SinCos::Cosine, 1.0, &mut a).unwrap();
    for i in 0..17 {
        assert!((a[i] - expected[i]).abs() < 5e-4, "A({}) = {}", i + 1, a[i]);
    }
}
