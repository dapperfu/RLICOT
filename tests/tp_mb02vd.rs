//! TP-MB02VD: reference test from slicot/examples (TMB02VD.f, MB02VD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::mat;
use rlicot::m::mb02::mb02vd;
use rlicot::types::Trans;

#[test]
fn tp_mb02vd() {
    let mut a = mat![
        [1.0, 2.0, 6.0, 3.0],
        [-2.0, -1.0, -1.0, 0.0],
        [2.0, 3.0, 1.0, 5.0],
        [1.0, -1.0, 2.0, 0.0],
    ];
    let mut b = mat![
        [0.0, 0.0, 0.0, 1.0],
        [5.0, 5.0, 1.0, 5.0],
        [-2.0, 1.0, 3.0, 1.0],
        [0.0, 0.0, 4.0, 5.0],
        [2.0, 1.0, 1.0, 3.0],
    ];
    let expected = mat![
        [-0.0690, 0.3333, 0.2414, 0.2529],
        [-0.1724, -1.6667, 1.1034, -0.3678],
        [0.9655, 0.6667, -0.3793, -0.8736],
        [0.3448, 1.6667, 0.7931, 1.4023],
        [-0.2069, 0.0000, 0.7241, 0.7586],
    ];
    mb02vd(Trans::No, a.as_mut(), b.as_mut()).unwrap();
    for i in 0..5 {
        for j in 0..4 {
            assert!((b[(i, j)] - expected[(i, j)]).abs() < 5e-5, "({i},{j})");
        }
    }
}
