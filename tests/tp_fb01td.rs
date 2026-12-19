//! TP-FB01TD: reference test from slicot/examples (TFB01TD.f, FB01TD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{col, mat, Col};
use rlicot::f::fb01::fb01td;

#[test]
fn tp_fb01td() {
    let ainv = mat![
        [0.2113, 0.7560, 0.0002, 0.3303],
        [0.8497, 0.6857, 0.8782, 0.0683],
        [0.7263, 0.1985, 0.5442, 0.2320],
        [0.0000, 0.6525, 0.3076, 0.9329],
    ];
    let c = mat![[0.3616, 0.5664, 0.5015, 0.2693], [0.2922, 0.4826, 0.4368, 0.6325]];
    let rinv = mat![[1.0, 0.0], [0.0, 1.0]];
    let ainvb = mat![[-0.8805, 1.3257], [0.0, 0.5207], [0.0, 0.0], [0.0, 0.0]];
    let qinv0 = mat![[1.1159, 0.2305], [0.0, 0.6597]];
    let mut sinv = mat![
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let z = col![0.0019, 0.5075];
    let mut x = col![0.4076, 0.8408, 0.5017, 0.9128];
    let rinvy = col![0.2129, 0.5591];
    let mut e = Col::<f64>::zeros(2);
    for _ in 0..3 {
        let mut qinv = qinv0.clone();
        fb01td(
            true,
            sinv.as_mut(),
            ainv.as_ref(),
            ainvb.as_ref(),
            Some(rinv.as_ref()),
            c.as_ref(),
            qinv.as_mut(),
            x.as_mut(),
            rinvy.as_ref(),
            z.as_ref(),
            e.as_mut(),
            0.0,
        )
        .unwrap();
    }
    let s_want = mat![
        [-0.8731, -1.1461, -1.0260, -0.8901],
        [0.0, -0.2763, -0.1929, -0.3763],
        [0.0, 0.0, -0.1110, -0.1051],
        [0.0, 0.0, 0.0, 0.3120],
    ];
    let x_want = [-2.0688, -0.7814, 2.2181, 0.9298];
    for i in 0..4 {
        for j in i..4 {
            assert!((sinv[(i, j)] - s_want[(i, j)]).abs() < 5e-5, "SINV ({i},{j})");
        }
        assert!((x[i] - x_want[i]).abs() < 5e-5, "X {i}");
    }
}
