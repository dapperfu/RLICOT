//! TP-FB01RD: reference test from slicot/examples (TFB01RD.f, FB01RD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::f::fb01::fb01rd;

#[test]
fn tp_fb01rd() {
    let mut s = Mat::<f64>::zeros(4, 4);
    let a = mat![
        [0.2113, 0.8497, 0.7263, 0.0000],
        [0.7560, 0.6857, 0.1985, 0.6525],
        [0.0002, 0.8782, 0.5442, 0.3076],
        [0.3303, 0.0683, 0.2320, 0.9329],
    ];
    let b = mat![[0.5618, 0.5042], [0.5896, 0.3493], [0.6853, 0.3873], [0.8906, 0.9222]];
    let q = mat![[1.0, 0.0], [0.0, 1.0]];
    let c = mat![[0.3616, 0.0, 0.0, 0.0], [0.2922, 0.4826, 0.0, 0.0]];
    let r0 = mat![[0.9488, 0.0], [0.3760, 0.7340]];
    let mut k = Mat::<f64>::zeros(4, 2);
    for _ in 0..3 {
        let mut r = r0.clone();
        fb01rd(true, s.as_mut(), a.as_ref(), b.as_ref(), Some(q.as_ref()), c.as_ref(), r.as_mut(), k.as_mut(), 0.0).unwrap();
    }
    let es = mat![
        [-1.7223, 0.0, 0.0, 0.0],
        [-2.1073, 0.5467, 0.0, 0.0],
        [-1.7649, 0.1412, -0.1710, 0.0],
        [-1.8291, 0.2058, -0.1497, 0.7760],
    ];
    let ek = mat![[-0.2135, 1.6649], [-0.2345, 2.1442], [-0.2147, 1.7069], [-0.1345, 1.4777]];
    for i in 0..4 {
        for j in 0..=i {
            assert!((s[(i, j)] - es[(i, j)]).abs() < 5e-5, "S({i},{j})");
        }
        for j in 0..2 {
            assert!((k[(i, j)] - ek[(i, j)]).abs() < 5e-5, "K({i},{j})");
        }
    }
}
