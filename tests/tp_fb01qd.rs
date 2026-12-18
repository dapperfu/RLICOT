//! TP-FB01QD: reference test from slicot/examples (TFB01QD.f, FB01QD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::f::fb01::fb01qd;

#[test]
fn tp_fb01qd() {
    let mut s = Mat::<f64>::zeros(4, 4);
    let a = mat![
        [0.2113, 0.8497, 0.7263, 0.8833],
        [0.7560, 0.6857, 0.1985, 0.6525],
        [0.0002, 0.8782, 0.5442, 0.3076],
        [0.3303, 0.0683, 0.2320, 0.9329],
    ];
    let b = mat![[0.5618, 0.5042], [0.5896, 0.3493], [0.6853, 0.3873], [0.8906, 0.9222]];
    let q = mat![[1.0, 0.0], [0.0, 1.0]];
    let c = mat![[0.3616, 0.5664, 0.5015, 0.2693], [0.2922, 0.4826, 0.4368, 0.6325]];
    let r0 = mat![[0.9488, 0.0], [0.3760, 0.7340]];
    let mut k = Mat::<f64>::zeros(4, 2);
    for _ in 0..3 {
        let mut r = r0.clone();
        fb01qd(true, s.as_mut(), a.as_ref(), b.as_ref(), Some(q.as_ref()), c.as_ref(), r.as_mut(), k.as_mut(), 0.0).unwrap();
    }
    let es = mat![
        [-1.2936, 0.0, 0.0, 0.0],
        [-1.1382, -0.2579, 0.0, 0.0],
        [-0.9622, -0.1529, 0.2974, 0.0],
        [-1.3076, 0.0936, 0.4508, -0.4897],
    ];
    let ek = mat![[0.3638, 0.9469], [0.3532, 0.8179], [0.2471, 0.5542], [0.1982, 0.6471]];
    for i in 0..4 {
        for j in 0..=i {
            assert!((s[(i, j)] - es[(i, j)]).abs() < 5e-5, "S({i},{j})");
        }
        for j in 0..2 {
            assert!((k[(i, j)] - ek[(i, j)]).abs() < 5e-5, "K({i},{j})");
        }
    }
}
