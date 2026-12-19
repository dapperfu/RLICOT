//! TP-AB08ND: reference test from slicot/examples (TAB08ND.f, AB08ND.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab08::ab08nd;

/// Sorted real generalized eigenvalues of a 2x2 pencil `lambda*bf - af`.
fn eig2(af: &Mat<f64>, bf: &Mat<f64>) -> Vec<f64> {
    // det(af - l*bf) = q2 l^2 + q1 l + q0
    let (a, b) = (af, bf);
    let q2 = b[(0, 0)] * b[(1, 1)] - b[(0, 1)] * b[(1, 0)];
    let q1 = -(a[(0, 0)] * b[(1, 1)] + a[(1, 1)] * b[(0, 0)] - a[(0, 1)] * b[(1, 0)] - a[(1, 0)] * b[(0, 1)]);
    let q0 = a[(0, 0)] * a[(1, 1)] - a[(0, 1)] * a[(1, 0)];
    let disc = (q1 * q1 - 4.0 * q2 * q0).sqrt();
    let mut v = vec![(-q1 + disc) / (2.0 * q2), (-q1 - disc) / (2.0 * q2)];
    v.sort_by(|x, y| x.partial_cmp(y).unwrap());
    v
}

#[test]
fn tp_ab08nd() {
    let a = mat![
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -4.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
    ];
    let b = mat![[0.0, -1.0], [-1.0, 0.0], [1.0, -1.0], [0.0, 0.0], [0.0, 1.0], [-1.0, -1.0]];
    let c = mat![
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
    ];
    let d = Mat::<f64>::zeros(3, 2);

    // Output decoupling zeros: system (A, 0, C, 0).
    let r = ab08nd(false, a.as_ref(), Mat::<f64>::zeros(6, 0).as_ref(), c.as_ref(), Mat::<f64>::zeros(3, 0).as_ref(), 0.0).unwrap();
    assert_eq!(r.kronl, vec![1, 2, 2]);
    assert_eq!(6 - r.nu, 5);
    assert!((r.af[(0, 0)] / r.bf[(0, 0)] + 1.0).abs() < 5e-5);

    // Input decoupling zeros: system (A, B, 0, 0).
    let r = ab08nd(false, a.as_ref(), b.as_ref(), Mat::<f64>::zeros(0, 6).as_ref(), Mat::<f64>::zeros(0, 2).as_ref(), 0.0).unwrap();
    assert_eq!(r.kronr, vec![2, 3]);
    assert_eq!(6 - r.nu, 5);
    assert!((r.af[(0, 0)] / r.bf[(0, 0)] + 4.0).abs() < 5e-5);

    // Full system.
    let r = ab08nd(false, a.as_ref(), b.as_ref(), c.as_ref(), d.as_ref(), 0.0).unwrap();
    assert_eq!(r.nu, 2);
    let z = eig2(&r.af, &r.bf);
    assert!((z[0] + 1.0).abs() < 5e-5 && (z[1] - 2.0).abs() < 5e-5, "{z:?}");
    let ninf: usize = (0..r.dinfz).map(|i| r.infz[i]).sum();
    assert_eq!(ninf, 2);
    assert_eq!(r.dinfz, 1);
    assert!(r.kronr.is_empty());
    assert_eq!(r.kronl, vec![2]);
}
