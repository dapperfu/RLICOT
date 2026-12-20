//! TP-SB16BD: reference test from slicot/examples (TSB16BD.f, SB16BD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::Mat;
use rlicot::a::ab09::{OrdSel, ReductionJob};
use rlicot::a::ag08::Equil;
use rlicot::s::sb16::{sb16bd, Sb16cyJobcf};
use rlicot::types::Dico;

fn rows(r: usize, c: usize, v: &[f64]) -> Mat<f64> {
    Mat::from_fn(r, c, |i, j| v[i * c + j])
}

#[test]
fn tp_sb16bd() {
    let mut a = Mat::<f64>::zeros(8, 8);
    a[(0, 1)] = 1.0;
    for (k, (s, w)) in [(-0.015, 0.765), (-0.028, 1.41), (-0.04, 1.85)].iter().enumerate() {
        let i = 2 + 2 * k;
        a[(i, i)] = *s;
        a[(i + 1, i + 1)] = *s;
        a[(i, i + 1)] = *w;
        a[(i + 1, i)] = -*w;
    }
    let b = rows(8, 1, &[0.026, -0.251, 0.033, -0.886, -4.017, 0.145, 3.604, 0.28]);
    let c = rows(1, 8, &[-0.996, -0.105, 0.261, 0.009, -0.001, -0.043, 0.002, -0.026]);
    let d = Mat::<f64>::zeros(1, 1);
    let mut f = rows(1, 8, &[4.4721e-002, 6.6105e-001, 4.6986e-003, 3.6014e-001, 1.0325e-001, -3.7541e-002, -4.2685e-002, 3.2873e-002]);
    let mut g = rows(8, 1, &[4.1089e-001, 8.6846e-002, 3.8523e-004, -3.6194e-003, -8.8037e-003, 8.4205e-003, 1.2349e-003, 4.2632e-003]);
    let mut dc = Mat::<f64>::zeros(1, 1);
    let r = sb16bd(Dico::Continuous, true, ReductionJob::BtaFree, Sb16cyJobcf::Left, Equil::Scale, OrdSel::Fixed, 4, a.as_mut(), b.as_ref(), c.as_ref(), d.as_ref(), f.as_mut(), g.as_mut(), dc.as_mut(), 0.1, 0.0).unwrap();
    assert_eq!(r.ncr, 4);
    let tol = 5.1e-5;
    let hsv = [4.9078, 4.8745, 3.8455, 3.7811, 1.2289, 1.1785, 0.5176, 0.1148];
    for (x, e) in r.hsv.iter().zip(hsv) {
        assert!((x - e).abs() < tol, "hsv {x} {e}");
    }
    let ac = rows(4, 4, &[0.5946, -0.7336, 0.1914, -0.3368, 0.5960, -0.0184, -0.1088, 0.0207, 1.2253, 0.2043, 0.1009, -1.4948, -0.0330, -0.0243, 1.3440, 0.0035]);
    let bc = [0.0015, -0.0202, 0.0159, -0.0544];
    let cc = [0.3534, 0.0274, 0.0337, -0.0320];
    // The balancing-free basis is fixed only up to the sign of each state
    // (the QR/SVD sign choices of the reordered la kernels may differ from
    // reference LAPACK), so compare diag(s)*(Ac, Bc, Cc) with s from Cc.
    let s: Vec<f64> = (0..4).map(|i| if f[(0, i)] * cc[i] < 0.0 { -1.0 } else { 1.0 }).collect();
    for i in 0..4 {
        for j in 0..4 {
            assert!((s[i] * s[j] * a[(i, j)] - ac[(i, j)]).abs() < tol, "Ac({i},{j}) {}", a[(i, j)]);
        }
        assert!((s[i] * g[(i, 0)] - bc[i]).abs() < tol, "Bc({i})");
        assert!((s[i] * f[(0, i)] - cc[i]).abs() < tol, "Cc({i})");
    }
    assert!(dc[(0, 0)].abs() < tol);
}
