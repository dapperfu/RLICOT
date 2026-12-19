//! TP-TC05AD: reference test from slicot/examples (TTC05AD.f, TC05AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{c64, Mat};
use rlicot::t::tc01::Leri;
use rlicot::t::tc05::tc05ad;

/// Unpack data read as ((X(I,J,K), K), J), I into per-K matrices.
fn coeffs(n: usize, m: usize, kp: usize, v: &[f64]) -> Vec<Mat<f64>> {
    (0..kp).map(|k| Mat::from_fn(n, m, |i, j| v[(i * m + j) * kp + k])).collect()
}

#[test]
fn tp_tc05ad() {
    let p = [2.0, 3.0, 1.0, 4.0, -1.0, -1.0, 5.0, 7.0, -6.0, 3.0, 2.0, 2.0];
    let q = [6.0, -1.0, 5.0, 1.0, 7.0, 5.0, 1.0, 1.0, 1.0, 4.0, 1.0, -1.0];
    let (rcond, t) =
        tc05ad(Leri::Left, 2, 2, c64::new(0.0, 0.5), &[2, 2], &coeffs(2, 2, 3, &p), &coeffs(2, 2, 3, &q)).unwrap();
    assert!((rcond - 0.19).abs() <= 5e-3);
    let e = [[(-0.25, -0.33), (0.26, -0.45)], [(-1.48, 0.35), (-2.25, -1.11)]];
    for i in 0..2 {
        for j in 0..2 {
            let (re, im) = e[i][j];
            assert!((t[(i, j)].re - re).abs() <= 5e-3 && (t[(i, j)].im - im).abs() <= 5e-3, "{i},{j}: {:?}", t[(i, j)]);
        }
    }
}
