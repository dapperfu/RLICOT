//! TP-TC04AD: reference test from slicot/examples (TTC04AD.f, TC04AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::t::tc01::Leri;
use rlicot::t::tc04::tc04ad;

/// Unpack data read as ((X(I,J,K), K), J), I into per-K matrices.
fn coeffs(n: usize, m: usize, kp: usize, v: &[f64]) -> Vec<Mat<f64>> {
    (0..kp).map(|k| Mat::from_fn(n, m, |i, j| v[(i * m + j) * kp + k])).collect()
}

fn close(a: &Mat<f64>, e: &Mat<f64>, tol: f64) {
    assert_eq!((a.nrows(), a.ncols()), (e.nrows(), e.ncols()));
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((a[(i, j)] - e[(i, j)]).abs() <= tol, "({i},{j}): {} vs {}", a[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_tc04ad() {
    let p = [2.0, 3.0, 1.0, 4.0, -1.0, -1.0, 5.0, 7.0, -6.0, 3.0, 2.0, 2.0];
    let q = [6.0, -1.0, 5.0, 1.0, 7.0, 5.0, 1.0, 1.0, 1.0, 4.0, 1.0, -1.0];
    let r = tc04ad(Leri::Left, 2, 2, &[2, 2], &coeffs(2, 2, 3, &p), &coeffs(2, 2, 3, &q)).unwrap();
    assert_eq!(r.n, 4);
    assert!((r.rcond - 0.25).abs() <= 5e-3);
    let tol = 5e-5;
    close(
        &r.a,
        &mat![
            [0.0, 0.5714, 0.0, -0.4286],
            [1.0, 1.0, 0.0, -1.0],
            [0.0, -2.0, 0.0, 2.0],
            [0.0, 0.7857, 1.0, -1.7143]
        ],
        tol,
    );
    close(&r.b, &mat![[8.0, 3.8571], [4.0, 4.0], [-9.0, 5.0], [4.0, -5.0714]], tol);
    close(&r.c, &mat![[0.0, -0.2143, 0.0, 0.2857], [0.0, 0.3571, 0.0, -0.1429]], tol);
    close(&r.d, &mat![[-1.0, 0.9286], [2.0, -0.2143]], tol);
}
