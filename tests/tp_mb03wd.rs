//! TP-MB03WD: reference test from slicot/examples (TMB03WD.f, MB03WD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md
//!
//! MB03VD (periodic Hessenberg reduction) is not ported yet, so the test
//! reduces the data with Givens rotations instead. The eigenvalues and the
//! transformation residual are compared with MB03WD.res; the Schur factors
//! depend on that reduction and are checked structurally.

use faer::{mat, Mat};
use rlicot::m::mb03::{mb03wd, CompZ, Job};

fn rot_rows(a: &mut Mat<f64>, i: usize, k: usize, c: f64, s: f64) {
    for j in 0..a.ncols() {
        let (x, y) = (a[(i, j)], a[(k, j)]);
        a[(i, j)] = c * x + s * y;
        a[(k, j)] = c * y - s * x;
    }
}

fn rot_cols(a: &mut Mat<f64>, i: usize, k: usize, c: f64, s: f64) {
    for r in 0..a.nrows() {
        let (x, y) = (a[(r, i)], a[(r, k)]);
        a[(r, i)] = c * x + s * y;
        a[(r, k)] = c * y - s * x;
    }
}

fn givens(f: f64, g: f64) -> (f64, f64) {
    let r = f.hypot(g);
    if r == 0.0 {
        (1.0, 0.0)
    } else {
        (f / r, g / r)
    }
}

#[test]
fn tp_mb03wd() {
    let a = mat![[1.5, -0.7, 3.5, -0.7], [1.0, 0.0, 2.0, 3.0], [1.5, -0.7, 2.5, -0.3], [1.0, 0.0, 2.0, 1.0]];
    let n = 4;
    let orig = [a.clone(), a.clone()];
    let mut h = [a.clone(), a.clone()];
    let mut z = [Mat::<f64>::identity(n, n), Mat::<f64>::identity(n, n)];
    // H_k = Z_k' A_k Z_(k+1). Make H_2 upper triangular.
    for j in 0..n {
        for i in (j + 1..n).rev() {
            let (c, s) = givens(h[1][(i - 1, j)], h[1][(i, j)]);
            rot_rows(&mut h[1], i - 1, i, c, s);
            rot_cols(&mut h[0], i - 1, i, c, s);
            rot_cols(&mut z[1], i - 1, i, c, s);
        }
    }
    // Reduce H_1 to Hessenberg and repair H_2 after each rotation.
    for j in 0..n - 2 {
        for i in (j + 2..n).rev() {
            let (c, s) = givens(h[0][(i - 1, j)], h[0][(i, j)]);
            rot_rows(&mut h[0], i - 1, i, c, s);
            rot_cols(&mut h[1], i - 1, i, c, s);
            rot_cols(&mut z[0], i - 1, i, c, s);
            let (c, s) = givens(h[1][(i - 1, i - 1)], h[1][(i, i - 1)]);
            rot_rows(&mut h[1], i - 1, i, c, s);
            rot_cols(&mut h[0], i - 1, i, c, s);
            rot_cols(&mut z[1], i - 1, i, c, s);
        }
    }
    let (wr, wi) = {
        let [h0, h1] = &mut h;
        let [z0, z1] = &mut z;
        mb03wd(Job::Schur, CompZ::Update, 1, n, 1, n, &mut [h0.as_mut(), h1.as_mut()], &mut [z0.as_mut(), z1.as_mut()])
            .unwrap()
    };
    let mut want = vec![(6.449861, 7.817717), (6.449861, -7.817717), (0.091315, 0.0), (0.208964, 0.0)];
    let mut got: Vec<(f64, f64)> = wr.iter().zip(&wi).map(|(a, b)| (*a, *b)).collect();
    got.sort_by(|x, y| x.partial_cmp(y).unwrap());
    want.sort_by(|x, y| x.partial_cmp(y).unwrap());
    for (g, w) in got.iter().zip(&want) {
        assert!((g.0 - w.0).abs() < 5e-7 && (g.1 - w.1).abs() < 5e-7, "{g:?} vs {w:?}");
    }
    assert!(wi[0] > 0.0 && wi[1] == -wi[0]);
    for k in 0..2 {
        let r = z[k].transpose() * &orig[k] * &z[(k + 1) % 2] - &h[k];
        assert!(r.norm_l2() < 1e-13, "NORM (Z'*A*Z - Aout) = {}", r.norm_l2());
    }
    for i in 0..n {
        for j in 0..i {
            assert_eq!(h[1][(i, j)], 0.0);
        }
    }
    assert_eq!(h[0][(2, 1)], 0.0);
    assert_eq!(h[0][(3, 2)], 0.0);
}
