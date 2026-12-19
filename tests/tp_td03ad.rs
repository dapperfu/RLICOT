//! TP-TD03AD: reference test from slicot/examples (TTD03AD.f, TD03AD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ag08::Equil;
use rlicot::t::tc01::Leri;
use rlicot::t::td03::{td03ad, RowCol};

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    assert_eq!((x.nrows(), x.ncols()), (e.nrows(), e.ncols()));
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 1e-4, "({i},{j}): {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

/// UCOEFF(I,J,K) of TD03AD.dat as a list over K of P x M matrices.
fn ucoeff() -> Vec<Mat<f64>> {
    let u = [[[1.0, 6.0, 12.0, 7.0], [0.0, 1.0, 4.0, 3.0]], [[0.0, 0.0, 1.0, 1.0], [1.0, 8.0, 20.0, 15.0]]];
    (0..4).map(|k| Mat::from_fn(2, 2, |i, j| u[i][j][k])).collect()
}

/// Rows of the .res listing: entry (i,j) printed as its coefficients over K.
fn listing(r: &[Mat<f64>], rows: usize, cols: usize) -> Mat<f64> {
    Mat::from_fn(rows * cols, r.len(), |ij, k| r[k][(ij / cols, ij % cols)])
}

#[test]
fn tp_td03ad() {
    let dc = mat![[1.0, 6.0, 11.0, 6.0], [1.0, 6.0, 11.0, 6.0]];
    let r = td03ad(RowCol::Rows, Leri::Left, Equil::NoScale, 2, 2, &[3, 3], dc.as_ref(), &ucoeff(), 0.0).unwrap();
    assert_eq!(r.nr, 3);
    close(&r.a, &mat![[0.5, 0.9478, 10.1036], [0.0, -1.0, 0.0], [-0.8660, -0.6156, -5.5]]);
    close(&r.b, &mat![[2.0, 12.5], [0.0, -5.6273], [0.0, -2.0207]]);
    close(&r.c, &mat![[0.0, 0.0296, -0.5774], [0.0, -0.1481, -0.5774]]);
    close(&r.d, &mat![[1.0, 0.0], [0.0, 1.0]]);
    assert_eq!(r.indexp, vec![2, 1]);
    close(
        &listing(&r.pcoeff, 2, 2),
        &mat![[1.6667, 4.3333, 6.6667], [0.3333, 5.6667, 5.3333], [5.6273, 5.6273, 0.0], [-5.6273, -5.6273, 0.0]],
    );
    close(
        &listing(&r.qcoeff, 2, 2),
        &mat![[1.6667, 4.3333, 8.6667], [0.3333, 8.0, 16.6667], [5.6273, 5.6273, 0.0], [-5.6273, -11.2546, 0.0]],
    );
}
