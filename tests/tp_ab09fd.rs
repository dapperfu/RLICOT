//! TP-AB09FD: reference test from slicot/examples (TAB09FD.f, AB09FD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::a::ab09::{ab09fd, Ab09axJob, Ab09fdFact, Ab09fdJobcf, OrdSel};
use rlicot::types::Dico;

/// Entries are compared in absolute value: each reduced state comes from an SVD vector,
/// which is fixed only up to sign, so a state may be flipped relative to the Fortran.
fn close(x: Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)].abs() - e[(i, j)].abs()).abs() < 1e-4, "({i},{j}): {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_ab09fd() {
    let mut a = mat![
        [-0.04165, 0.0, 4.92, 0.492, 0.0, 0.0, 0.0],
        [-5.21, -12.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 3.33, -3.33, 0.0, 0.0, 0.0, 0.0],
        [0.545, 0.0, 0.0, 0.0, 0.0545, 0.0, 0.0],
        [0.0, 0.0, 0.0, -0.492, 0.004165, 0.0, 4.92],
        [0.0, 0.0, 0.0, 0.0, 0.521, -12.5, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 3.33, -3.33]
    ];
    let mut b = mat![[0.0, 0.0], [12.5, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 12.5], [0.0, 0.0]];
    let mut c = mat![
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    ];
    let r = ab09fd(
        Dico::Continuous, Ab09fdJobcf::Left, Ab09fdFact::Inner, Ab09axJob::Balanced, true, OrdSel::Auto, 0, -0.1,
        a.as_mut(), b.as_mut(), c.as_mut(), 0.1, 1e-10,
    )
    .unwrap();
    assert_eq!(r.nr, 5);
    let hsv = [13.6047, 9.4106, 1.7684, 0.7456, 0.6891, 0.0241, 0.0230];
    assert_eq!(r.nq, 7);
    for (x, e) in r.hsv.iter().zip(hsv) {
        assert!((x - e).abs() < 1e-4);
    }
    close(a.as_ref().submatrix(0, 0, 5, 5).to_owned(), &mat![
        [0.0520, -0.1491, 0.0037, -0.0232, 0.0168],
        [0.2340, 0.2618, 0.0010, -0.0153, -0.0318],
        [0.1197, 0.0075, -0.5752, 2.0119, -0.7779],
        [0.1571, -0.2019, -2.1282, -2.1192, -0.3618],
        [0.0368, -0.4810, 0.8395, -0.2790, -2.8796]
    ]);
    close(b.as_ref().subrows(0, 5).to_owned(), &mat![[1.0454, 0.5860], [-0.0489, -1.9194], [-1.4282, 0.0541], [-1.6144, -0.7533], [0.5916, -1.9242]]);
    close(c.as_ref().subcols(0, 5).to_owned(), &mat![
        [0.4368, 0.1122, -1.2917, 1.5888, -0.6354],
        [1.1170, 0.3963, 0.6115, 0.1249, -0.0859],
        [0.0756, -1.8904, 0.0144, 0.7964, 1.9085]
    ]);
}
