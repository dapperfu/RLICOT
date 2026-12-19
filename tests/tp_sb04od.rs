//! TP-SB04OD: reference test from slicot/examples (TSB04OD.f, SB04OD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb04::{sb04od, Sb04odJobd, Sb04odReduce};
use rlicot::types::Trans;

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j}) {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

/// Equal up to the sign of each column (Schur vectors are unique only up to sign).
fn close_cols(x: &Mat<f64>, e: &Mat<f64>) {
    for j in 0..e.ncols() {
        let s = if x[(0, j)] * e[(0, j)] < 0.0 { -1.0 } else { 1.0 };
        for i in 0..e.nrows() {
            assert!((s * x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j}) {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_sb04od() {
    let mut a = mat![[1.6, -3.1, 1.9], [-3.8, 4.2, 2.4], [0.5, 2.2, -4.5]];
    let mut b = mat![[1.1, 0.1], [-1.3, -3.1]];
    let mut c = mat![[-2.0, 28.9], [-5.7, -11.8], [12.9, -31.7]];
    let mut d = mat![[2.5, 0.1, 1.7], [-2.5, 0.0, 0.9], [0.1, 5.1, -7.3]];
    let mut e = mat![[6.0, 2.4], [-3.6, 2.5]];
    let mut f = mat![[0.5, 23.8], [-11.0, -10.4], [39.5, -74.8]];
    let (mut p, mut q, mut u, mut v) = (Mat::zeros(3, 3), Mat::zeros(3, 3), Mat::zeros(2, 2), Mat::zeros(2, 2));
    let o = sb04od(
        Sb04odReduce::Both,
        Trans::No,
        Sb04odJobd::D,
        a.as_mut(),
        b.as_mut(),
        c.as_mut(),
        d.as_mut(),
        e.as_mut(),
        f.as_mut(),
        p.as_mut(),
        q.as_mut(),
        u.as_mut(),
        v.as_mut(),
    )
    .unwrap();
    assert_eq!(o.scale, 1.0);
    close(&f, &mat![[-0.7538, -1.6210], [2.1778, 1.7005], [-3.5029, 2.7961]]);
    close(&c, &mat![[1.3064, 2.7989], [0.3698, -5.3376], [-0.8767, 6.7500]]);
    // The QZ step is faer's, not LAPACK DGEGS: Schur vectors may differ in sign.
    close_cols(&p, &mat![[-0.3093, -0.9502, 0.0383], [0.9366, -0.2974, 0.1851], [-0.1645, 0.0932, 0.9820]]);
    close_cols(&q, &mat![[-0.6097, -0.7920, -0.0314], [0.6310, -0.5090, 0.5854], [0.4796, -0.3371, -0.8102]]);
    close_cols(&u, &mat![[-0.8121, 0.5835], [0.5835, 0.8121]]);
    close_cols(&v, &mat![[-0.9861, 0.1660], [0.1660, 0.9861]]);
    assert!((o.dif.unwrap() - 0.1147).abs() < 5e-5, "DIF {}", o.dif.unwrap());
}
