//! TP-SB04PD: reference test from slicot/examples (TSB04PD.f, SB04PD.dat/.res).
//! Reference: plans/20261218_173616_complete-slicot-port.md

use faer::{mat, Mat};
use rlicot::s::sb04::{sb04pd, Sb04pdFact};
use rlicot::types::{Dico, Trans};

fn close(x: &Mat<f64>, e: &Mat<f64>) {
    for i in 0..e.nrows() {
        for j in 0..e.ncols() {
            assert!((x[(i, j)] - e[(i, j)]).abs() < 5e-5, "({i},{j}) {} vs {}", x[(i, j)], e[(i, j)]);
        }
    }
}

#[test]
fn tp_sb04pd() {
    let mut a = mat![[2.0, 1.0, 3.0], [0.0, 2.0, 1.0], [6.0, 1.0, 2.0]];
    let mut b = mat![[2.0, 1.0], [1.0, 6.0]];
    let mut c = mat![[2.0, 1.0], [1.0, 4.0], [0.0, 5.0]];
    let (mut u, mut v) = (Mat::zeros(3, 3), Mat::zeros(2, 2));
    let f = Sb04pdFact::NotFactored;
    let r = sb04pd(Dico::Discrete, f, f, Trans::No, Trans::No, 1, a.as_mut(), u.as_mut(), b.as_mut(), v.as_mut(), c.as_mut())
        .unwrap();
    assert!(!r.perturbed);
    assert!((r.scale - 1.0).abs() < 5e-5);
    close(&c, &mat![[-0.3430, 0.1995], [-0.1856, 0.4192], [0.6922, -0.2952]]);
    // SB04PD.res prints U = [0.5396 -0.7797 0.3178; 0.1954 -0.2512 -0.9480; -0.8190 -0.5736 -0.0168],
    // from an older LAPACK DGEES whose QR iteration deflated the first two eigenvalues in
    // another order. Current reference LAPACK (and this port) give the Schur vectors below;
    // the third column, X and V agree with the .res file.
    close(&u, &mat![[-0.5721, -0.7561, 0.3178], [-0.1776, -0.2641, -0.9480], [-0.8007, 0.5988, -0.0168]]);
    close(&v, &mat![[-0.9732, -0.2298], [0.2298, -0.9732]]);
}
